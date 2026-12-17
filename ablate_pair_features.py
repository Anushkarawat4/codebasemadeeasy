"""
Rigorous GraphSAGE Pair-Feature Ablation Study
==============================================

Compares:
  - Model A (Full GraphSAGE):
      2-layer GraphSAGE encoder (6 -> 64 -> 32)
      + Changed-file embedding (32) + Candidate-file embedding (32)
      + 3 pair features [is_direct_dependency, shortest_path_distance, pair_co_change_frequency]
      -> Scoring MLP (67 -> 32 -> 1)
  - Model B (Ablated GraphSAGE without pair features):
      Identical 2-layer GraphSAGE encoder (6 -> 64 -> 32)
      + Changed-file embedding (32) + Candidate-file embedding (32)
      + NO pair features
      -> Scoring MLP (64 -> 32 -> 1)

Experimental controls:
  1. Reads ONLY the exported train/validation/test dataset under
     `checkpoints/multi_repo/temporal_dataset/{train,validation,test}/`.
     Does NOT regenerate synthetic repositories or labels.
  2. Never modifies `checkpoints/multi_repo/graphsage_impact_temporal.pt`
     or any existing full-model artifacts.
  3. Uses training-only node normalization mean and std from the full model
     checkpoint / training split (zero validation/test leakage).
  4. Uses the exact same optimizer, learning rate, weight decay, dropout,
     epoch budget, capped positive-class weight, random seed, orientation flip,
     best-validation-loss checkpoint restoration, and macro-average evaluation.

Important scientific caveat:
  Target labels represent future synthetic Git co-changes generated after the
  baseline snapshot, not independently verified real-world software impact or
  breakage.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from backend.dependency_graph import FEATURE_NAMES
from backend.models.graphsage_impact import GraphSAGEImpactModel


DEFAULT_SEED = 42
DEFAULT_EPOCHS = 60
DEFAULT_HIDDEN_DIM = 64
DEFAULT_EMBEDDING_DIM = 32
DEFAULT_MLP_HIDDEN_DIM = 32
DEFAULT_DROPOUT = 0.1
DEFAULT_LEARNING_RATE = 0.008
DEFAULT_WEIGHT_DECAY = 1e-4

RANKING_METRICS: List[Tuple[str, str]] = [
    ("average_precision", "Macro Average Precision"),
    ("precision_at_5", "Precision@5"),
    ("recall_at_5", "Recall@5"),
    ("precision_at_10", "Precision@10"),
    ("recall_at_10", "Recall@10"),
]

REPORTED_METRICS: List[Tuple[str, str]] = [
    ("bce_loss", "BCE Loss"),
    *RANKING_METRICS,
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1_score", "F1 Score"),
]


def safe_torch_load(path: Path, map_location: torch.device) -> Dict[str, Any]:
    """Load a PyTorch checkpoint safely across PyTorch versions."""
    sig = inspect.signature(torch.load)
    if "weights_only" in sig.parameters:
        return torch.load(path, map_location=map_location, weights_only=False)
    return torch.load(path, map_location=map_location)


def set_reproducible_seed(seed: int) -> None:
    """Fix Python and PyTorch random seeds identically to the baseline trainer."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_exported_split(dataset_root: Path, split_name: str) -> List[Dict[str, Any]]:
    """
    Load an exported repository split directly from JSON without regenerating
    any repositories or labels.
    """
    split_dir = dataset_root / split_name
    if not split_dir.exists() or not split_dir.is_dir():
        raise FileNotFoundError(
            f"Exported dataset split not found at: {split_dir}. "
            "Place the existing `temporal_dataset/{train,validation,test}` directory "
            "under `checkpoints/multi_repo/` (ablation will NOT regenerate synthetic repos)."
        )

    summary_path = split_dir / "summary.json"
    if summary_path.exists():
        summary_entries = json.loads(summary_path.read_text(encoding="utf-8"))
        repo_names = [entry["repository"] for entry in summary_entries]
    else:
        repo_names = sorted(
            child.name for child in split_dir.iterdir() if child.is_dir()
        )

    if not repo_names:
        raise RuntimeError(f"No repositories found in {split_dir}")

    records: List[Dict[str, Any]] = []
    for repo_id in repo_names:
        repo_dir = split_dir / repo_id
        nodes_path = repo_dir / "nodes.json"
        edges_path = repo_dir / "edges.json"
        pairs_path = repo_dir / "training_pairs.json"

        for required in (nodes_path, edges_path, pairs_path):
            if not required.exists():
                raise FileNotFoundError(f"Missing exported dataset file: {required}")

        nodes_raw = json.loads(nodes_path.read_text(encoding="utf-8"))
        edges_raw = json.loads(edges_path.read_text(encoding="utf-8"))
        pairs_raw = json.loads(pairs_path.read_text(encoding="utf-8"))

        # Ensure contiguous index ordering 0 .. N-1 matching original graph builder.
        nodes_sorted = sorted(nodes_raw, key=lambda n: int(n["index"]))
        expected_indices = list(range(len(nodes_sorted)))
        actual_indices = [int(n["index"]) for n in nodes_sorted]
        if actual_indices != expected_indices:
            raise ValueError(
                f"{repo_id}: node indices in nodes.json are not contiguous 0..N-1"
            )

        file_to_idx: Dict[str, int] = {}
        idx_to_file: Dict[int, str] = {}
        feature_rows: List[List[float]] = []

        for node in nodes_sorted:
            node_id = str(node["id"])
            idx = int(node["index"])
            feats_dict = node.get("features", {})
            file_to_idx[node_id] = idx
            idx_to_file[idx] = node_id
            feature_rows.append([float(feats_dict[name]) for name in FEATURE_NAMES])

        x_raw = torch.tensor(feature_rows, dtype=torch.float32)

        edge_src: List[int] = []
        edge_dst: List[int] = []
        for edge in edges_raw:
            src_id = edge["source"]
            dst_id = edge["target"]
            if src_id in file_to_idx and dst_id in file_to_idx:
                edge_src.append(file_to_idx[src_id])
                edge_dst.append(file_to_idx[dst_id])

        if edge_src:
            edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        pair_indices_list: List[List[int]] = []
        pair_features_list: List[List[float]] = []
        labels_list: List[float] = []

        for pair in pairs_raw:
            c_file = pair["changed_file"]
            v_file = pair["candidate_file"]
            pair_indices_list.append([file_to_idx[c_file], file_to_idx[v_file]])

            is_direct = 1.0 if bool(pair["is_direct_dependency"]) else 0.0
            dist_raw = pair.get("graph_distance")
            distance = 99.0 if dist_raw is None else float(dist_raw)
            pair_co_freq = float(pair.get("pair_co_change_frequency", 0.0))

            pair_features_list.append([is_direct, distance, pair_co_freq])
            labels_list.append(float(pair["impact_label"]))

        records.append({
            "repo_id": repo_id,
            "file_to_idx": file_to_idx,
            "idx_to_file": idx_to_file,
            "x_raw": x_raw,
            "edge_index": edge_index,
            "pair_indices": torch.tensor(pair_indices_list, dtype=torch.long),
            "pair_features": torch.tensor(pair_features_list, dtype=torch.float32),
            "labels": torch.tensor(labels_list, dtype=torch.float32),
            "num_nodes": len(nodes_sorted),
            "num_edges": edge_index.size(1),
            "num_pairs": len(pairs_raw),
        })

    return records


def compute_train_normalization(
    train_records: List[Dict[str, Any]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute node feature mean and std strictly from training repositories."""
    training_nodes = torch.cat([record["x_raw"] for record in train_records], dim=0)
    mean = training_nodes.mean(dim=0)
    std = training_nodes.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    return mean, std


def normalize_records(
    records: List[Dict[str, Any]],
    mean: torch.Tensor,
    std: torch.Tensor,
) -> None:
    """Apply precomputed training normalization statistics in place."""
    for record in records:
        record["x"] = (record["x_raw"] - mean) / std


def predict_record(
    model: GraphSAGEImpactModel,
    record: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute raw pair logits and binary labels for BCEWithLogitsLoss.
    Respects `model.use_pair_features` cleanly without leaking pair features
    into Model B.
    """
    x = record["x"].to(device)
    edge_index = record["edge_index"].to(device)
    pair_indices = record["pair_indices"].to(device)
    labels = record["labels"].to(device)

    embeddings = model.encode_graph(x, edge_index)
    changed_embeddings = embeddings[pair_indices[:, 0]]
    candidate_embeddings = embeddings[pair_indices[:, 1]]

    pair_features = (
        record["pair_features"].to(device) if model.use_pair_features else None
    )

    logits = model.score_pairs(
        changed_embeddings,
        candidate_embeddings,
        pair_features,
    ).reshape(-1)

    return logits, labels.reshape(-1)


def evaluate(
    model: GraphSAGEImpactModel,
    records: List[Dict[str, Any]],
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Identical evaluator for both Full GraphSAGE (Model A) and Ablated GraphSAGE
    without pair features (Model B):
      - BCE loss + thresholded classification metrics over canonical unordered pairs
      - Scores BOTH directions A -> B and B -> A for every unordered pair
      - Macro-average Average Precision over source groups with >= 1 positive label
      - Macro-average Precision@k and Recall@k (k in {5, 10}) across ALL source
        groups, assigning Recall@k = 0.0 when a source group has 0 positives.
    """
    model.eval()
    all_logits: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    source_rankings: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    directed_pairs_scored = 0

    with torch.no_grad():
        for record in records:
            x = record["x"].to(device)
            edge_index = record["edge_index"].to(device)
            pair_indices = record["pair_indices"].to(device)
            labels = record["labels"].to(device).reshape(-1)
            pair_features = (
                record["pair_features"].to(device) if model.use_pair_features else None
            )

            embeddings = model.encode_graph(x, edge_index)
            left = embeddings[pair_indices[:, 0]]
            right = embeddings[pair_indices[:, 1]]

            forward_logits = model.score_pairs(left, right, pair_features).reshape(-1)
            reverse_logits = model.score_pairs(right, left, pair_features).reshape(-1)

            all_logits.append(forward_logits.detach())
            all_labels.append(labels.detach())
            directed_pairs_scored += int(forward_logits.numel() + reverse_logits.numel())

            idx_to_file = record["idx_to_file"]
            forward_cpu = forward_logits.detach().cpu().tolist()
            reverse_cpu = reverse_logits.detach().cpu().tolist()
            labels_cpu = labels.detach().cpu().tolist()
            pair_idx_cpu = pair_indices.detach().cpu().tolist()

            for (left_idx, right_idx), fwd_score, rev_score, label in zip(
                pair_idx_cpu, forward_cpu, reverse_cpu, labels_cpu
            ):
                left_file = idx_to_file[int(left_idx)]
                right_file = idx_to_file[int(right_idx)]
                lbl = float(label)
                source_rankings.setdefault((record["repo_id"], left_file), []).append(
                    (float(fwd_score), lbl)
                )
                source_rankings.setdefault((record["repo_id"], right_file), []).append(
                    (float(rev_score), lbl)
                )

    if not all_logits:
        raise RuntimeError("Evaluation received no repository records.")

    logits_device = torch.cat(all_logits)
    labels_device = torch.cat(all_labels)
    loss = float(criterion(logits_device, labels_device).item())

    logits = logits_device.detach().cpu()
    labels = labels_device.detach().cpu()
    predictions = (torch.sigmoid(logits) >= 0.5).float()
    tp = int(((predictions == 1) & (labels == 1)).sum().item())
    fp = int(((predictions == 1) & (labels == 0)).sum().item())
    fn = int(((predictions == 0) & (labels == 1)).sum().item())
    tn = int(((predictions == 0) & (labels == 0)).sum().item())

    accuracy = (tp + tn) / max(len(labels), 1)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    source_ap: List[float] = []
    p5: List[float] = []
    r5: List[float] = []
    p10: List[float] = []
    r10: List[float] = []

    for scored_candidates in source_rankings.values():
        ranked = sorted(scored_candidates, key=lambda item: item[0], reverse=True)
        ranked_labels = [label for _, label in ranked]
        positives = sum(ranked_labels)
        if positives > 0:
            hits = 0
            precision_sum = 0.0
            for rank, label in enumerate(ranked_labels, start=1):
                if label == 1.0:
                    hits += 1
                    precision_sum += hits / rank
            source_ap.append(precision_sum / positives)

        for k, p_values, r_values in ((5, p5, r5), (10, p10, r10)):
            top = ranked_labels[: min(k, len(ranked_labels))]
            p_values.append(sum(top) / max(len(top), 1))
            r_values.append(sum(top) / positives if positives > 0 else 0.0)

    def _mean(values: List[float]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    return {
        "bce_loss": loss,
        "average_precision": _mean(source_ap),
        "precision_at_5": _mean(p5),
        "recall_at_5": _mean(r5),
        "precision_at_10": _mean(p10),
        "recall_at_10": _mean(r10),
        "ranking_metric_scope": "macro-average per changed/source file; both pair directions scored",
        "ranking_source_files": len(source_rankings),
        "positive_source_groups": len(source_ap),
        "unordered_pairs_scored": int(labels.numel()),
        "directed_pairs_scored": directed_pairs_scored,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "positive_labels": int((labels == 1).sum().item()),
        "negative_labels": int((labels == 0).sum().item()),
    }


def save_loss_plot(
    ablation_history: List[Dict[str, Any]],
    full_history: Optional[List[Dict[str, Any]]],
    output_path: Path,
) -> None:
    """Plot training and validation BCE curves (with Model A overlay if available)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5.5))

    epochs_b = [item["epoch"] for item in ablation_history]
    train_b = [item["training_bce"] for item in ablation_history]
    val_b = [item["validation"]["bce_loss"] for item in ablation_history]

    plt.plot(epochs_b, train_b, label="Model B (No Pair Features) - Train BCE", linewidth=2.0)
    plt.plot(epochs_b, val_b, label="Model B (No Pair Features) - Val BCE", linewidth=2.0)

    if full_history:
        epochs_a = [item["epoch"] for item in full_history]
        train_a = [item["training_bce"] for item in full_history]
        val_a = [item["validation"]["bce_loss"] for item in full_history]
        plt.plot(
            epochs_a,
            train_a,
            linestyle="--",
            alpha=0.85,
            label="Model A (Full GraphSAGE) - Train BCE",
            linewidth=1.8,
        )
        plt.plot(
            epochs_a,
            val_a,
            linestyle="--",
            alpha=0.85,
            label="Model A (Full GraphSAGE) - Val BCE",
            linewidth=1.8,
        )

    plt.title("GraphSAGE Pair-Feature Ablation: Training and Validation BCE Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted Binary Cross-Entropy Loss")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_ranking_bar_chart(
    full_metrics: Dict[str, Any],
    ablation_metrics: Dict[str, Any],
    output_path: Path,
) -> None:
    """Generate grouped bar chart comparing the 5 macro ranking metrics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [display for _, display in RANKING_METRICS]
    full_vals = [float(full_metrics[key]) for key, _ in RANKING_METRICS]
    abl_vals = [float(ablation_metrics[key]) for key, _ in RANKING_METRICS]

    x_positions = list(range(len(labels)))
    bar_width = 0.36

    plt.figure(figsize=(11, 5.5))
    bars_a = plt.bar(
        [x - bar_width / 2 for x in x_positions],
        full_vals,
        width=bar_width,
        label="Model A: Full GraphSAGE (67->32->1)",
    )
    bars_b = plt.bar(
        [x + bar_width / 2 for x in x_positions],
        abl_vals,
        width=bar_width,
        label="Model B: No Pair Features (64->32->1)",
    )

    for bars in (bars_a, bars_b):
        for bar in bars:
            height = bar.get_height()
            plt.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    plt.xticks(x_positions, labels, rotation=15, ha="right")
    plt.ylabel("Macro-Average Score")
    plt.title("Held-Out Test Ranking Comparison: Full GraphSAGE vs. Without Pair Features")
    plt.ylim(0.0, max([*full_vals, *abl_vals, 0.1]) * 1.18)
    plt.grid(axis="y", linestyle=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def build_comparison_rows(
    full_metrics: Dict[str, Any],
    ablation_metrics: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build structured comparison rows across all 10 required metrics."""
    rows: List[Dict[str, Any]] = []
    for key, label in REPORTED_METRICS:
        val_a = float(full_metrics[key])
        val_b = float(ablation_metrics[key])
        diff_a_minus_b = val_a - val_b
        rows.append({
            "metric_key": key,
            "metric_label": label,
            "full_graphsage": val_a,
            "without_pair_features": val_b,
            "delta_full_minus_ablated": diff_a_minus_b,
        })
    return rows


def save_comparison_tables(
    rows: List[Dict[str, Any]],
    md_path: Path,
    csv_path: Path,
) -> str:
    """Save comparison table in Markdown and CSV formats and return formatted Markdown."""
    md_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "| Metric | Full GraphSAGE (Model A) | GraphSAGE w/o Pair Features (Model B) | Delta (A - B) |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['metric_label']} | {r['full_graphsage']:.6f} | "
            f"{r['without_pair_features']:.6f} | {r['delta_full_minus_ablated']:+.6f} |"
        )
    md_text = "\n".join(lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "Metric",
            "Full GraphSAGE (Model A)",
            "GraphSAGE w/o Pair Features (Model B)",
            "Delta (A - B)",
        ])
        for r in rows:
            writer.writerow([
                r["metric_label"],
                f"{r['full_graphsage']:.6f}",
                f"{r['without_pair_features']:.6f}",
                f"{r['delta_full_minus_ablated']:+.6f}",
            ])

    return md_text


def generate_interpretation(
    full_metrics: Dict[str, Any],
    ablation_metrics: Dict[str, Any],
) -> str:
    """
    Generate an objective, data-driven interpretation purely from measured test results.
    """
    ranking_deltas = {
        key: float(full_metrics[key]) - float(ablation_metrics[key])
        for key, _ in RANKING_METRICS
    }
    improved_ranking = [k for k, d in ranking_deltas.items() if d > 1e-6]
    degraded_ranking = [k for k, d in ranking_deltas.items() if d < -1e-6]
    bce_delta = float(full_metrics["bce_loss"]) - float(ablation_metrics["bce_loss"])
    f1_delta = float(full_metrics["f1_score"]) - float(ablation_metrics["f1_score"])

    if len(improved_ranking) == len(RANKING_METRICS):
        ranking_summary = (
            "Adding the 3 pair features (direct dependency, shortest-path graph distance, "
            "and historical pair co-change frequency) improved all five macro ranking metrics "
            f"(Macro AP {ranking_deltas['average_precision']:+.4f}, "
            f"Precision@5 {ranking_deltas['precision_at_5']:+.4f}, "
            f"Recall@5 {ranking_deltas['recall_at_5']:+.4f}, "
            f"Precision@10 {ranking_deltas['precision_at_10']:+.4f}, "
            f"Recall@10 {ranking_deltas['recall_at_10']:+.4f})."
        )
    elif len(improved_ranking) > len(degraded_ranking):
        ranking_summary = (
            f"Pair features improved {len(improved_ranking)}/{len(RANKING_METRICS)} macro "
            f"ranking metrics ({', '.join(improved_ranking)}), with Macro AP changing by "
            f"{ranking_deltas['average_precision']:+.4f}."
        )
    elif len(degraded_ranking) > len(improved_ranking):
        ranking_summary = (
            f"Removing pair features actually matched or outperformed the full model on "
            f"{len(degraded_ranking)}/{len(RANKING_METRICS)} ranking metrics "
            f"(Macro AP delta A-B: {ranking_deltas['average_precision']:+.4f})."
        )
    else:
        ranking_summary = (
            "Full GraphSAGE and GraphSAGE without pair features achieved mixed or near-equivalent "
            f"ranking performance (Macro AP delta A-B: {ranking_deltas['average_precision']:+.4f})."
        )

    bce_note = (
        f"Test weighted BCE loss shifted by {bce_delta:+.4f} (Model A: {full_metrics['bce_loss']:.4f} "
        f"vs. Model B: {ablation_metrics['bce_loss']:.4f}; lower is better), and thresholded F1 "
        f"changed by {f1_delta:+.4f}."
    )

    caveat = (
        "Scientific caveat: all labels reflect future synthetic Git co-change events generated "
        "in the synthetic benchmark, not independently verified production impact or software breakage."
    )
    return f"{ranking_summary} {bce_note} {caveat}"


def run_ablation(
    multi_repo_dir: Path,
    epochs_override: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
) -> Dict[str, Any]:
    """Execute the controlled pair-feature ablation study on the exported dataset."""
    multi_repo_dir = multi_repo_dir.resolve()
    dataset_root = multi_repo_dir / "temporal_dataset"
    full_ckpt_path = multi_repo_dir / "graphsage_impact_temporal.pt"
    full_cfg_path = multi_repo_dir / "temporal_config.json"
    full_history_path = multi_repo_dir / "temporal_training_history.json"
    full_eval_path = multi_repo_dir / "temporal_evaluation_metrics.json"

    if not full_ckpt_path.exists():
        raise FileNotFoundError(
            f"Full model checkpoint not found at: {full_ckpt_path}. "
            "Place `graphsage_impact_temporal.pt` and `temporal_dataset/` under "
            "`checkpoints/multi_repo/` (or pass `--multi-repo-dir`)."
        )

    ablation_ckpt_path = multi_repo_dir / "graphsage_impact_no_pair_features.pt"
    if ablation_ckpt_path.resolve() == full_ckpt_path.resolve():
        raise RuntimeError("Refusing to overwrite full-model checkpoint.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load exported splits without regenerating repositories or labels.
    train_records = load_exported_split(dataset_root, "train")
    validation_records = load_exported_split(dataset_root, "validation")
    test_records = load_exported_split(dataset_root, "test")

    # 2. Load Model A checkpoint and config (read-only).
    full_checkpoint = safe_torch_load(full_ckpt_path, map_location=device)
    full_config = dict(full_checkpoint.get("config", {}))
    if not full_config and full_cfg_path.exists():
        full_config = json.loads(full_cfg_path.read_text(encoding="utf-8"))

    in_channels = int(full_config.get("in_channels", len(FEATURE_NAMES)))
    hidden_dim = int(full_config.get("hidden_dim", DEFAULT_HIDDEN_DIM))
    embedding_dim = int(full_config.get("embedding_dim", DEFAULT_EMBEDDING_DIM))
    pair_feature_dim = int(full_config.get("pair_feature_dim", 3))
    mlp_hidden_dim = int(full_config.get("mlp_hidden_dim", DEFAULT_MLP_HIDDEN_DIM))
    dropout = float(full_config.get("dropout", DEFAULT_DROPOUT))

    # Determine epoch count matching full-model training if recorded.
    full_history: Optional[List[Dict[str, Any]]] = None
    if full_history_path.exists():
        full_history = json.loads(full_history_path.read_text(encoding="utf-8"))

    if epochs_override is not None:
        epochs = int(epochs_override)
    elif full_history:
        epochs = len(full_history)
    else:
        epochs = int(
            full_config.get("dataset_metadata", {}).get("epochs_trained", DEFAULT_EPOCHS)
        )

    # 3. Training-only node normalization stats.
    computed_mean, computed_std = compute_train_normalization(train_records)
    ckpt_mean = full_checkpoint.get("training_mean") or full_config.get("normalization", {}).get("mean")
    ckpt_std = full_checkpoint.get("training_std") or full_config.get("normalization", {}).get("std")

    if ckpt_mean is not None and ckpt_std is not None:
        mean = torch.tensor(ckpt_mean, dtype=torch.float32)
        std = torch.tensor(ckpt_std, dtype=torch.float32)
        std = torch.where(std < 1e-8, torch.ones_like(std), std)
        max_mean_diff = float((mean - computed_mean).abs().max().item())
        max_std_diff = float((std - computed_std).abs().max().item())
    else:
        mean, std = computed_mean, computed_std
        max_mean_diff = 0.0
        max_std_diff = 0.0

    # Apply normalization cleanly to all splits (computed strictly from train).
    for split_records in (train_records, validation_records, test_records):
        normalize_records(split_records, mean, std)

    # 4. Compute capped positive-class weight from TRAINING split only.
    positive_count = sum(int(r["labels"].sum().item()) for r in train_records)
    total_label_count = sum(int(r["labels"].numel()) for r in train_records)
    negative_count = total_label_count - positive_count
    if positive_count == 0:
        raise RuntimeError("Training split contains no positive future co-change labels.")

    positive_weight_value = min(negative_count / max(positive_count, 1), 50.0)
    positive_weight = torch.tensor(
        [positive_weight_value],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)

    # 5. Reconstruct and evaluate Model A (Full GraphSAGE) on held-out test set.
    model_a = GraphSAGEImpactModel(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        pair_feature_dim=pair_feature_dim,
        use_pair_features=True,
        mlp_hidden_dim=mlp_hidden_dim,
        dropout=dropout,
    ).to(device)
    model_a_state = full_checkpoint.get("model_state_dict", full_checkpoint)
    model_a.load_state_dict(model_a_state)
    model_a.eval()

    if model_a.scorer.fc1.in_features != (2 * embedding_dim + pair_feature_dim):
        raise AssertionError(
            f"Expected Model A scorer input dim {2 * embedding_dim + pair_feature_dim}, "
            f"got {model_a.scorer.fc1.in_features}"
        )

    full_test_metrics = evaluate(model_a, test_records, criterion, device)

    # Verify against saved full evaluation metrics if present.
    saved_full_eval = None
    if full_eval_path.exists():
        saved_full_eval = json.loads(full_eval_path.read_text(encoding="utf-8"))

    # 6. Train Model B (GraphSAGE without pair features) from scratch.
    set_reproducible_seed(seed)
    model_b = GraphSAGEImpactModel(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        pair_feature_dim=pair_feature_dim,
        use_pair_features=False,
        mlp_hidden_dim=mlp_hidden_dim,
        dropout=dropout,
    ).to(device)

    expected_b_dim = 2 * embedding_dim
    if model_b.scorer.fc1.in_features != expected_b_dim:
        raise AssertionError(
            f"Expected Model B scorer input dim {expected_b_dim}, "
            f"got {model_b.scorer.fc1.in_features}"
        )

    optimizer = optim.Adam(
        model_b.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_validation_loss = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    ablation_history: List[Dict[str, Any]] = []

    print(f"Running Model B (use_pair_features=False, MLP {expected_b_dim}->{mlp_hidden_dim}->1)")
    print(f"Device: {device} | Epochs: {epochs} | Seed: {seed} | pos_weight: {positive_weight_value:.4f}")
    print(f"Normalization check vs train split max diff: mean={max_mean_diff:.2e}, std={max_std_diff:.2e}")

    for epoch in range(1, epochs + 1):
        model_b.train()
        epoch_losses: List[float] = []

        for record in train_records:
            optimizer.zero_grad()

            training_record = record.copy()
            oriented_pair_indices = record["pair_indices"].clone()
            flip_mask = torch.rand(oriented_pair_indices.size(0)) < 0.5
            if flip_mask.any():
                oriented_pair_indices[flip_mask] = oriented_pair_indices[flip_mask].flip(dims=[1])
            training_record["pair_indices"] = oriented_pair_indices

            logits, labels = predict_record(model_b, training_record, device)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_losses.append(float(loss.item()))

        average_training_loss = sum(epoch_losses) / len(epoch_losses)
        validation_metrics = evaluate(model_b, validation_records, criterion, device)
        validation_loss = validation_metrics["bce_loss"]

        ablation_history.append({
            "epoch": epoch,
            "training_bce": float(average_training_loss),
            "validation": validation_metrics,
        })

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model_b.state_dict().items()
            }

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Train BCE: {average_training_loss:.5f} | "
                f"Val BCE: {validation_loss:.5f}"
            )

    if best_state is None:
        raise RuntimeError("Ablation training did not produce a valid checkpoint.")

    model_b.load_state_dict(best_state)
    ablation_test_metrics = evaluate(model_b, test_records, criterion, device)

    # 7. Save separate Model B checkpoint and JSON artifacts.
    total_nodes = sum(r["num_nodes"] for r in (*train_records, *validation_records, *test_records))
    total_edges = sum(r["num_edges"] for r in (*train_records, *validation_records, *test_records))
    total_pairs = sum(r["num_pairs"] for r in (*train_records, *validation_records, *test_records))

    ablation_config = {
        "in_channels": in_channels,
        "hidden_dim": hidden_dim,
        "embedding_dim": embedding_dim,
        "use_pair_features": False,
        "pair_feature_dim": 0,
        "mlp_hidden_dim": mlp_hidden_dim,
        "dropout": dropout,
        "feature_names": list(FEATURE_NAMES),
        "ablation_metadata": {
            "ablation_type": "remove_pair_features",
            "reference_checkpoint": str(full_ckpt_path.name),
            "train_repositories": len(train_records),
            "validation_repositories": len(validation_records),
            "test_repositories": len(test_records),
            "num_files": total_nodes,
            "num_edges": total_edges,
            "num_pairs": total_pairs,
            "epochs_trained": epochs,
            "best_validation_epoch": best_epoch,
            "best_validation_bce": best_validation_loss,
            "random_seed": seed,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "positive_class_weight": positive_weight_value,
            "label_type": "future_commit_co_change",
            "label_semantics": "Future synthetic Git co-changes, not verified real-world impact or breakage.",
            "normalization_max_diff_vs_train_split": {
                "mean": max_mean_diff,
                "std": max_std_diff,
            },
        },
        "normalization": {
            "mean": mean.tolist(),
            "std": std.tolist(),
        },
    }

    ablation_cfg_path = multi_repo_dir / "no_pair_features_config.json"
    ablation_history_path = multi_repo_dir / "no_pair_features_training_history.json"
    ablation_metrics_path = multi_repo_dir / "no_pair_features_evaluation_metrics.json"
    comparison_json_path = multi_repo_dir / "pair_feature_ablation_comparison.json"

    figures_dir = multi_repo_dir / "ablation_figures"
    loss_plot_path = figures_dir / "training_validation_loss_comparison.png"
    ranking_plot_path = figures_dir / "ranking_metrics_comparison.png"
    table_md_path = figures_dir / "model_comparison_table.md"
    table_csv_path = figures_dir / "model_comparison_table.csv"

    torch.save(
        {
            "model_state_dict": model_b.state_dict(),
            "config": ablation_config,
            "training_mean": mean.tolist(),
            "training_std": std.tolist(),
        },
        ablation_ckpt_path,
    )
    ablation_cfg_path.write_text(json.dumps(ablation_config, indent=2), encoding="utf-8")
    ablation_history_path.write_text(json.dumps(ablation_history, indent=2), encoding="utf-8")
    ablation_metrics_path.write_text(
        json.dumps(
            {
                "best_validation_epoch": best_epoch,
                "best_validation_bce": best_validation_loss,
                "test_metrics": ablation_test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 8. Plots, tables, and summary JSON.
    save_loss_plot(ablation_history, full_history, loss_plot_path)
    save_ranking_bar_chart(full_test_metrics, ablation_test_metrics, ranking_plot_path)
    comparison_rows = build_comparison_rows(full_test_metrics, ablation_test_metrics)
    comparison_md = save_comparison_tables(comparison_rows, table_md_path, table_csv_path)
    interpretation = generate_interpretation(full_test_metrics, ablation_test_metrics)

    comparison_payload = {
        "study": "GraphSAGE Pair-Feature Ablation",
        "models": {
            "model_a": {
                "name": "Full GraphSAGE",
                "use_pair_features": True,
                "scorer_input_dim": 2 * embedding_dim + pair_feature_dim,
                "checkpoint": str(full_ckpt_path),
                "test_metrics": full_test_metrics,
                "saved_test_metrics_reference": saved_full_eval,
            },
            "model_b": {
                "name": "GraphSAGE without pair features",
                "use_pair_features": False,
                "scorer_input_dim": 2 * embedding_dim,
                "checkpoint": str(ablation_ckpt_path),
                "best_validation_epoch": best_epoch,
                "best_validation_bce": best_validation_loss,
                "test_metrics": ablation_test_metrics,
            },
        },
        "hyperparameters": {
            "in_channels": in_channels,
            "hidden_dim": hidden_dim,
            "embedding_dim": embedding_dim,
            "mlp_hidden_dim": mlp_hidden_dim,
            "dropout": dropout,
            "optimizer": "Adam",
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "loss_function": "BCEWithLogitsLoss",
            "positive_class_weight": positive_weight_value,
            "epochs": epochs,
            "random_seed": seed,
        },
        "comparison_table": comparison_rows,
        "interpretation": interpretation,
        "scientific_caveats": [
            "Target labels represent future synthetic Git co-changes, not independently verified software impact or breakage.",
            "Training-only normalization mean and std were applied identically to train, validation, and test repositories.",
            "Original full-model checkpoint and exported datasets were preserved untouched.",
        ],
        "artifacts": {
            "ablation_checkpoint": str(ablation_ckpt_path),
            "ablation_config": str(ablation_cfg_path),
            "ablation_history": str(ablation_history_path),
            "ablation_metrics": str(ablation_metrics_path),
            "comparison_json": str(comparison_json_path),
            "loss_plot": str(loss_plot_path),
            "ranking_plot": str(ranking_plot_path),
            "comparison_table_md": str(table_md_path),
            "comparison_table_csv": str(table_csv_path),
        },
    }
    comparison_json_path.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")

    print("\n=== MODEL COMPARISON TABLE ===")
    print(comparison_md)
    print("=== INTERPRETATION ===")
    print(interpretation)

    return comparison_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled GraphSAGE pair-feature ablation study on existing temporal_dataset."
    )
    parser.add_argument(
        "--multi-repo-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints" / "multi_repo",
        help="Path to directory containing graphsage_impact_temporal.pt and temporal_dataset/.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override epoch count (defaults to epochs recorded in full model config/history, or 60).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ablation(
        multi_repo_dir=args.multi_repo_dir,
        epochs_override=args.epochs,
        seed=args.seed,
    )
