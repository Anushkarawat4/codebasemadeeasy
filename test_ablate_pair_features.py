"""
Verification tests for the GraphSAGE pair-feature ablation study script.
Runs entirely inside temporary directories so real checkpoints/datasets are
never touched or fabricated.
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from ablate_pair_features import run_ablation
from backend.dependency_graph import FEATURE_NAMES
from backend.models.graphsage_impact import GraphSAGEImpactModel, ModelManager


def _make_repo_files(repo_dir: Path, repo_id: str, num_files: int, seed_offset: int) -> dict:
    """Create minimal valid exported nodes.json, edges.json, and training_pairs.json."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    nodes = []
    for idx in range(num_files):
        nodes.append({
            "id": f"mod_{idx}.py",
            "index": idx,
            "features": {
                "fan_in": float((idx + seed_offset) % 3),
                "fan_out": float((idx + 1) % 3),
                "change_frequency": float(1 + (idx % 4)),
                "lines_of_code": float(15 + idx * 5 + seed_offset),
                "cyclomatic_complexity": float(2 + (idx % 3)),
                "co_change_breadth": float((idx + seed_offset) % 4),
            },
        })

    edges = []
    for idx in range(num_files - 1):
        edges.append({
            "source": f"mod_{idx}.py",
            "target": f"mod_{idx + 1}.py",
            "type": "IMPORTS",
        })

    pairs = []
    for i in range(num_files):
        for j in range(i + 1, num_files):
            direct = (j == i + 1)
            label = 1.0 if (direct and (i % 2 == 0)) else 0.0
            pairs.append({
                "changed_file": f"mod_{i}.py",
                "candidate_file": f"mod_{j}.py",
                "is_direct_dependency": direct,
                "graph_distance": float(j - i),
                "pair_co_change_frequency": 1.0 if label == 1.0 else 0.0,
                "impact_label": label,
            })

    (repo_dir / "nodes.json").write_text(json.dumps(nodes, indent=2), encoding="utf-8")
    (repo_dir / "edges.json").write_text(json.dumps(edges, indent=2), encoding="utf-8")
    (repo_dir / "training_pairs.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")

    return {
        "repository": repo_id,
        "nodes": len(nodes),
        "edges": len(edges),
        "pairs": len(pairs),
    }


class TestAblationPipeline(unittest.TestCase):
    def test_missing_checkpoint_fails_without_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            multi_dir = Path(tmp) / "multi_repo"
            multi_dir.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                run_ablation(multi_repo_dir=multi_dir, epochs_override=2)
            self.assertFalse((multi_dir / "temporal_dataset").exists())

    def test_controlled_ablation_outputs_and_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            multi_dir = Path(tmp) / "multi_repo"
            dataset_dir = multi_dir / "temporal_dataset"

            splits = {
                "train": [("Repo_0", 6, 1), ("Repo_1", 6, 2)],
                "validation": [("Repo_2", 6, 3)],
                "test": [("Repo_3", 7, 4)],
            }

            train_x_rows = []
            for split_name, repos in splits.items():
                summary = []
                for repo_id, n_files, offset in repos:
                    repo_dir = dataset_dir / split_name / repo_id
                    summary.append(_make_repo_files(repo_dir, repo_id, n_files, offset))
                    if split_name == "train":
                        nodes_json = json.loads((repo_dir / "nodes.json").read_text(encoding="utf-8"))
                        for n in nodes_json:
                            train_x_rows.append([float(n["features"][f]) for f in FEATURE_NAMES])
                (dataset_dir / split_name / "summary.json").write_text(
                    json.dumps(summary, indent=2),
                    encoding="utf-8",
                )

            train_tensor = torch.tensor(train_x_rows, dtype=torch.float32)
            mean = train_tensor.mean(dim=0)
            std = train_tensor.std(dim=0, unbiased=False)
            std = torch.where(std < 1e-8, torch.ones_like(std), std)

            # Create a preserved mock full model checkpoint (Model A: 67->32->1)
            model_a = GraphSAGEImpactModel(
                in_channels=6,
                hidden_dim=64,
                embedding_dim=32,
                pair_feature_dim=3,
                use_pair_features=True,
                mlp_hidden_dim=32,
                dropout=0.1,
            )
            full_cfg = {
                "in_channels": 6,
                "hidden_dim": 64,
                "embedding_dim": 32,
                "use_pair_features": True,
                "pair_feature_dim": 3,
                "mlp_hidden_dim": 32,
                "dropout": 0.1,
                "feature_names": list(FEATURE_NAMES),
                "dataset_metadata": {"epochs_trained": 4},
                "normalization": {"mean": mean.tolist(), "std": std.tolist()},
            }
            full_ckpt_path = multi_dir / "graphsage_impact_temporal.pt"
            torch.save(
                {
                    "model_state_dict": model_a.state_dict(),
                    "config": full_cfg,
                    "training_mean": mean.tolist(),
                    "training_std": std.tolist(),
                },
                full_ckpt_path,
            )
            full_hash_before = hashlib.sha256(full_ckpt_path.read_bytes()).hexdigest()

            result = run_ablation(multi_repo_dir=multi_dir, epochs_override=4, seed=42)

            # 1. Original checkpoint untouched
            full_hash_after = hashlib.sha256(full_ckpt_path.read_bytes()).hexdigest()
            self.assertEqual(full_hash_before, full_hash_after)

            # 2. Check dimensions in comparison payload
            self.assertEqual(result["models"]["model_a"]["scorer_input_dim"], 67)
            self.assertEqual(result["models"]["model_b"]["scorer_input_dim"], 64)
            self.assertFalse(result["models"]["model_b"]["use_pair_features"])

            # 3. Check both directions scored: 7 files -> 21 unordered pairs -> 42 directed pairs
            test_a = result["models"]["model_a"]["test_metrics"]
            test_b = result["models"]["model_b"]["test_metrics"]
            self.assertEqual(test_a["unordered_pairs_scored"], 21)
            self.assertEqual(test_a["directed_pairs_scored"], 42)
            self.assertEqual(test_a["ranking_source_files"], 7)
            self.assertEqual(test_b["unordered_pairs_scored"], 21)
            self.assertEqual(test_b["directed_pairs_scored"], 42)
            self.assertEqual(test_b["ranking_source_files"], 7)

            # 4. Check all artifact files exist
            for artifact_path in result["artifacts"].values():
                self.assertTrue(Path(artifact_path).exists(), f"Missing artifact: {artifact_path}")

            # 5. Check ModelManager compatibility with Model B checkpoint
            ablation_ckpt = Path(result["artifacts"]["ablation_checkpoint"])
            ckpt_data = torch.load(ablation_ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt_data["model_state_dict"]["scorer.fc1.weight"].shape, (32, 64))
            manager = ModelManager(checkpoints_dir=multi_dir)
            self.assertTrue(manager.reload(custom_path=str(ablation_ckpt)))
            self.assertFalse(manager.model.use_pair_features)


if __name__ == "__main__":
    unittest.main()
