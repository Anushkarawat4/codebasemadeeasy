"""
GraphSAGE and Impact-Scoring Neural Network Inference Engine.
Implements the inductive GraphSAGE encoder, pair-feature concatenation,
scoring MLP, checkpoint loading, normalization, and candidate ranking.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Check if PyTorch Geometric is installed
try:
    from torch_geometric.nn import SAGEConv as PyGSAGEConv
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    PyGSAGEConv = None


class FallbackSAGEConv(nn.Module):
    """
    Pure PyTorch implementation of Hamilton et al. GraphSAGE (Mean Aggregator),
    100% parameter- and state_dict-compatible with PyTorch Geometric SAGEConv.
    Parameters:
      - lin_l: Linear(in_channels, out_channels, bias=True) -> neighbor transformation
      - lin_r: Linear(in_channels, out_channels, bias=False) -> self root transformation
    """

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lin_l = nn.Linear(in_channels, out_channels, bias=bias)
        self.lin_r = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        x: [N, in_channels]
        edge_index: [2, E] (source -> target edges)
        """
        num_nodes = x.size(0)
        num_edges = edge_index.size(1)

        # Aggregate incoming neighbor features (mean aggregator)
        if num_edges > 0:
            src, dst = edge_index[0], edge_index[1]
            # Accumulate neighbor messages into dst nodes
            scatter_dim = x.size(1)
            msg = x[src]  # [E, in_channels]
            aggregated = torch.zeros(num_nodes, scatter_dim, device=x.device, dtype=x.dtype)
            ones = torch.ones(num_edges, 1, device=x.device, dtype=x.dtype)
            counts = torch.zeros(num_nodes, 1, device=x.device, dtype=x.dtype)

            aggregated.scatter_add_(0, dst.unsqueeze(1).expand(-1, scatter_dim), msg)
            counts.scatter_add_(0, dst.unsqueeze(1), ones)
            # Avoid division by zero
            counts = counts.clamp(min=1.0)
            neighbor_mean = aggregated / counts
        else:
            neighbor_mean = torch.zeros_like(x)

        # PyG SAGEConv: out = lin_l(neighbor_mean) + lin_r(x)
        out = self.lin_l(neighbor_mean) + self.lin_r(x)
        return out


def create_sage_conv(in_channels: int, out_channels: int) -> nn.Module:
    """Instantiate SAGEConv using PyG if available, otherwise pure PyTorch fallback."""
    if HAS_PYG and PyGSAGEConv is not None:
        return PyGSAGEConv(in_channels, out_channels, aggr="mean")
    return FallbackSAGEConv(in_channels, out_channels)


class GraphSAGEEncoder(nn.Module):
    """
    Two-layer inductive GraphSAGE encoder.
    Architecture:
      Input (D_in) -> SAGEConv 1 -> ReLU -> Dropout -> SAGEConv 2 -> ReLU -> Node Embeddings (D_emb)
    """

    def __init__(
        self,
        in_channels: int = 6,
        hidden_dim: int = 64,
        embedding_dim: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.conv1 = create_sage_conv(in_channels, hidden_dim)
        self.conv2 = create_sage_conv(hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h1 = self.conv1(x, edge_index)
        h1 = F.relu(h1)
        h1 = self.dropout(h1)
        h2 = self.conv2(h1, edge_index)
        embeddings = F.relu(h2)
        return embeddings


class ImpactScoringMLP(nn.Module):
    """
    Impact-scoring network:
    Input: concatenate(z_c, z_v, [pair_features])
    Architecture: Linear -> ReLU -> Linear -> Score
    """

    def __init__(
        self,
        embedding_dim: int = 32,
        pair_feature_dim: int = 0,
        mlp_hidden_dim: int = 32,
        output_dim: int = 1,
    ):
        super().__init__()
        input_dim = (2 * embedding_dim) + pair_feature_dim
        self.fc1 = nn.Linear(input_dim, mlp_hidden_dim)
        self.fc2 = nn.Linear(mlp_hidden_dim, output_dim)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(r))
        score = self.fc2(h)
        return score.squeeze(-1)


class GraphSAGEImpactModel(nn.Module):
    """
    Full End-to-End Dynamic Change Impact Prediction System.
    Combines GraphSAGEEncoder + ImpactScoringMLP.
    """

    def __init__(
        self,
        in_channels: int = 6,
        hidden_dim: int = 64,
        embedding_dim: int = 32,
        pair_feature_dim: int = 3,
        use_pair_features: bool = True,
        mlp_hidden_dim: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.use_pair_features = use_pair_features
        self.pair_feature_dim = pair_feature_dim if use_pair_features else 0

        self.encoder = GraphSAGEEncoder(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.scorer = ImpactScoringMLP(
            embedding_dim=embedding_dim,
            pair_feature_dim=self.pair_feature_dim,
            mlp_hidden_dim=mlp_hidden_dim,
            output_dim=1,
        )

    def encode_graph(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute graph-aware node embeddings z for all nodes in the repository."""
        return self.encoder(x, edge_index)

    def score_pairs(
        self,
        z_c: torch.Tensor,
        z_v: torch.Tensor,
        pair_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Score changed-file embedding z_c against candidate embedding z_v.
        z_c: [B, D_emb] or [D_emb]
        z_v: [B, D_emb]
        pair_features: [B, D_pair] (optional)
        """
        if z_c.dim() == 1:
            z_c = z_c.unsqueeze(0).expand(z_v.size(0), -1)

        parts = [z_c, z_v]
        if self.use_pair_features and pair_features is not None:
            parts.append(pair_features)

        r = torch.cat(parts, dim=-1)
        scores = self.scorer(r)
        return scores


class CheckpointMissingError(Exception):
    """Raised when a prediction is attempted without a valid trained checkpoint loaded."""
    pass


class ModelManager:
    """
    Manages model loading, device selection, feature normalization statistics,
    and runtime inference for change-impact analysis.
    """

    def __init__(self, checkpoints_dir: Optional[Path] = None):
        self.checkpoints_dir = (
            Path(checkpoints_dir).resolve()
            if checkpoints_dir
            else Path("checkpoints").resolve()
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[GraphSAGEImpactModel] = None
        self.training_mean: Optional[torch.Tensor] = None
        self.training_std: Optional[torch.Tensor] = None
        self.feature_names: List[str] = []
        self.config: Dict[str, Any] = {}
        self.is_loaded: bool = False
        self.checkpoint_path: Optional[str] = None
        self.load_error: Optional[str] = None

        # Attempt to auto-load default checkpoint if present
        self.reload()

    def get_status(self) -> Dict[str, Any]:
        """Return current status of model checkpoint and device."""
        return {
            "is_loaded": self.is_loaded,
            "device": str(self.device),
            "checkpoint_path": self.checkpoint_path,
            "has_gpu": torch.cuda.is_available(),
            "load_error": self.load_error,
            "config": self.config,
            "feature_names": self.feature_names,
            "required_checkpoint_path": str(self.checkpoints_dir / "graphsage_impact.pt"),
            "required_config_path": str(self.checkpoints_dir / "config.json"),
        }

    def reload(self, custom_path: Optional[str] = None) -> bool:
        """
        Load or reload trained model checkpoint and configuration.
        Does NOT fabricate predictions if missing.
        """
        self.is_loaded = False
        self.model = None
        self.load_error = None

        ckpt_file = (
            Path(custom_path)
            if custom_path
            else self.checkpoints_dir / "graphsage_impact.pt"
        )
        cfg_file = self.checkpoints_dir / "config.json"

        if not ckpt_file.exists():
            self.load_error = (
                f"Trained checkpoint not found at: {ckpt_file}. "
                f"Please place your trained PyTorch checkpoint (.pt) and config.json in {self.checkpoints_dir}."
            )
            return False

        try:
            checkpoint = torch.load(ckpt_file, map_location=self.device)

            # Load config from checkpoint or external config.json
            config = checkpoint.get("config", {})
            if not config and cfg_file.exists():
                try:
                    config = json.loads(cfg_file.read_text(encoding="utf-8"))
                except Exception:
                    config = {}

            # Extract architecture parameters
            in_channels = config.get("in_channels", 6)
            hidden_dim = config.get("hidden_dim", 64)
            embedding_dim = config.get("embedding_dim", 32)
            use_pair_features = config.get("use_pair_features", True)
            pair_feature_dim = config.get("pair_feature_dim", 3)
            mlp_hidden_dim = config.get("mlp_hidden_dim", 32)
            dropout = config.get("dropout", 0.0)

            # Initialize model
            model = GraphSAGEImpactModel(
                in_channels=in_channels,
                hidden_dim=hidden_dim,
                embedding_dim=embedding_dim,
                pair_feature_dim=pair_feature_dim,
                use_pair_features=use_pair_features,
                mlp_hidden_dim=mlp_hidden_dim,
                dropout=dropout,
            )

            # Load weights
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            # Filter or load state dict
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()

            # Load normalization statistics
            training_mean = checkpoint.get("training_mean")
            training_std = checkpoint.get("training_std")

            if training_mean is None and "normalization" in config:
                training_mean = config["normalization"].get("mean")
                training_std = config["normalization"].get("std")

            if training_mean is not None:
                self.training_mean = torch.tensor(
                    training_mean, dtype=torch.float32, device=self.device
                )
            else:
                self.training_mean = torch.zeros(in_channels, device=self.device)

            if training_std is not None:
                std_tensor = torch.tensor(
                    training_std, dtype=torch.float32, device=self.device
                )
                # Avoid division by zero
                std_tensor = torch.where(std_tensor == 0.0, torch.ones_like(std_tensor), std_tensor)
                self.training_std = std_tensor
            else:
                self.training_std = torch.ones(in_channels, device=self.device)

            self.model = model
            self.config = config
            self.feature_names = config.get("feature_names", [
                "fan_in",
                "fan_out",
                "change_frequency",
                "lines_of_code",
                "cyclomatic_complexity",
                "co_change_breadth",
            ])
            self.checkpoint_path = str(ckpt_file)
            self.is_loaded = True
            self.load_error = None
            return True

        except Exception as exc:
            self.load_error = f"Failed to load checkpoint: {exc}"
            self.is_loaded = False
            return False

    def normalize_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply loaded training normalization: X_normalized = (X - training_mean) / training_std
        Does not compute batch normalization or new stats from runtime data.
        """
        if self.training_mean is not None and self.training_std is not None:
            return (x - self.training_mean) / self.training_std
        return x

    def predict_impact(
        self,
        changed_files: List[str],
        file_to_idx: Dict[str, int],
        idx_to_file: Dict[int, str],
        feature_matrix: List[List[float]],
        edge_tuples: List[Tuple[str, str]],
        pair_feature_fn: Optional[Any] = None,
        aggregation: str = "max",
    ) -> List[Dict[str, Any]]:
        """
        Run inference using the trained GraphSAGE encoder and impact scorer.
        """
        if not self.is_loaded or self.model is None:
            raise CheckpointMissingError(
                self.load_error
                or "Trained model checkpoint not loaded. Real model weights must be provided."
            )

        num_nodes = len(file_to_idx)
        if num_nodes == 0:
            return []

        # Convert features to tensor
        x_raw = torch.tensor(feature_matrix, dtype=torch.float32, device=self.device)
        x_norm = self.normalize_features(x_raw)

        # Convert edges to edge_index [2, E]
        edges_src = []
        edges_dst = []
        for src_file, dst_file in edge_tuples:
            if src_file in file_to_idx and dst_file in file_to_idx:
                edges_src.append(file_to_idx[src_file])
                edges_dst.append(file_to_idx[dst_file])

        if edges_src:
            edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long, device=self.device)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)

        changed_set = set(changed_files)
        # Identify changed node indices
        changed_indices = [
            file_to_idx[f] for f in changed_files if f in file_to_idx
        ]

        if not changed_indices:
            # None of the changed files are in the graph (e.g. non-python or unsupported)
            return []

        # Candidate files: in graph, but NOT part of changed_files
        candidate_indices = [
            idx for idx, f in idx_to_file.items() if f not in changed_set
        ]

        if not candidate_indices:
            return []

        with torch.no_grad():
            # 1. Inductive GraphSAGE forward pass -> node representations z
            embeddings = self.model.encode_graph(x_norm, edge_index)  # [N, D_emb]

            # Candidate embeddings
            cand_tensor_idx = torch.tensor(candidate_indices, dtype=torch.long, device=self.device)
            z_candidates = embeddings[cand_tensor_idx]  # [num_cand, D_emb]

            # Score candidates across all changed files
            # candidate_scores: {candidate_file: {changed_file: score}}
            candidate_scores: Dict[str, Dict[str, float]] = {
                idx_to_file[c_idx]: {} for c_idx in candidate_indices
            }

            for c_idx in changed_indices:
                changed_file_name = idx_to_file[c_idx]
                z_c = embeddings[c_idx]  # [D_emb]

                # Prepare pair features if configured
                pair_features_tensor = None
                if self.model.use_pair_features and pair_feature_fn is not None:
                    pair_feats_list = [
                        pair_feature_fn(changed_file_name, idx_to_file[cand_idx])
                        for cand_idx in candidate_indices
                    ]
                    pair_features_tensor = torch.tensor(
                        pair_feats_list, dtype=torch.float32, device=self.device
                    )

                # Compute impact scores for all candidates from this changed file
                logits = self.model.score_pairs(z_c, z_candidates, pair_features_tensor)
                scores = torch.sigmoid(logits)
                scores_list = scores.cpu().tolist()

                for cand_idx, score_val in zip(candidate_indices, scores_list):
                    cand_name = idx_to_file[cand_idx]
                    candidate_scores[cand_name][changed_file_name] = float(score_val)

        # Multi-file aggregation & Ranking
        ranked_candidates = []
        for cand_name, per_change in candidate_scores.items():
            if not per_change:
                continue

            if aggregation == "max":
                best_changed_file = max(per_change, key=per_change.get)
                agg_score = per_change[best_changed_file]
            else:  # mean
                agg_score = sum(per_change.values()) / len(per_change)
                best_changed_file = max(per_change, key=per_change.get)

            # Classify tier based on score percentiles / thresholds
            tier = "LOW"
            if agg_score >= 0.7:
                tier = "HIGH"
            elif agg_score >= 0.4:
                tier = "MEDIUM"

            ranked_candidates.append({
                "file_path": cand_name,
                "impact_score": round(agg_score, 4),
                "tier": tier,
                "source_changed_file": best_changed_file,
                "per_changed_file_scores": per_change,
            })

        # Sort descending by impact score
        ranked_candidates.sort(key=lambda item: item["impact_score"], reverse=True)

        # Assign ranks
        for rank, item in enumerate(ranked_candidates, start=1):
            item["rank"] = rank

        return ranked_candidates
