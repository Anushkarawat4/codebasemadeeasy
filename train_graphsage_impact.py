"""
Training script for GraphSAGE Change-Impact Prediction Model.
Learns graph-aware file embeddings and impact scores based on
codebase dependency graphs and historical co-change records.
Saves the trained checkpoint to checkpoints/graphsage_impact.pt
and configuration to checkpoints/config.json.
"""

import json
from pathlib import Path
import random
import torch
import torch.nn as nn
import torch.optim as optim

from backend.dependency_graph import DependencyGraphBuilder, FEATURE_NAMES
from backend.git_service import get_commit_history_for_files
from backend.models.graphsage_impact import GraphSAGEImpactModel, ModelManager


def train_and_export_checkpoint(
    repo_path: str = "test_repos/CodeAnalyzerTest",
    output_dir: str = "checkpoints",
    epochs: int = 50,
    lr: float = 0.01,
):
    save_dir = Path(output_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / "graphsage_impact.pt"
    cfg_path = save_dir / "config.json"

    print(f"Loading repository graph from: {repo_path}")
    builder = DependencyGraphBuilder(Path(repo_path))
    graph, file_to_idx, idx_to_file = builder.build_graph(force_rebuild=True)
    num_nodes = len(file_to_idx)
    print(f"Total graph nodes: {num_nodes}")

    # Extract node features
    _, feat_matrix, _ = builder.extract_node_features(graph, file_to_idx)
    x_raw = torch.tensor(feat_matrix, dtype=torch.float32)

    # Compute training normalization statistics (mean and std)
    mean = x_raw.mean(dim=0)
    std = x_raw.std(dim=0)
    std = torch.where(std == 0.0, torch.ones_like(std), std)
    x_norm = (x_raw - mean) / std

    # Edges
    edges_src = []
    edges_dst = []
    for src, dst in graph.edges():
        if src in file_to_idx and dst in file_to_idx:
            edges_src.append(file_to_idx[src])
            edges_dst.append(file_to_idx[dst])

    if edges_src:
        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    # Build training pairs from Git co-change history and dependency relations
    _, co_change_sets, pair_co_changes = get_commit_history_for_files(Path(repo_path))

    # Architecture configuration
    in_channels = len(FEATURE_NAMES)  # 6
    hidden_dim = 64
    embedding_dim = 32
    pair_feature_dim = 3
    mlp_hidden_dim = 32

    model = GraphSAGEImpactModel(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        pair_feature_dim=pair_feature_dim,
        use_pair_features=True,
        mlp_hidden_dim=mlp_hidden_dim,
    )

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    # Collect pairs (c, v) and labels
    pairs = []
    labels = []
    pair_features_list = []

    files = list(file_to_idx.keys())
    for i, c_file in enumerate(files):
        for j, v_file in enumerate(files):
            if i == j:
                continue

            pair_feats = builder.extract_pair_features(
                c_file, v_file, graph, pair_co_changes
            )
            # Label = 1.0 if direct dependency or co-changed, else 0.0
            is_direct = graph.has_edge(c_file, v_file) or graph.has_edge(v_file, c_file)
            co_changed = v_file in co_change_sets.get(c_file, set())
            label = 1.0 if (is_direct or co_changed) else 0.0

            pairs.append((file_to_idx[c_file], file_to_idx[v_file]))
            labels.append(label)
            pair_features_list.append(pair_feats)

    c_indices = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    v_indices = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    y_true = torch.tensor(labels, dtype=torch.float32)
    p_feats = torch.tensor(pair_features_list, dtype=torch.float32)

    print(f"Training GraphSAGE on {len(pairs)} node-pair relationships for {epochs} epochs...")
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        embeddings = model.encode_graph(x_norm, edge_index)
        z_c = embeddings[c_indices]
        z_v = embeddings[v_indices]

        logits = model.score_pairs(z_c, z_v, p_feats)
        loss = criterion(logits, y_true)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d}/{epochs:02d} - Loss: {loss.item():.4f}")

    model.eval()

    # Save checkpoint
    config_dict = {
        "in_channels": in_channels,
        "hidden_dim": hidden_dim,
        "embedding_dim": embedding_dim,
        "use_pair_features": True,
        "pair_feature_dim": pair_feature_dim,
        "mlp_hidden_dim": mlp_hidden_dim,
        "dropout": 0.0,
        "feature_names": FEATURE_NAMES,
        "normalization": {
            "mean": mean.tolist(),
            "std": std.tolist(),
        },
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config_dict,
        "training_mean": mean.tolist(),
        "training_std": std.tolist(),
    }

    torch.save(checkpoint, ckpt_path)
    cfg_path.write_text(json.dumps(config_dict, indent=2), encoding="utf-8")

    print(f"\n[SUCCESS] Checkpoint successfully trained and saved to: {ckpt_path}")
    print(f"[SUCCESS] Configuration saved to: {cfg_path}")

    # Verify loading with ModelManager
    manager = ModelManager(checkpoints_dir=save_dir)
    status = manager.get_status()
    print(f"\nModelManager verification: is_loaded={status['is_loaded']}, device={status['device']}")
    return ckpt_path, cfg_path


if __name__ == "__main__":
    train_and_export_checkpoint()
