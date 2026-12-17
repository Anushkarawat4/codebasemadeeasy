"""
Orchestrates the dynamic change-impact prediction pipeline:
1. Git repository inspection & working tree change detection
2. Dynamic source code parsing & dependency graph reconstruction
3. Node feature extraction strictly matching the training schema
4. Pair feature extraction
5. GraphSAGE + Impact Scoring inference & ranking
6. Graph visualization decoration
"""

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from backend.dependency_graph import (
    DependencyGraphBuilder,
    FEATURE_NAMES,
)
from backend.git_service import (
    detect_working_tree_changes,
    get_commit_history_for_files,
    get_current_branch,
    get_file_diff,
    get_latest_commit_info,
    is_git_repository,
    scan_source_files,
)
from backend.models.graphsage_impact import (
    CheckpointMissingError,
    ModelManager,
)

logger = logging.getLogger(__name__)


class AnalysisPipeline:
    """
    Stateful pipeline coordinator for a loaded repository.
    """

    def __init__(self, repository_path: str, model_manager: Optional[ModelManager] = None):
        self.repo_path = Path(repository_path).resolve()
        if not self.repo_path.exists() or not self.repo_path.is_dir():
            raise ValueError(f"Invalid directory path: {repository_path}")

        if not is_git_repository(self.repo_path):
            raise ValueError(f"Directory is not a Git repository: {repository_path}")

        self.model_manager = model_manager or ModelManager()
        self.graph_builder = DependencyGraphBuilder(self.repo_path)
        self.analysis_cache: Dict[str, Dict[str, Any]] = {}

    def get_repository_status(self) -> Dict[str, Any]:
        """Get repository overview, branch, latest commit, files count, and active changes."""
        branch = get_current_branch(self.repo_path)
        commit = get_latest_commit_info(self.repo_path)
        changes = detect_working_tree_changes(self.repo_path)
        files = scan_source_files(self.repo_path)

        # Build / retrieve cached graph for edge count
        graph, file_to_idx, _ = self.graph_builder.build_graph()

        return {
            "repository_name": self.repo_path.name,
            "repository_path": str(self.repo_path),
            "branch": branch,
            "latest_commit": commit,
            "total_supported_files": len(files),
            "total_graph_nodes": graph.number_of_nodes(),
            "total_graph_edges": graph.number_of_edges(),
            "detected_changes_count": len(changes),
            "changes": changes,
            "model_status": self.model_manager.get_status(),
        }

    def get_source_files(self) -> List[Dict[str, Any]]:
        """List all supported source files."""
        return scan_source_files(self.repo_path)

    def get_changes(self) -> List[Dict[str, Any]]:
        """Detect working tree modifications, additions, deletions, renames."""
        return detect_working_tree_changes(self.repo_path)

    def get_diff(self, file_path: str) -> str:
        """Get working-tree diff for a file."""
        return get_file_diff(self.repo_path, file_path)

    def get_graph_data(self) -> Dict[str, Any]:
        """
        Get the current file dependency graph in React Flow / JSON compatible format.
        """
        graph, file_to_idx, _ = self.graph_builder.build_graph()
        _, _, feature_dict = self.graph_builder.extract_node_features(graph, file_to_idx)

        nodes = []
        for node_id in graph.nodes():
            node_data = graph.nodes[node_id]
            feats = feature_dict.get(node_id, {})
            nodes.append({
                "id": node_id,
                "label": Path(node_id).name,
                "type": node_data.get("type", "file"),
                "language": node_data.get("language", "python"),
                "loc": node_data.get("loc", 0),
                "complexity": node_data.get("complexity", 1),
                "fan_in": feats.get("fan_in", 0),
                "fan_out": feats.get("fan_out", 0),
                "change_frequency": feats.get("change_frequency", 0),
                "co_change_breadth": feats.get("co_change_breadth", 0),
                "features": feats,
            })

        edges = []
        for src, dst, data in graph.edges(data=True):
            edges.append({
                "id": f"{src}->{dst}",
                "source": src,
                "target": dst,
                "type": data.get("type", "DEPENDS_ON"),
                "relation": data.get("relation", "IMPORTS"),
                "line": data.get("line"),
            })

        return {
            "nodes": nodes,
            "edges": edges,
            "node_count": len(nodes),
            "edge_count": len(edges),
        }

    def run_impact_analysis(
        self,
        target_changed_files: Optional[List[str]] = None,
        aggregation: str = "max",
    ) -> Dict[str, Any]:
        """
        Run the full dynamic impact prediction pipeline:
        1. Identify changed files (from parameter or working tree)
        2. Reconstruct graph & update features for current state
        3. Pass to GraphSAGE + impact scorer
        4. Combine multi-file results and rank candidate files
        5. Decorate dependency graph with predicted impact styles
        """
        if not self.model_manager.is_loaded:
            raise CheckpointMissingError(
                self.model_manager.load_error
                or "Trained model checkpoint not loaded. A trained GraphSAGE checkpoint is required."
            )

        # 1. Detect or validate changed files
        if target_changed_files is None or len(target_changed_files) == 0:
            detected = detect_working_tree_changes(self.repo_path)
            target_changed_files = [
                c["path"] for c in detected if c.get("is_supported", False)
            ]

        if not target_changed_files:
            raise ValueError(
                "No supported changed files detected in the working tree, and none provided."
            )

        # 2. Reconstruct graph
        graph, file_to_idx, idx_to_file = self.graph_builder.build_graph(force_rebuild=True)

        # Filter changed files to those in graph
        active_changed = [f for f in target_changed_files if f in file_to_idx]
        if not active_changed:
            raise ValueError(
                f"None of the changed files ({target_changed_files}) could be parsed into the dependency graph."
            )

        # 3. Extract node features
        feat_names, feat_matrix, feat_dict = self.graph_builder.extract_node_features(
            graph, file_to_idx
        )

        # Edge tuples for tensor construction
        edge_tuples = list(graph.edges())

        # Historical co-change map for pair features
        _, _, pair_co_changes = get_commit_history_for_files(self.repo_path)

        def pair_fn(c_file: str, v_file: str) -> List[float]:
            return self.graph_builder.extract_pair_features(
                c_file, v_file, graph, pair_co_changes
            )

        # 4. Predict impact using GraphSAGE + Impact Scoring MLP
        raw_rankings = self.model_manager.predict_impact(
            changed_files=active_changed,
            file_to_idx=file_to_idx,
            idx_to_file=idx_to_file,
            feature_matrix=feat_matrix,
            edge_tuples=edge_tuples,
            pair_feature_fn=pair_fn,
            aggregation=aggregation,
        )

        # Enrich rankings with graph distance, relationship type, and dependency path
        enriched_rankings = []
        undirected_g = graph.to_undirected(as_view=True)

        for item in raw_rankings:
            candidate_file = item["file_path"]
            src_changed = item["source_changed_file"]

            # Compute graph distance & path
            relationship = "UNCONNECTED"
            distance = None
            path_nodes = []

            # Check direct dependency
            if graph.has_edge(src_changed, candidate_file):
                relationship = f"DIRECT (Imports candidate)"
                distance = 1
                path_nodes = [src_changed, candidate_file]
            elif graph.has_edge(candidate_file, src_changed):
                relationship = f"DIRECT (Imported by changed file)"
                distance = 1
                path_nodes = [candidate_file, src_changed]
            else:
                try:
                    p = nx.shortest_path(undirected_g, src_changed, candidate_file)
                    distance = len(p) - 1
                    relationship = f"INDIRECT ({distance} hops)"
                    path_nodes = p
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    relationship = "UNCONNECTED"
                    distance = None
                    path_nodes = []

            enriched_rankings.append({
                **item,
                "relationship": relationship,
                "graph_distance": distance,
                "dependency_path": path_nodes,
                "features": feat_dict.get(candidate_file, {}),
            })

        # 5. Build decorated graph for visualization
        impact_by_file = {r["file_path"]: r for r in enriched_rankings}
        changed_set = set(active_changed)

        decorated_nodes = []
        for node_id in graph.nodes():
            node_feats = feat_dict.get(node_id, {})
            is_changed = node_id in changed_set
            impact_info = impact_by_file.get(node_id)

            status_style = "NORMAL"
            if is_changed:
                status_style = "CHANGED"
            elif impact_info:
                status_style = f"IMPACT_{impact_info['tier']}"

            decorated_nodes.append({
                "id": node_id,
                "label": Path(node_id).name,
                "type": graph.nodes[node_id].get("type", "file"),
                "status_style": status_style,
                "is_changed": is_changed,
                "impact_score": impact_info["impact_score"] if impact_info else None,
                "tier": impact_info["tier"] if impact_info else None,
                "rank": impact_info["rank"] if impact_info else None,
                "relationship": impact_info["relationship"] if impact_info else None,
                "features": node_feats,
                "loc": graph.nodes[node_id].get("loc", 0),
                "complexity": graph.nodes[node_id].get("complexity", 1),
            })

        decorated_edges = []
        for src, dst, data in graph.edges(data=True):
            decorated_edges.append({
                "id": f"{src}->{dst}",
                "source": src,
                "target": dst,
                "type": data.get("type", "DEPENDS_ON"),
                "relation": data.get("relation", "IMPORTS"),
                "line": data.get("line"),
            })

        analysis_id = str(uuid.uuid4())
        result_payload = {
            "analysis_id": analysis_id,
            "repository": self.repo_path.name,
            "changed_files": active_changed,
            "total_candidates_scored": len(enriched_rankings),
            "rankings": enriched_rankings,
            "decorated_graph": {
                "nodes": decorated_nodes,
                "edges": decorated_edges,
            },
        }

        # Cache analysis result
        self.analysis_cache[analysis_id] = result_payload
        return result_payload

    def get_analysis_result(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached analysis result by ID."""
        return self.analysis_cache.get(analysis_id)
