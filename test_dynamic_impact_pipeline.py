"""
Automated Test Suite for Dynamic Change-Impact Prediction System.
Tests:
1. Repository loading
2. Git modified-file detection
3. New-file detection
4. Deleted-file detection
5. Import extraction
6. Dependency graph construction
7. Node-feature extraction (exact 6 features)
8. Feature normalization
9. Checkpoint loading
10. GraphSAGE inference
11. Impact scoring
12. Candidate ranking
13. Multiple changed files
14. Missing checkpoint handling
15. Invalid repository handling
16. FastAPI REST endpoints
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Set up paths
PROJECT_ROOT = Path(__file__).resolve().parent
VENV_SITE_PACKAGES = PROJECT_ROOT / "venv" / "Lib" / "site-packages"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if VENV_SITE_PACKAGES.exists() and str(VENV_SITE_PACKAGES) not in sys.path:
    sys.path.append(str(VENV_SITE_PACKAGES))

import networkx as nx
import torch

from backend.dependency_graph import DependencyGraphBuilder, FEATURE_NAMES
from backend.git_service import (
    detect_working_tree_changes,
    get_file_diff,
    is_git_repository,
    run_git,
    scan_source_files,
)
from backend.models.graphsage_impact import (
    CheckpointMissingError,
    GraphSAGEImpactModel,
    ModelManager,
)
from backend.pipeline import AnalysisPipeline
from fastapi.testclient import TestClient
from main import app


def init_test_git_repo(repo_dir: Path):
    """
    Create a controlled test git repository:
      database.py (no imports)
      auth.py (imports database)
      courses.py (imports auth, database)
      materials.py (imports courses)
      utils.py (no imports)
    """
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)

    # 1. database.py
    (repo_dir / "database.py").write_text(
        "class Database:\n"
        "    def query(self, sql):\n"
        "        return [{'id': 1}]\n",
        encoding="utf-8",
    )

    # 2. auth.py
    (repo_dir / "auth.py").write_text(
        "from database import Database\n\n"
        "class AuthService:\n"
        "    def __init__(self):\n"
        "        self.db = Database()\n"
        "    def login(self, username):\n"
        "        return self.db.query(username)\n",
        encoding="utf-8",
    )

    # 3. courses.py
    (repo_dir / "courses.py").write_text(
        "from auth import AuthService\n"
        "from database import Database\n\n"
        "class CourseManager:\n"
        "    def __init__(self):\n"
        "        self.auth = AuthService()\n"
        "        self.db = Database()\n"
        "    def get_course(self, cid):\n"
        "        return self.db.query(cid)\n",
        encoding="utf-8",
    )

    # 4. materials.py
    (repo_dir / "materials.py").write_text(
        "from courses import CourseManager\n\n"
        "class MaterialService:\n"
        "    def __init__(self):\n"
        "        self.courses = CourseManager()\n",
        encoding="utf-8",
    )

    # 5. utils.py
    (repo_dir / "utils.py").write_text(
        "def helper():\n    return 'util'\n",
        encoding="utf-8",
    )

    # Initial commit
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=repo_dir, check=True, capture_output=True)


def create_test_checkpoint(save_dir: Path) -> Path:
    """Helper to save a valid PyTorch model checkpoint for automated testing."""
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / "graphsage_impact.pt"
    cfg_path = save_dir / "config.json"

    in_channels = 6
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

    training_mean = [2.0, 1.5, 5.0, 25.0, 3.0, 2.0]
    training_std = [1.0, 1.0, 2.0, 15.0, 2.0, 1.5]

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
            "mean": training_mean,
            "std": training_std,
        },
    }

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config_dict,
        "training_mean": training_mean,
        "training_std": training_std,
    }

    torch.save(checkpoint, ckpt_path)
    cfg_path.write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
    return ckpt_path


class TestDynamicImpactPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="impact_test_")
        self.repo_dir = Path(self.temp_dir) / "test_repo"
        self.repo_dir.mkdir()
        init_test_git_repo(self.repo_dir)

        self.ckpt_dir = Path(self.temp_dir) / "checkpoints"
        self.ckpt_file = create_test_checkpoint(self.ckpt_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # 1. Repository Loading
    def test_01_repository_loading(self):
        self.assertTrue(is_git_repository(self.repo_dir))
        pipeline = AnalysisPipeline(str(self.repo_dir))
        status = pipeline.get_repository_status()
        self.assertEqual(status["repository_name"], "test_repo")
        self.assertEqual(status["total_supported_files"], 5)
        self.assertEqual(status["total_graph_nodes"], 5)

    # 2. Git Modified-File Detection
    def test_02_git_modified_file_detection(self):
        db_file = self.repo_dir / "database.py"
        db_file.write_text(db_file.read_text(encoding="utf-8") + "\n# Modified\n", encoding="utf-8")

        changes = detect_working_tree_changes(self.repo_dir)
        paths = [c["path"] for c in changes]
        self.assertIn("database.py", paths)
        change = next(c for c in changes if c["path"] == "database.py")
        self.assertEqual(change["status"], "M")
        self.assertEqual(change["status_category"], "MODIFIED")

    # 3. New-File Detection
    def test_03_new_file_detection(self):
        new_file = self.repo_dir / "billing.py"
        new_file.write_text("class Billing:\n    pass\n", encoding="utf-8")

        changes = detect_working_tree_changes(self.repo_dir)
        paths = [c["path"] for c in changes]
        self.assertIn("billing.py", paths)
        change = next(c for c in changes if c["path"] == "billing.py")
        self.assertEqual(change["status"], "A")
        self.assertIn(change["status_category"], ("ADDED", "UNTRACKED"))

    # 4. Deleted-File Detection
    def test_04_deleted_file_detection(self):
        utils_file = self.repo_dir / "utils.py"
        utils_file.unlink()

        changes = detect_working_tree_changes(self.repo_dir)
        paths = [c["path"] for c in changes]
        self.assertIn("utils.py", paths)
        change = next(c for c in changes if c["path"] == "utils.py")
        self.assertEqual(change["status"], "D")
        self.assertEqual(change["status_category"], "DELETED")

    # 5. Import Extraction
    def test_05_import_extraction(self):
        builder = DependencyGraphBuilder(self.repo_dir)
        graph, file_to_idx, _ = builder.build_graph()

        # courses.py imports auth.py and database.py
        self.assertIn("courses.py", graph)
        self.assertIn("auth.py", graph)
        self.assertIn("database.py", graph)

        # Edge direction: courses.py depends on auth.py
        self.assertTrue(graph.has_edge("courses.py", "auth.py"))
        self.assertTrue(graph.has_edge("courses.py", "database.py"))
        self.assertTrue(graph.has_edge("auth.py", "database.py"))
        self.assertTrue(graph.has_edge("materials.py", "courses.py"))

    # 6. Dependency Graph Construction
    def test_06_dependency_graph_construction(self):
        builder = DependencyGraphBuilder(self.repo_dir)
        graph, file_to_idx, idx_to_file = builder.build_graph()

        self.assertEqual(len(file_to_idx), 5)
        self.assertEqual(len(idx_to_file), 5)
        for f, idx in file_to_idx.items():
            self.assertEqual(idx_to_file[idx], f)

        # database.py has in-degree 2 (auth and courses import it)
        self.assertEqual(graph.in_degree("database.py"), 2)
        # materials.py has out-degree 1 (imports courses)
        self.assertEqual(graph.out_degree("materials.py"), 1)

    # 7. Node-Feature Extraction
    def test_07_node_feature_extraction(self):
        builder = DependencyGraphBuilder(self.repo_dir)
        graph, file_to_idx, idx_to_file = builder.build_graph()
        feat_names, feat_matrix, feat_dict = builder.extract_node_features(graph, file_to_idx)

        self.assertEqual(feat_names, FEATURE_NAMES)
        self.assertEqual(len(feat_matrix), 5)
        self.assertEqual(len(feat_matrix[0]), 6)

        db_feats = feat_dict["database.py"]
        self.assertEqual(db_feats["fan_in"], 2.0)
        self.assertEqual(db_feats["fan_out"], 0.0)
        self.assertGreaterEqual(db_feats["lines_of_code"], 3)

    # 8. Feature Normalization
    def test_08_feature_normalization(self):
        manager = ModelManager(checkpoints_dir=self.ckpt_dir)
        self.assertTrue(manager.is_loaded)

        raw = torch.tensor([[2.0, 1.5, 5.0, 25.0, 3.0, 2.0]], dtype=torch.float32)
        norm = manager.normalize_features(raw)
        # Since raw equals training_mean, normalized should be zeros
        self.assertTrue(torch.allclose(norm, torch.zeros_like(norm), atol=1e-5))

    # 9. Checkpoint Loading
    def test_09_checkpoint_loading(self):
        manager = ModelManager(checkpoints_dir=self.ckpt_dir)
        self.assertTrue(manager.is_loaded)
        self.assertIsNotNone(manager.model)
        self.assertEqual(manager.config["embedding_dim"], 32)
        self.assertEqual(len(manager.feature_names), 6)

    # 10. GraphSAGE Inference
    def test_10_graphsage_inference(self):
        manager = ModelManager(checkpoints_dir=self.ckpt_dir)
        builder = DependencyGraphBuilder(self.repo_dir)
        graph, file_to_idx, idx_to_file = builder.build_graph()
        _, feat_matrix, _ = builder.extract_node_features(graph, file_to_idx)

        x_raw = torch.tensor(feat_matrix, dtype=torch.float32)
        x_norm = manager.normalize_features(x_raw)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

        with torch.no_grad():
            embeddings = manager.model.encode_graph(x_norm, edge_index)
        self.assertEqual(embeddings.shape, (5, 32))

    # 11. Impact Scoring
    def test_11_impact_scoring(self):
        manager = ModelManager(checkpoints_dir=self.ckpt_dir)
        builder = DependencyGraphBuilder(self.repo_dir)
        graph, file_to_idx, idx_to_file = builder.build_graph()
        _, feat_matrix, _ = builder.extract_node_features(graph, file_to_idx)
        edge_tuples = list(graph.edges())

        def pair_fn(c, v):
            return builder.extract_pair_features(c, v, graph)

        rankings = manager.predict_impact(
            changed_files=["database.py"],
            file_to_idx=file_to_idx,
            idx_to_file=idx_to_file,
            feature_matrix=feat_matrix,
            edge_tuples=edge_tuples,
            pair_feature_fn=pair_fn,
        )

        # database.py should NOT be in the candidates
        candidate_paths = [r["file_path"] for r in rankings]
        self.assertNotIn("database.py", candidate_paths)
        self.assertEqual(len(rankings), 4)

        for item in rankings:
            self.assertIn("impact_score", item)
            self.assertIn("rank", item)
            self.assertIn("tier", item)

    # 12. Candidate Ranking
    def test_12_candidate_ranking(self):
        pipeline = AnalysisPipeline(str(self.repo_dir), ModelManager(checkpoints_dir=self.ckpt_dir))
        result = pipeline.run_impact_analysis(target_changed_files=["database.py"])

        self.assertIn("rankings", result)
        rankings = result["rankings"]
        self.assertEqual(len(rankings), 4)

        # Check rankings are sorted descending by score
        scores = [r["impact_score"] for r in rankings]
        self.assertEqual(scores, sorted(scores, reverse=True))

        # Check rank numbering 1..4
        ranks = [r["rank"] for r in rankings]
        self.assertEqual(ranks, [1, 2, 3, 4])

        # Check relationship & path
        for r in rankings:
            self.assertIn("relationship", r)
            self.assertIn("dependency_path", r)

    # 13. Multiple Changed Files
    def test_13_multiple_changed_files(self):
        pipeline = AnalysisPipeline(str(self.repo_dir), ModelManager(checkpoints_dir=self.ckpt_dir))
        result = pipeline.run_impact_analysis(
            target_changed_files=["database.py", "auth.py"],
            aggregation="max",
        )

        rankings = result["rankings"]
        candidate_paths = [r["file_path"] for r in rankings]

        # Both changed files must be excluded from candidates
        self.assertNotIn("database.py", candidate_paths)
        self.assertNotIn("auth.py", candidate_paths)
        self.assertEqual(len(candidate_paths), 3)

        # Each candidate tracks which changed file caused its score
        for r in rankings:
            self.assertIn(r["source_changed_file"], ["database.py", "auth.py"])

    # 14. Missing Checkpoint Handling
    def test_14_missing_checkpoint_handling(self):
        empty_dir = Path(self.temp_dir) / "empty_checkpoints"
        empty_dir.mkdir()
        manager = ModelManager(checkpoints_dir=empty_dir)

        self.assertFalse(manager.is_loaded)
        self.assertIsNotNone(manager.load_error)

        pipeline = AnalysisPipeline(str(self.repo_dir), manager)
        with self.assertRaises(CheckpointMissingError):
            pipeline.run_impact_analysis(target_changed_files=["database.py"])

    # 15. Invalid Repository Handling
    def test_15_invalid_repository_handling(self):
        with self.assertRaises(ValueError):
            AnalysisPipeline("non_existent_path_xyz_123")

        non_git_dir = Path(self.temp_dir) / "not_a_git_repo"
        non_git_dir.mkdir()
        with self.assertRaises(ValueError):
            AnalysisPipeline(str(non_git_dir))

    # 16. FastAPI REST Endpoints Integration
    def test_16_fastapi_endpoints(self):
        from backend.api import (
            load_repository,
            get_repository_status,
            get_repository_files,
            get_repository_graph,
            get_diff,
            get_model_status,
            LoadRepoRequest,
        )

        # 1. Load repository endpoint
        res = load_repository(LoadRepoRequest(repository_path=str(self.repo_dir)))
        self.assertTrue(res["success"])
        self.assertIn("status", res)

        # 2. Status endpoint
        status_data = get_repository_status()
        self.assertEqual(status_data["repository_name"], "test_repo")
        self.assertEqual(status_data["total_supported_files"], 5)
        self.assertEqual(status_data["total_graph_nodes"], 5)

        # 3. Files endpoint
        files_data = get_repository_files()
        self.assertEqual(len(files_data["files"]), 5)

        # 4. Graph endpoint
        graph_data = get_repository_graph()
        self.assertEqual(graph_data["node_count"], 5)
        self.assertEqual(graph_data["edge_count"], 4)

        # 5. Diff endpoint
        diff_data = get_diff("database.py")
        self.assertEqual(diff_data["file"], "database.py")
        self.assertIn("diff", diff_data)

        # 6. Model status endpoint
        model_data = get_model_status()
        self.assertIn("is_loaded", model_data)
        self.assertIn("device", model_data)
        self.assertIn("required_checkpoint_path", model_data)


if __name__ == "__main__":
    unittest.main()
