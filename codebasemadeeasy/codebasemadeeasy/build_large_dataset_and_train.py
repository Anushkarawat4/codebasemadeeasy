
"""
Multi-Repository Synthetic Dataset Generator and GraphSAGE Trainer

Generates diverse synthetic Git repositories for pipeline testing.
Splits repositories into train / validation / test.
Trains GraphSAGE using repository-level graph data.
Exports datasets, training history, metrics and checkpoint.

Checkpoint is saved separately:
checkpoints/multi_repo/graphsage_impact_temporal.pt

The existing checkpoints/graphsage_impact.pt is NOT overwritten.

NOTE:
Inputs are extracted at a baseline commit. Binary labels are derived from
subsequent synthetic Git co-change commits. These are not real-world ground truth. Use real repositories for final evaluation.
"""

import json
import random
import shutil
import subprocess
from pathlib import Path

import networkx as nx
import torch
import torch.nn as nn
import torch.optim as optim

from backend.dependency_graph import (
    DependencyGraphBuilder,
    FEATURE_NAMES,
)
from backend.git_service import get_commit_history_for_files
from backend.models.graphsage_impact import GraphSAGEImpactModel


# ============================================================
# CONFIGURATION
# ============================================================

NUM_REPOSITORIES = 50
EPOCHS = 60
RANDOM_SEED = 42

HIDDEN_DIM = 64
EMBEDDING_DIM = 32
PAIR_FEATURE_DIM = 3
MLP_HIDDEN_DIM = 32

LEARNING_RATE = 0.008
WEIGHT_DECAY = 1e-4


# ============================================================
# GIT UTILITIES
# ============================================================

def run_cmd(args, cwd):
    subprocess.run(
        args,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def get_git_output(args, cwd):
    """Run a Git command and return its stripped stdout."""
    result = subprocess.run(
        args,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def initialize_git(repo_dir):
    run_cmd(["git", "init"], repo_dir)
    run_cmd(["git", "config", "user.name", "Dataset Generator"], repo_dir)
    run_cmd([
        "git", "config", "user.email",
        "dataset-generator@example.com"
    ], repo_dir)


def commit_changes(repo_dir, message):
    run_cmd(["git", "add", "."], repo_dir)

    # Avoid creating empty commits.
    result = subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=repo_dir,
        capture_output=True,
    )

    if result.returncode != 0:
        run_cmd(["git", "commit", "-m", message], repo_dir)


# ============================================================
# SYNTHETIC REPOSITORY GENERATOR
# ============================================================

def generate_repository(repo_dir, seed):
    """
    Generate a repository with multiple architectural layers.
    Each repository has a different dependency structure.
    """

    rng = random.Random(seed)

    if repo_dir.exists():
        shutil.rmtree(repo_dir)

    repo_dir.mkdir(parents=True)

    initialize_git(repo_dir)

    files = {
        "config/settings.py": """
class Settings:
    APP_NAME = "EnterprisePlatform"
    DEBUG = False
    DATABASE_URL = "postgresql://localhost/enterprise"
""",

        "utils/logger.py": """
class Logger:
    def info(self, message):
        print("[INFO]", message)

    def error(self, message):
        print("[ERROR]", message)
""",

        "utils/validators.py": """
class Validator:
    @staticmethod
    def validate_email(email):
        return "@" in email
""",

        "utils/exceptions.py": """
class AppException(Exception):
    pass

class ValidationError(AppException):
    pass
""",

        "models/base_model.py": """
class BaseModel:
    def __init__(self, entity_id):
        self.id = entity_id
""",

        "models/user.py": """
from models.base_model import BaseModel

class User(BaseModel):
    def __init__(self, user_id, email):
        super().__init__(user_id)
        self.email = email
""",

        "models/course.py": """
from models.base_model import BaseModel

class Course(BaseModel):
    def __init__(self, course_id, title):
        super().__init__(course_id)
        self.title = title
""",

        "models/payment.py": """
from models.base_model import BaseModel

class Payment(BaseModel):
    def __init__(self, payment_id, amount):
        super().__init__(payment_id)
        self.amount = amount
""",

        "repositories/base_repository.py": """
from utils.logger import Logger

class BaseRepository:
    def __init__(self):
        self.logger = Logger()
""",

        "repositories/user_repository.py": """
from repositories.base_repository import BaseRepository
from models.user import User

class UserRepository(BaseRepository):
    def find_user(self, user_id):
        return User(user_id, "user@example.com")
""",

        "repositories/course_repository.py": """
from repositories.base_repository import BaseRepository
from models.course import Course

class CourseRepository(BaseRepository):
    def find_course(self, course_id):
        return Course(course_id, "Machine Learning")
""",

        "services/cache_service.py": """
class CacheService:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value):
        self.store[key] = value
""",

        "services/user_service.py": """
from repositories.user_repository import UserRepository
from utils.validators import Validator

class UserService:
    def __init__(self):
        self.repository = UserRepository()

    def get_user(self, user_id):
        return self.repository.find_user(user_id)
""",

        "services/auth_service.py": """
from services.user_service import UserService
from utils.exceptions import ValidationError

class AuthService:
    def __init__(self):
        self.users = UserService()

    def authenticate(self, user_id):
        return self.users.get_user(user_id)
""",

        "services/course_service.py": """
from repositories.course_repository import CourseRepository
from services.cache_service import CacheService

class CourseService:
    def __init__(self):
        self.repository = CourseRepository()
        self.cache = CacheService()

    def get_course(self, course_id):
        return self.repository.find_course(course_id)
""",

        "services/payment_service.py": """
from models.payment import Payment
from services.user_service import UserService

class PaymentService:
    def __init__(self):
        self.users = UserService()

    def create_payment(self, payment_id, amount):
        return Payment(payment_id, amount)
""",

        "controllers/auth_controller.py": """
from services.auth_service import AuthService

class AuthController:
    def __init__(self):
        self.service = AuthService()

    def login(self, user_id):
        return self.service.authenticate(user_id)
""",

        "controllers/course_controller.py": """
from services.course_service import CourseService

class CourseController:
    def __init__(self):
        self.service = CourseService()

    def get_course(self, course_id):
        return self.service.get_course(course_id)
""",

        "controllers/payment_controller.py": """
from services.payment_service import PaymentService

class PaymentController:
    def __init__(self):
        self.service = PaymentService()
""",

        "middleware/auth_middleware.py": """
from services.auth_service import AuthService

class AuthMiddleware:
    def __init__(self):
        self.auth = AuthService()
""",

        "middleware/error_middleware.py": """
from utils.exceptions import AppException

class ErrorMiddleware:
    def handle(self, error):
        return str(error)
""",

        "tasks/email_tasks.py": """
from services.user_service import UserService

class EmailTask:
    def __init__(self):
        self.users = UserService()
""",

        "tasks/report_tasks.py": """
from services.course_service import CourseService

class ReportTask:
    def __init__(self):
        self.courses = CourseService()
""",

        "app.py": """
from controllers.auth_controller import AuthController
from controllers.course_controller import CourseController
from controllers.payment_controller import PaymentController

class EnterpriseApp:
    def __init__(self):
        self.auth = AuthController()
        self.courses = CourseController()
        self.payments = PaymentController()
""",
    }

    # Write initial source files.
    for relative_path, content in files.items():
        file_path = repo_dir / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content.strip() + "\n", encoding="utf-8")

    commit_changes(repo_dir, "initial: create enterprise application")

    # Add different modules and dependency structures.
    layers = [
        "services",
        "repositories",
        "controllers",
        "utils",
        "tasks",
    ]

    import_targets = [
        "models.user",
        "models.course",
        "services.user_service",
        "services.course_service",
        "repositories.user_repository",
        "utils.logger",
        "utils.validators",
    ]

    extra_count = rng.randint(4, 9)

    for index in range(extra_count):
        layer = rng.choice(layers)
        module_name = f"module_{seed}_{index}"

        imported_module = rng.choice(import_targets)

        relative_path = (
            Path(layer) / f"{module_name}.py"
        )

        content = f'''
from {imported_module} import *

class GeneratedModule{seed}_{index}:
    def __init__(self):
        self.version = {rng.randint(1, 10)}

    def process(self, value):
        if value is None:
            return {{"status": "empty"}}

        if isinstance(value, dict):
            return {{"status": "success", "data": value}}

        return {{"status": "received"}}
'''

        file_path = repo_dir / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content.strip() + "\n", encoding="utf-8")

        # Connect generated module to the application graph.
        app_file = repo_dir / "app.py"

        with app_file.open("a", encoding="utf-8") as f:
            f.write(
                f"\nimport {layer}.{module_name}\n"
            )

    commit_changes(repo_dir, "feature: add generated modules")

    # Save the baseline commit BEFORE generating future changes.
    # All model input features will be extracted from this snapshot.
    baseline_commit = get_git_output(
        ["git", "rev-parse", "HEAD"],
        repo_dir,
    )

    # Build the baseline dependency graph before creating future events.
    # Future event members are sampled from dependency neighborhoods rather
    # than being selected completely at random.
    python_paths = sorted(
        path.relative_to(repo_dir).as_posix()
        for path in repo_dir.rglob("*.py")
        if path.is_file()
    )

    if len(python_paths) < 3:
        raise RuntimeError("Synthetic repository needs at least 3 Python files.")

    baseline_builder = DependencyGraphBuilder(repo_dir)
    baseline_graph, _, _ = baseline_builder.build_graph(force_rebuild=True)
    undirected_baseline = baseline_graph.to_undirected()
    available_paths = sorted(set(python_paths) & set(undirected_baseline.nodes()))

    if len(available_paths) < 3:
        raise RuntimeError("Baseline dependency graph has fewer than 3 Python nodes.")

    used_event_groups = set()

    for commit_number in range(3):
        selected_paths = None

        # Retry to avoid repeating an identical synthetic event group.
        for _attempt in range(30):
            seed_file = rng.choice(available_paths)
            one_hop = set(undirected_baseline.neighbors(seed_file))
            two_hop = set()
            for neighbor in one_hop:
                two_hop.update(undirected_baseline.neighbors(neighbor))

            neighborhood = sorted(
                (one_hop | two_hop) - {seed_file}
            )

            # Prefer directly or indirectly connected files. A disconnected
            # fallback is used only for unusually sparse generated graphs.
            if not neighborhood:
                neighborhood = [p for p in available_paths if p != seed_file]

            max_neighbors = min(3, len(neighborhood))
            neighbor_count = rng.randint(1, max_neighbors)
            chosen_neighbors = rng.sample(neighborhood, neighbor_count)
            candidate_group = {seed_file, *chosen_neighbors}

            # Occasionally add one unrelated file as realistic maintenance noise.
            if len(candidate_group) < 4 and rng.random() < 0.25:
                unrelated = [
                    p for p in available_paths
                    if p not in candidate_group
                    and not undirected_baseline.has_edge(seed_file, p)
                ]
                if unrelated:
                    candidate_group.add(rng.choice(unrelated))

            group_key = tuple(sorted(candidate_group))
            if group_key not in used_event_groups:
                used_event_groups.add(group_key)
                selected_paths = sorted(candidate_group)
                break

        if selected_paths is None:
            # Deterministic fallback still keeps the seed connected to a neighbor.
            seed_file = available_paths[commit_number % len(available_paths)]
            neighbors = sorted(undirected_baseline.neighbors(seed_file))
            if not neighbors:
                neighbors = [p for p in available_paths if p != seed_file]
            selected_paths = sorted({seed_file, neighbors[0]})

        for relative_path in selected_paths:
            file_path = repo_dir / relative_path
            with file_path.open("a", encoding="utf-8") as file:
                file.write(
                    f"\\n# Future maintenance event {commit_number}, seed {seed}\\n"
                )

        commit_changes(
            repo_dir,
            f"future: simulated dependency-neighborhood event {commit_number}",
        )
    return repo_dir, baseline_commit


# ============================================================
# GRAPH AND TRAINING DATA EXTRACTION
# ============================================================

def build_repository_record(repo_dir, repo_id, baseline_commit):
    """
    Build model inputs from the baseline commit and labels from later commits.

    Input features:
      - Dependency graph at baseline.
      - Node features and Git history available at baseline.
      - Pair features available at baseline.

    Target:
      - 1 if both files changed in the same future commit.
      - 0 otherwise.
    """
    # --------------------------------------------------------
    # 1. Read future commit changes BEFORE checking out baseline
    # --------------------------------------------------------
    future_commits = get_git_output(
        [
            "git",
            "rev-list",
            "--reverse",
            f"{baseline_commit}..HEAD",
        ],
        repo_dir,
    ).splitlines()

    future_change_sets = []

    for commit_sha in future_commits:
        changed_paths = get_git_output(
            [
                "git",
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "-r",
                commit_sha,
            ],
            repo_dir,
        ).splitlines()

        python_files = {
            Path(path).as_posix()
            for path in changed_paths
            if path.endswith(".py")
        }

        if len(python_files) >= 2:
            future_change_sets.append(python_files)

    if not future_change_sets:
        raise RuntimeError(
            f"{repo_id}: no future co-change events were found. "
            "Check that future commits modify at least two Python files."
        )

    # --------------------------------------------------------
    # 2. Checkout baseline before extracting ANY input features
    # --------------------------------------------------------
    run_cmd(
        ["git", "checkout", "--detach", baseline_commit],
        repo_dir,
    )

    # Builder is created after checkout so its graph/cache is based
    # only on the baseline repository state.
    builder = DependencyGraphBuilder(repo_dir)

    graph, file_to_idx, idx_to_file = builder.build_graph(
        force_rebuild=True
    )

    if len(file_to_idx) < 2:
        raise RuntimeError(
            f"{repo_id}: not enough source files were parsed at baseline."
        )

    _, feature_matrix, feature_dict = builder.extract_node_features(
        graph,
        file_to_idx,
    )

    x_raw = torch.tensor(
        feature_matrix,
        dtype=torch.float32,
    )

    # --------------------------------------------------------
    # 3. Convert baseline graph edges to PyTorch edge_index
    # --------------------------------------------------------
    edge_src = []
    edge_dst = []

    for src_node, dst_node in graph.edges():
        edge_src.append(file_to_idx[src_node])
        edge_dst.append(file_to_idx[dst_node])

    if edge_src:
        edge_index = torch.tensor(
            [edge_src, edge_dst],
            dtype=torch.long,
        )
    else:
        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long,
        )

    # --------------------------------------------------------
    # 4. Extract Git co-change history from baseline ONLY
    # --------------------------------------------------------
    _, _, pair_co_changes = get_commit_history_for_files(
        repo_dir,
        max_commits=100,
    )

    files = sorted(file_to_idx.keys())

    # --------------------------------------------------------
    # 5. Create unique unordered file pairs and future-based labels
    # --------------------------------------------------------
    pair_indices = []
    pair_features = []
    labels = []
    exported_pairs = []

    positive_count = 0

    # One record per unordered pair. Sorting the paths gives a stable,
    # canonical orientation and prevents (A, B) / (B, A) duplication.
    for pair_position, changed_file in enumerate(files):
        for candidate_file in files[pair_position + 1:]:
            features = builder.extract_pair_features(
                changed_file,
                candidate_file,
                graph,
                pair_co_changes,
            )

            direct = (
                graph.has_edge(changed_file, candidate_file)
                or graph.has_edge(candidate_file, changed_file)
            )

            undirected_graph = graph.to_undirected()
            try:
                distance = nx.shortest_path_length(
                    undirected_graph,
                    changed_file,
                    candidate_file,
                )
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                distance = 99

            label = float(
                any(
                    changed_file in commit_files
                    and candidate_file in commit_files
                    for commit_files in future_change_sets
                )
            )

            positive_count += int(label == 1.0)
            pair_indices.append(
                (file_to_idx[changed_file], file_to_idx[candidate_file])
            )
            pair_features.append(features)
            labels.append(label)

            exported_pairs.append({
                "changed_file": changed_file,
                "candidate_file": candidate_file,
                "is_direct_dependency": bool(direct),
                "graph_distance": None if distance == 99 else distance,
                "pair_co_change_frequency": float(features[2]),
                "impact_label": label,
            })

    if not pair_indices:
        raise RuntimeError(
            f"{repo_id}: no training pairs could be generated."
        )

    negative_count = len(labels) - positive_count

    print(
        f"    Future-label distribution: "
        f"{positive_count} positive / {negative_count} negative"
    )

    return {
        "repo_id": repo_id,
        "baseline_commit": baseline_commit,
        "future_commit_count": len(future_commits),
        "future_co_change_events": len(future_change_sets),
        "graph": graph,
        "file_to_idx": file_to_idx,
        "idx_to_file": idx_to_file,
        "x_raw": x_raw,
        "edge_index": edge_index,
        "pair_indices": torch.tensor(
            pair_indices,
            dtype=torch.long,
        ),
        "pair_features": torch.tensor(
            pair_features,
            dtype=torch.float32,
        ),
        "labels": torch.tensor(
            labels,
            dtype=torch.float32,
        ),
        "nodes": [
            {
                "id": file_path,
                "index": index,
                "features": feature_dict.get(file_path, {}),
            }
            for file_path, index in file_to_idx.items()
        ],
        "edges": [
            {
                "source": src_node,
                "target": dst_node,
                "type": "IMPORTS",
            }
            for src_node, dst_node in graph.edges()
        ],
        "pairs": exported_pairs,
    }


# ============================================================
# NORMALIZATION


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_record(record, mean, std):
    record["x"] = (
        record["x_raw"] - mean
    ) / std


# ============================================================
# GRAPH MODEL FORWARD PASS
# ============================================================

def predict_record(model, record, device):
    """Return raw logits and binary labels for BCEWithLogitsLoss."""
    x = record["x"].to(device)
    edge_index = record["edge_index"].to(device)
    pair_indices = record["pair_indices"].to(device)
    pair_features = record["pair_features"].to(device)
    labels = record["labels"].to(device)

    embeddings = model.encode_graph(x, edge_index)

    changed_embeddings = embeddings[pair_indices[:, 0]]
    candidate_embeddings = embeddings[pair_indices[:, 1]]

    logits = model.score_pairs(
        changed_embeddings,
        candidate_embeddings,
        pair_features,
    ).reshape(-1)

    return logits, labels.reshape(-1)


# ============================================================
# EVALUATION
# ============================================================

def evaluate(model, records, criterion, device):
    """Evaluate binary co-change prediction and per-source-file ranking."""
    model.eval()
    all_logits, all_labels = [], []
    source_rankings = {}

    with torch.no_grad():
        for record in records:
            x = record["x"].to(device)
            edge_index = record["edge_index"].to(device)
            pair_indices = record["pair_indices"].to(device)
            pair_features = record["pair_features"].to(device)
            labels = record["labels"].to(device).reshape(-1)
            embeddings = model.encode_graph(x, edge_index)
            left = embeddings[pair_indices[:, 0]]
            right = embeddings[pair_indices[:, 1]]

            # Canonical orientation for BCE; both orientations for query ranking.
            forward_logits = model.score_pairs(left, right, pair_features).reshape(-1)
            reverse_logits = model.score_pairs(right, left, pair_features).reshape(-1)
            # Keep tensors on the model device for the loss calculation.
            # The criterion's pos_weight is also on this device.
            all_logits.append(forward_logits.detach())
            all_labels.append(labels.detach())

            idx_to_file = record["idx_to_file"]
            for row in range(pair_indices.size(0)):
                left_file = idx_to_file[int(pair_indices[row, 0].item())]
                right_file = idx_to_file[int(pair_indices[row, 1].item())]
                label = float(labels[row].item())
                source_rankings.setdefault((record["repo_id"], left_file), []).append(
                    (float(forward_logits[row].item()), label)
                )
                source_rankings.setdefault((record["repo_id"], right_file), []).append(
                    (float(reverse_logits[row].item()), label)
                )

    if not all_logits:
        raise RuntimeError("Evaluation received no repository records.")

    # Calculate BCE while logits, labels, and criterion.pos_weight share
    # the same device (CPU or CUDA). Move copies to CPU only for metrics.
    logits_device = torch.cat(all_logits)
    labels_device = torch.cat(all_labels)
    loss = criterion(logits_device, labels_device).item()

    logits = logits_device.detach().cpu()
    labels = labels_device.detach().cpu()
    predictions = (torch.sigmoid(logits) >= 0.5).float()
    tp = ((predictions == 1) & (labels == 1)).sum().item()
    fp = ((predictions == 1) & (labels == 0)).sum().item()
    fn = ((predictions == 0) & (labels == 1)).sum().item()
    tn = ((predictions == 0) & (labels == 0)).sum().item()
    accuracy = (tp + tn) / max(len(labels), 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    # Macro-average ranking metrics across source files, not across all pairs.
    source_ap, p5, r5, p10, r10 = [], [], [], [], []
    for scored_candidates in source_rankings.values():
        ranked = sorted(scored_candidates, key=lambda item: item[0], reverse=True)
        ranked_labels = [label for _, label in ranked]
        positives = sum(ranked_labels)
        if positives:
            hits, precision_sum = 0, 0.0
            for rank, label in enumerate(ranked_labels, start=1):
                if label == 1.0:
                    hits += 1
                    precision_sum += hits / rank
            source_ap.append(precision_sum / positives)

        for k, p_values, r_values in ((5, p5, r5), (10, p10, r10)):
            top = ranked_labels[:min(k, len(ranked_labels))]
            p_values.append(sum(top) / max(len(top), 1))
            r_values.append(sum(top) / positives if positives else 0.0)

    def mean(values):
        return float(sum(values) / len(values)) if values else 0.0

    return {
        "bce_loss": loss,
        "average_precision": mean(source_ap),
        "precision_at_5": mean(p5),
        "recall_at_5": mean(r5),
        "precision_at_10": mean(p10),
        "recall_at_10": mean(r10),
        "ranking_metric_scope": "macro-average per changed/source file; both pair directions scored",
        "ranking_source_files": len(source_rankings),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn),
        "positive_labels": int((labels == 1).sum().item()),
        "negative_labels": int((labels == 0).sum().item()),
    }


# ============================================================
# DATASET EXPORT


# ============================================================
# DATASET EXPORT
# ============================================================

def export_split(records, output_dir, split_name):
    split_dir = (
        output_dir
        / "temporal_dataset"
        / split_name
    )

    split_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = []

    for record in records:
        repo_dir = split_dir / record["repo_id"]

        repo_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for filename, key in [
            ("nodes.json", "nodes"),
            ("edges.json", "edges"),
            ("training_pairs.json", "pairs"),
        ]:
            (repo_dir / filename).write_text(
                json.dumps(record[key], indent=2),
                encoding="utf-8",
            )

        summary.append({
            "repository": record["repo_id"],
            "nodes": len(record["nodes"]),
            "edges": len(record["edges"]),
            "pairs": len(record["pairs"]),
        })

    (split_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def train_multi_repository_dataset(project_root):
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    repository_root = (
        project_root
        / "test_repos"
        / "synthetic_repositories"
    )

    output_dir = (
        project_root
        / "checkpoints"
        / "multi_repo"
    )

    repository_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Generate 50 independent repositories
    # --------------------------------------------------------

    records = []

    print("\nGenerating synthetic repositories...\n")

    for index in range(NUM_REPOSITORIES):
        repo_id = f"EnterprisePlatform_{index:03d}"

        repo_path = repository_root / repo_id

        repo_path, baseline_commit = generate_repository(
            repo_path,
            RANDOM_SEED + index,
        )

        print(
            f"[{index + 1}/{NUM_REPOSITORIES}] "
            f"Generated {repo_id}"
        )

        record = build_repository_record(
            repo_path,
            repo_id,
            baseline_commit,
        )

        records.append(record)

        print(
            f"    Nodes: {len(record['nodes'])}, "
            f"Edges: {len(record['edges'])}, "
            f"Pairs: {len(record['pairs'])}"
        )

    # --------------------------------------------------------
    # 2. Repository-level split
    # --------------------------------------------------------

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(records)

    train_count = int(0.70 * NUM_REPOSITORIES)
    validation_count = int(0.14 * NUM_REPOSITORIES)

    train_records = records[:train_count]

    validation_records = records[
        train_count:
        train_count + validation_count
    ]

    test_records = records[
        train_count + validation_count:
    ]

    print("\nRepository split:")
    print("Training:", len(train_records))
    print("Validation:", len(validation_records))
    print("Testing:", len(test_records))

    # --------------------------------------------------------
    # 3. Calculate normalization from training data ONLY
    # --------------------------------------------------------

    training_nodes = torch.cat(
        [
            record["x_raw"]
            for record in train_records
        ],
        dim=0,
    )

    mean = training_nodes.mean(dim=0)

    std = training_nodes.std(
        dim=0,
        unbiased=False,
    )

    std = torch.where(
        std < 1e-8,
        torch.ones_like(std),
        std,
    )

    for record in records:
        normalize_record(
            record,
            mean,
            std,
        )

    # --------------------------------------------------------
    # 4. Export train, validation and test datasets
    # --------------------------------------------------------

    export_split(
        train_records,
        output_dir,
        "train",
    )

    export_split(
        validation_records,
        output_dir,
        "validation",
    )

    export_split(
        test_records,
        output_dir,
        "test",
    )

    # --------------------------------------------------------
    # 5. Initialize GraphSAGE
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nTraining device:", device)

    model = GraphSAGEImpactModel(
        in_channels=len(FEATURE_NAMES),
        hidden_dim=HIDDEN_DIM,
        embedding_dim=EMBEDDING_DIM,
        pair_feature_dim=PAIR_FEATURE_DIM,
        use_pair_features=True,
        mlp_hidden_dim=MLP_HIDDEN_DIM,
        dropout=0.1,
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # Future co-change labels are binary and usually imbalanced.
    positive_count = sum(
        int(record["labels"].sum().item())
        for record in train_records
    )
    total_label_count = sum(
        int(record["labels"].numel())
        for record in train_records
    )
    negative_count = total_label_count - positive_count

    if positive_count == 0:
        raise RuntimeError(
            "Training split contains no positive future co-change labels. "
            "Check the synthetic future commit generation."
        )

    # Cap the weight to avoid unstable gradients on highly imbalanced data.
    positive_weight_value = min(
        negative_count / max(positive_count, 1),
        50.0,
    )
    positive_weight = torch.tensor(
        [positive_weight_value],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)

    print(
        f"Training labels: {positive_count} positive, "
        f"{negative_count} negative; "
        f"pos_weight={positive_weight_value:.2f}"
    )

    best_validation_loss = float("inf")
    best_state = None

    training_history = []

    # --------------------------------------------------------
    # 6. Training loop
    # --------------------------------------------------------

    print("\nStarting GraphSAGE training...\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()

        epoch_losses = []

        # Train separately on each repository graph.
        # Node indices from different graphs are never mixed.

        for record in train_records:
            optimizer.zero_grad()

            # Randomize the orientation of each canonical unordered pair
            # on every epoch. Each pair is stored once, while the scorer sees
            # both changed-file/candidate-file roles across training.
            training_record = record.copy()
            oriented_pair_indices = record["pair_indices"].clone()
            flip_mask = torch.rand(oriented_pair_indices.size(0)) < 0.5
            if flip_mask.any():
                oriented_pair_indices[flip_mask] = oriented_pair_indices[flip_mask].flip(dims=[1])
            training_record["pair_indices"] = oriented_pair_indices

            logits, labels = predict_record(
                model,
                training_record,
                device,
            )

            loss = criterion(
                logits,
                labels,
            )

            loss.backward()

            optimizer.step()

            epoch_losses.append(
                loss.item()
            )

        average_training_loss = (
            sum(epoch_losses)
            / len(epoch_losses)
        )

        validation_metrics = evaluate(
            model,
            validation_records,
            criterion,
            device,
        )

        validation_loss = validation_metrics["bce_loss"]

        training_history.append({
            "epoch": epoch,
            "training_bce": average_training_loss,
            "validation": validation_metrics,
        })

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == EPOCHS
        ):
            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Train BCE: {average_training_loss:.5f} | "
                f"Validation BCE: {validation_loss:.5f}"
            )

    # --------------------------------------------------------
    # 7. Restore best validation checkpoint
    # --------------------------------------------------------

    if best_state is None:
        raise RuntimeError(
            "Training did not produce a valid checkpoint."
        )

    model.load_state_dict(best_state)

    # --------------------------------------------------------
    # 8. Final test evaluation
    # --------------------------------------------------------

    test_metrics = evaluate(
        model,
        test_records,
        criterion,
        device,
    )

    print("\nFinal test metrics:")
    print(json.dumps(test_metrics, indent=2))

    # --------------------------------------------------------
    # 9. Prepare compatible checkpoint
    # --------------------------------------------------------

    total_nodes = sum(
        len(record["nodes"])
        for record in records
    )

    total_edges = sum(
        len(record["edges"])
        for record in records
    )

    total_pairs = sum(
        len(record["pairs"])
        for record in records
    )

    config = {
        "in_channels": len(FEATURE_NAMES),
        "hidden_dim": HIDDEN_DIM,
        "embedding_dim": EMBEDDING_DIM,
        "use_pair_features": True,
        "pair_feature_dim": PAIR_FEATURE_DIM,
        "mlp_hidden_dim": MLP_HIDDEN_DIM,
        "dropout": 0.1,
        "feature_names": FEATURE_NAMES,

        "dataset_metadata": {
            "num_repositories": NUM_REPOSITORIES,
            "train_repositories": len(train_records),
            "validation_repositories": len(validation_records),
            "test_repositories": len(test_records),
            "num_files": total_nodes,
            "num_edges": total_edges,
            "num_training_pairs": total_pairs,
            "epochs_trained": EPOCHS,
            "best_validation_bce": best_validation_loss,
            "test_metrics": test_metrics,

            "label_type": "future_commit_co_change",

            "label_rule": (
                "1.0 if both files are changed in the same future commit; "
                "0.0 otherwise"
            ),
            "prediction_cutoff": (
                "All graph, node and pair input features are extracted "
                "from the baseline commit. Labels are extracted only from "
                "commits after the baseline."
            ),
            "positive_class_weight": positive_weight_value,
            "future_label_source": "synthetic future Git commits",
            "label_semantics": (
                "Weak proxy for future co-change, not verified causal impact."
            ),
            "synthetic_data_warning": (
                "Do not report these metrics as real-world repository accuracy. "
                "Evaluate on held-out real repositories and temporal commits."
            ),
            "future_event_count_per_repository": 3,
            "future_event_size": "2-4 Python files, seeded from baseline dependency neighborhoods",
            "future_event_sampling": (
                "Seed file plus one-hop/two-hop baseline dependency neighbors; "
                "occasional unrelated maintenance-noise file."
            ),
            "pair_sampling": "one canonical unordered pair per two distinct files",
        },

        "normalization": {
            "mean": mean.tolist(),
            "std": std.tolist(),
        },
    }

    checkpoint_path = (
        output_dir / "graphsage_impact_temporal.pt"
    )

    config_path = (
        output_dir / "temporal_config.json"
    )

    history_path = (
        output_dir / "temporal_training_history.json"
    )

    metrics_path = (
        output_dir / "temporal_evaluation_metrics.json"
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config,
        "training_mean": mean.tolist(),
        "training_std": std.tolist(),
    }

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    config_path.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    history_path.write_text(
        json.dumps(training_history, indent=2),
        encoding="utf-8",
    )

    metrics_path.write_text(
        json.dumps({
            "best_validation_bce": best_validation_loss,
            "test_metrics": test_metrics,
        }, indent=2),
        encoding="utf-8",
    )

    print("\n========================================")
    print("MULTI-REPOSITORY TRAINING COMPLETED")
    print("========================================")

    print("Repositories:", NUM_REPOSITORIES)
    print("Total nodes:", total_nodes)
    print("Total edges:", total_edges)
    print("Total pairs:", total_pairs)

    print("\nCheckpoint:", checkpoint_path)
    print("Config:", config_path)
    print("History:", history_path)
    print("Metrics:", metrics_path)

    print(
        "\nExisting checkpoints/graphsage_impact.pt "
        "was NOT overwritten."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent

    train_multi_repository_dataset(
        PROJECT_ROOT
    )
