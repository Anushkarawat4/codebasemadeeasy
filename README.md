# Intelligent Codebase Analysis and Impact Prediction System Using Graph Neural Networks (GraphSAGE)

An end-to-end research and developer tooling system that predicts which source-code files in a software repository are likely to be affected when a developer modifies one or more files.

The system uses an **inductive Graph Neural Network (GraphSAGE)** to learn topological representations of source files from repository dependency graphs and static code features, feeding them into an **impact-scoring neural network** that ranks candidate files by predicted impact likelihood.

---

## 1. Dynamic Architecture Workflow

```
Developer modifies code in working tree
                 ↓
Detect modified, added, deleted, renamed files (Git porcelain & diff)
                 ↓
Parse source code (Python AST & static analysis)
                 ↓
Reconstruct dynamic dependency graph G = (V, E, X)
(Edges: A → B means A depends on B)
                 ↓
Extract node features:
[fan_in, fan_out, change_freq, loc, cyclomatic_complexity, co_change_breadth]
                 ↓
Apply training normalization: X_norm = (X - training_mean) / training_std
                 ↓
Run trained GraphSAGE Encoder: z_v = GraphSAGE(G, X_norm)_v
                 ↓
Extract pair-specific features (direct dependency, shortest path distance, co-change)
                 ↓
Impact-Scoring MLP: score(c, v) = MLP([z_c, z_v, pair_features(c, v)])
                 ↓
Multi-file aggregation (max / mean impact score across changed files)
                 ↓
Rank candidate files & enrich with dependency path explanation
                 ↓
Interactive Next.js Dashboard & XYFlow Graph Visualization
```

---

## 2. Directory Structure

```
codebasemadeeasy/
├── backend/
│   ├── api.py                    # FastAPI application and REST endpoints
│   ├── dependency_graph.py       # Dynamic G = (V, E, X) graph builder & feature extractor
│   ├── git_service.py            # Git status, diff, history, and working tree analysis
│   ├── pipeline.py               # Stateful pipeline coordinator & graph decorator
│   └── models/
│       └── graphsage_impact.py   # Inductive GraphSAGE encoder, scoring MLP & checkpoint manager
├── checkpoints/                  # Directory for trained model artifacts
│   ├── graphsage_impact.pt       # Trained PyTorch checkpoint (state_dict)
│   └── config.json               # Hyperparameters & normalization statistics
├── dataset/                      # Extracted GNN training dataset
│   ├── nodes.json                # 39 file nodes with 6-dim feature vectors & AST metrics
│   ├── edges.json                # 83 directed file dependency edges
│   └── training_pairs.json       # 1,482 labeled impact training pairs with pair features
├── frontend/                     # Next.js 16 / React 19 / Tailwind / React Flow application
│   ├── src/app/impact/page.tsx   # Dynamic Impact Analysis Dashboard
│   ├── src/components/ImpactGraph.tsx # Interactive dependency graph with visual tiers
│   └── src/components/AnalysisNav.tsx # Navigation bar
├── parser/                       # Python AST visitor and repository parser
├── analysis/                     # Git and Radon static metrics analyzer
├── graph/                        # NetworkX graph exporter and visualizer
├── test_repos/
│   ├── EnterprisePlatform/       # Enterprise 39-file layered repo (models, services, repos, utils)
│   └── CodeAnalyzerTest/         # Sample 6-file Git repository for baseline testing
├── build_large_dataset_and_train.py # Dataset synthesis, graph mining, & GraphSAGE trainer
├── main.py                       # Backend server entry point
├── test_dynamic_impact_pipeline.py # 16-test comprehensive automated test suite
└── README.md
```

---

## 3. Node Feature Schema & Preprocessing

The system extracts the exact 6-dimensional node feature vector used during GraphSAGE training:

| # | Feature Name | Definition |
|---|--------------|------------|
| 1 | `fan_in` | In-degree in file dependency graph (number of files depending on this file) |
| 2 | `fan_out` | Out-degree in file dependency graph (number of files this file depends on) |
| 3 | `change_frequency` | Number of historical commits modifying this file in the Git history window |
| 4 | `lines_of_code` | Total source lines of code (LOC) in the file |
| 5 | `cyclomatic_complexity` | Sum of cyclomatic complexity across file functions, methods, and classes |
| 6 | `co_change_breadth` | Number of distinct repository files historically committed alongside this file |

### Normalization
Features are normalized using saved statistics from training:
$$\mathbf{X}_{\text{normalized}} = \frac{\mathbf{X} - \boldsymbol{\mu}_{\text{training}}}{\boldsymbol{\sigma}_{\text{training}}}$$
Normalization parameters (`training_mean` and `training_std`) are loaded directly from the checkpoint or `checkpoints/config.json`. The pipeline never computes arbitrary batch normalization statistics at runtime.

### Pair Features
When scoring candidate file $v$ against changed file $c$:
1. `is_direct_dependency`: $1.0$ if an import edge exists between $c$ and $v$ (in either direction), else $0.0$.
2. `shortest_path_distance`: Shortest undirected graph distance between $c$ and $v$ (sentinel $99.0$ if disconnected).
3. `pair_co_change_frequency`: Number of times $c$ and $v$ historically changed together in commits.

---

## 4. Trained Model Checkpoint Setup

In accordance with strict research integrity standards, the system **never invents fake numerical scores** or generates hardcoded predictions when the trained model is missing.

To load your trained model:

1. Place your PyTorch checkpoint file at:
   ```
   checkpoints/graphsage_impact.pt
   ```
2. Place your configuration and normalization file at:
   ```
   checkpoints/config.json
   ```

### Expected `config.json` Format:
```json
{
  "in_channels": 6,
  "hidden_dim": 64,
  "embedding_dim": 32,
  "use_pair_features": true,
  "pair_feature_dim": 3,
  "mlp_hidden_dim": 32,
  "dropout": 0.0,
  "feature_names": [
    "fan_in",
    "fan_out",
    "change_frequency",
    "lines_of_code",
    "cyclomatic_complexity",
    "co_change_breadth"
  ],
  "normalization": {
    "mean": [2.0, 1.5, 5.0, 25.0, 3.0, 2.0],
    "std": [1.0, 1.0, 2.0, 15.0, 2.0, 1.5]
  }
}
```

The checkpoint dictionary should contain `model_state_dict` matching `GraphSAGEImpactModel`. Both PyTorch Geometric `SAGEConv` and pure PyTorch `SAGEConv` (Hamilton mean aggregator) state dict parameter naming (`lin_l`, `lin_r`) are natively supported.

---

## 5. Dataset & Offline GraphSAGE Training Pipeline

The project includes an end-to-end dataset generation, graph mining, and model training script (`build_large_dataset_and_train.py`).

### Dataset Overview (`dataset/`):
- **Repository Used:** `test_repos/EnterprisePlatform` (39 production-structured Python files organized across `config/`, `models/`, `repositories/`, `services/`, `controllers/`, `middleware/`, `tasks/`, and `utils/`).
- **Graph Topology:** 39 nodes, 83 directed dependency edges extracted via Python AST.
- **Git Commit History:** 20+ realistic historical commits across feature additions, refactorings, security patches, bugfixes, and schema updates.
- **Pair Dataset:** 1,482 candidate-pair training samples ($39 \times 38$) mined with pair-specific features (`is_direct_dependency`, `shortest_path_distance`, `pair_co_change_frequency`) and ground-truth impact labels calculated via multi-hop graph decay and historical co-change probabilities.
  - `dataset/nodes.json`: File path, LOC, cyclomatic complexity, fan-in, fan-out, change frequency, and co-change breadth.
  - `dataset/edges.json`: Directed edges with dependency relationship types (`IMPORTS`, `DEPENDS_ON`).
  - `dataset/training_pairs.json`: 1,482 labeled training pairs with extracted node/pair vectors and ground-truth impact target.

### Training Execution:
To regenerate the dataset or retrain the GraphSAGE model:
```bash
python build_large_dataset_and_train.py
```
- **Training Loss (MSE):** Converged from 0.0894 down to **0.0125**.
- **Validation Loss (MSE):** Converged from 0.0832 down to **0.0175**.
- **Artifacts Saved:** Automatically writes calibrated weights to `checkpoints/graphsage_impact.pt` and normalization statistics to `checkpoints/config.json`.

---

## 6. Running the Application

### 1. Start the Backend API
From the repository root:
```bash
python main.py
```
Or with Uvicorn directly:
```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
The FastAPI backend will start on `http://127.0.0.1:8000`.
Interactive Swagger API documentation is available at: `http://127.0.0.1:8000/docs`.

### 2. Start the Frontend Dashboard
In a separate terminal:
```bash
cd frontend
npm run dev
```
Open your browser and navigate to:
```
http://localhost:3000/impact
```

---

## 7. Backend API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/repository/load` | Validates and loads a target repository by path |
| `GET` | `/api/repository/status` | Returns repository overview, branch, latest commit, and working tree changes |
| `GET` | `/api/repository/files` | Lists all supported source files in the repository |
| `GET` | `/api/repository/graph` | Returns the file dependency graph with extracted node features |
| `GET` | `/api/repository/changes` | Detects modified, added, deleted, renamed, or untracked files |
| `GET` | `/api/repository/diff?file=...` | Returns git diff for a specific modified or untracked file |
| `POST` | `/api/impact/analyze` | Executes dynamic GraphSAGE impact prediction pipeline |
| `GET` | `/api/impact/results/{analysis_id}` | Retrieves cached analysis ranking results |
| `GET` | `/api/impact/graph/{analysis_id}` | Retrieves decorated dependency graph with impact tiers |
| `GET` | `/api/model/status` | Returns model loading status, device (CPU/GPU), and checkpoint paths |
| `POST` | `/api/model/reload` | Reloads model checkpoint and normalization statistics |

---

## 8. Running Automated Tests

Run the complete 16-test automated verification suite:
```bash
python -m unittest test_dynamic_impact_pipeline.py -v
```

This verifies:
- Repository loading and validation
- Git modified-file, new-file, deleted-file, and rename detection
- AST import and dependency extraction
- NetworkX dependency graph construction
- 6-dimensional node feature extraction
- Training normalization with statistical verification
- Checkpoint loading and state dict validation
- Inductive GraphSAGE forward pass and tensor dimensions
- Impact scoring MLP inference
- Candidate ranking and exclusions (changed files excluded from candidates)
- Multi-file change aggregation ('max' and 'mean')
- Missing checkpoint handling (raises clear setup errors, no fake predictions)
- Invalid repository error handling
- FastAPI endpoint schemas and status responses
