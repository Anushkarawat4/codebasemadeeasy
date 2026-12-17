"""
FastAPI Backend Application for Dynamic Change-Impact Prediction System.
Exposes RESTful endpoints for repository inspection, git change detection,
GraphSAGE impact analysis, and graph visualization.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.models.graphsage_impact import CheckpointMissingError, ModelManager
from backend.pipeline import AnalysisPipeline

app = FastAPI(
    title="Intelligent Codebase Change-Impact Prediction API",
    description="GraphSAGE-based Dynamic Change-Impact Analysis for Software Repositories",
    version="1.0.0",
)

# CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
model_manager = ModelManager()
active_pipeline: Optional[AnalysisPipeline] = None

# Default workspace root
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


def get_pipeline() -> AnalysisPipeline:
    """Ensure an active repository pipeline exists, falling back to default test repo."""
    global active_pipeline
    if active_pipeline is None:
        default_repo = WORKSPACE_ROOT / "test_repos" / "CodeAnalyzerTest"
        if default_repo.exists():
            try:
                active_pipeline = AnalysisPipeline(str(default_repo), model_manager)
            except Exception as e:
                pass
    if active_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No repository currently loaded. Please call POST /api/repository/load first.",
        )
    return active_pipeline


# ==========================================================
# PYDANTIC SCHEMAS
# ==========================================================

class LoadRepoRequest(BaseModel):
    repository_path: str = Field(..., description="Absolute or relative path to a local Git repository")


class AnalyzeImpactRequest(BaseModel):
    changed_files: Optional[List[str]] = Field(
        None, description="List of changed file paths. If omitted, detects uncommitted working tree changes."
    )
    aggregation: str = Field(
        "max", description="Aggregation strategy across multiple changed files: 'max' or 'mean'"
    )


class ReloadModelRequest(BaseModel):
    checkpoint_path: Optional[str] = Field(None, description="Optional custom checkpoint file path")


# ==========================================================
# REPOSITORY & GIT ENDPOINTS
# ==========================================================

@app.post("/api/repository/load")
def load_repository(req: LoadRepoRequest):
    """Load and validate a local Git repository."""
    global active_pipeline
    path = Path(req.repository_path).resolve()

    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository path does not exist: {path}",
        )

    if not path.is_dir():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Path is not a directory: {path}",
        )

    try:
        active_pipeline = AnalysisPipeline(str(path), model_manager)
        status_info = active_pipeline.get_repository_status()
        return {
            "success": True,
            "message": f"Repository '{path.name}' loaded successfully.",
            "status": status_info,
        }
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load repository: {exc}",
        )


@app.get("/api/repository/status")
def get_repository_status():
    """Return repository information, Git branch, latest commit, and working tree changes."""
    pipeline = get_pipeline()
    try:
        return pipeline.get_repository_status()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error inspecting repository status: {exc}",
        )


@app.get("/api/repository/files")
def get_repository_files():
    """Return list of supported source-code files in the repository."""
    pipeline = get_pipeline()
    return {
        "repository": pipeline.repo_path.name,
        "files": pipeline.get_source_files(),
    }


@app.get("/api/repository/graph")
def get_repository_graph():
    """Return the current file-level dependency graph and node features."""
    pipeline = get_pipeline()
    try:
        return pipeline.get_graph_data()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error constructing dependency graph: {exc}",
        )


@app.get("/api/repository/changes")
def get_repository_changes():
    """Return files modified, added, deleted, renamed, or untracked in the working tree."""
    pipeline = get_pipeline()
    try:
        changes = pipeline.get_changes()
        return {
            "repository": pipeline.repo_path.name,
            "changed_files_count": len(changes),
            "changes": changes,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error detecting working tree changes: {exc}",
        )


@app.get("/api/repository/diff")
def get_diff(file: str = Query(..., description="Relative file path in repository")):
    """Get the Git diff for a specific file relative to HEAD."""
    pipeline = get_pipeline()
    try:
        diff_text = pipeline.get_diff(file)
        return {
            "file": file,
            "diff": diff_text,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating diff: {exc}",
        )


# ==========================================================
# IMPACT ANALYSIS ENDPOINTS
# ==========================================================

@app.post("/api/impact/analyze")
def analyze_change_impact(req: Optional[AnalyzeImpactRequest] = None):
    """
    Trigger dynamic impact analysis for changed files using GraphSAGE.
    """
    pipeline = get_pipeline()
    changed_files = req.changed_files if req else None
    aggregation = req.aggregation if req else "max"

    try:
        results = pipeline.run_impact_analysis(
            target_changed_files=changed_files,
            aggregation=aggregation,
        )
        return results
    except CheckpointMissingError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "MODEL_CHECKPOINT_MISSING",
                "message": str(exc),
                "setup_required": True,
                "instructions": (
                    "Place your trained GraphSAGE checkpoint at 'checkpoints/graphsage_impact.pt' "
                    "and 'checkpoints/config.json'. Model training artifacts are strictly required "
                    "for genuine impact predictions; mock or fabricated data will not be presented."
                ),
                "model_status": model_manager.get_status(),
            },
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis failed: {exc}",
        )


@app.get("/api/impact/results/{analysis_id}")
def get_impact_results(analysis_id: str):
    """Retrieve saved impact analysis ranking results by ID."""
    pipeline = get_pipeline()
    result = pipeline.get_analysis_result(analysis_id)
    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis ID '{analysis_id}' not found.",
        )
    return result


@app.get("/api/impact/graph/{analysis_id}")
def get_impact_graph(analysis_id: str):
    """Retrieve the decorated dependency graph for a specific impact analysis."""
    pipeline = get_pipeline()
    result = pipeline.get_analysis_result(analysis_id)
    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis ID '{analysis_id}' not found.",
        )
    return result.get("decorated_graph", {})


# ==========================================================
# MODEL MANAGEMENT ENDPOINTS
# ==========================================================

@app.get("/api/model/status")
def get_model_status():
    """Return status of trained checkpoint, feature schema, device, and paths."""
    return model_manager.get_status()


@app.post("/api/model/reload")
def reload_model(req: Optional[ReloadModelRequest] = None):
    """Reload trained model checkpoint and normalization statistics."""
    custom_path = req.checkpoint_path if req else None
    success = model_manager.reload(custom_path)
    return {
        "success": success,
        "status": model_manager.get_status(),
    }
