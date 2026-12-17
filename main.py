"""
Main entry point for the Dynamic Change-Impact Prediction System backend.
Starts the FastAPI application with Uvicorn.
"""

import os
import sys
from pathlib import Path

# Ensure project root and venv site-packages are accessible in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
VENV_SITE_PACKAGES = PROJECT_ROOT / "venv" / "Lib" / "site-packages"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if VENV_SITE_PACKAGES.exists() and str(VENV_SITE_PACKAGES) not in sys.path:
    sys.path.append(str(VENV_SITE_PACKAGES))

from backend.api import app

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"Starting Change-Impact Prediction Backend on http://{host}:{port} ...")
    uvicorn.run("main:app", host=host, port=port, reload=True)
