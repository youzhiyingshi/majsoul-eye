"""项目内共享路径。"""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
ASSETS_TILES = REPO_ROOT / "assets" / "tiles"
MODELS_DIR = REPO_ROOT / "models"
OUT_DIR = REPO_ROOT / "out"
PROBE_DIR = REPO_ROOT / "probe"
DATA_DIR = REPO_ROOT / "data"
