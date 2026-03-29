"""Repository root and data locations (run scripts from this directory or set PYTHONPATH)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS_DIR = ROOT / "data" / "datasets"
TARGETS_DIR = ROOT / "data" / "targets"
MODELS_DIR = ROOT / "models"
