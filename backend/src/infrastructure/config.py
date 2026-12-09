"""Centralized path and environment configuration for EXON-FACE."""
import os
from pathlib import Path

# Project root: G:\EXON2 (4 levels up from backend/src/infrastructure/config.py)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = Path(__file__).resolve().parents[2]


def get_models_dir() -> Path:
    """Returns the configured models directory, defaulting to <PROJECT_ROOT>/models."""
    env_val = os.environ.get("EXON_MODELS_DIR")
    return Path(env_val).resolve() if env_val else (PROJECT_ROOT / "models")


def get_datasets_dir() -> Path:
    """Returns the configured datasets directory, defaulting to <BACKEND_ROOT>/datasets."""
    env_val = os.environ.get("EXON_DATASETS_DIR")
    return Path(env_val).resolve() if env_val else (BACKEND_ROOT / "datasets")


def get_outputs_dir() -> Path:
    """Returns the configured outputs directory, defaulting to <BACKEND_ROOT>/outputs."""
    env_val = os.environ.get("EXON_OUTPUTS_DIR")
    return Path(env_val).resolve() if env_val else (BACKEND_ROOT / "outputs")


def get_db_path() -> Path:
    """Returns the configured SQLite database path, defaulting to <BACKEND_ROOT>/exon_metadata.db."""
    env_val = os.environ.get("EXON_DB_PATH")
    return Path(env_val).resolve() if env_val else (BACKEND_ROOT / "exon_metadata.db")
