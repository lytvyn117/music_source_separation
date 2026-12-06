"""Repository locations; independent of the current working directory."""
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("MUSIC_SEPARATION_ROOT", PACKAGE_ROOT.parents[1])).resolve()
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
EXP10_DIR = EXPERIMENTS_DIR / "exp10_scratch"
EXP21_DIR = EXPERIMENTS_DIR / "exp21_expanded_data"
EXP22_DIR = EXPERIMENTS_DIR / "exp22_capacity_bleed_fix"
CONFIG_PATH = REPO_ROOT / "configs" / "training" / "exp22.json"
