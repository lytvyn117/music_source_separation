"""Run the Exp22 trainer from a checkout; see --help for explicit actions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from music_separation.training.trainer import main

if __name__ == "__main__":
    main()
