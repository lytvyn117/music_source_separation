"""Run the current MUSDB18-HQ/MoisesDB evaluator from a checkout."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from music_separation.evaluation.evaluator import main

if __name__ == "__main__":
    main()
