"""Run the current separator from a checkout: python infer.py --input song.wav."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SOURCE_DIR = REPO_ROOT / "src"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from music_separation.inference.separate import (  # noqa: E402, F401
    AUDIO_EXTENSIONS,
    DEFAULT_CHECKPOINT,
    DEFAULT_OUTPUT_DIR,
    FALLBACK_FP16_CHECKPOINT,
    build_arg_parser,
    extract_weights,
    load_model_exp22,
    main,
    read_audio_file,
    resolve_checkpoint_path,
    resolve_device,
    run_inference,
    separate_waveform_exp22,
    write_wav_file,
)

if __name__ == "__main__":
    raise SystemExit(main())
