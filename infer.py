"""Root CLI entry point for Exp22 stereo vocal/instrumental separation."""
import sys

sys.dont_write_bytecode = True

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
EXP22_DIR = REPO_ROOT / "exp22_capacity_bleed_fix"
if str(EXP22_DIR) not in sys.path:
    sys.path.insert(0, str(EXP22_DIR))

from infer import (  # noqa: E402, F401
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
