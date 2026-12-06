"""Fast CPU unit tests for Exp22 CLI inference (fp32, fp16 fallback, non-ASCII paths, resampling)."""
import sys

sys.dont_write_bytecode = True

import importlib.util
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

TESTS_DIR = Path(__file__).resolve().parent
EXP22_DIR = TESTS_DIR.parent
REPO_ROOT = EXP22_DIR.parent

if str(EXP22_DIR) not in sys.path:
    sys.path.insert(0, str(EXP22_DIR))

import infer as exp22_infer  # noqa: E402
from model_exp22 import SeparatorExp22  # noqa: E402


def _load_root_infer_module():
    spec = importlib.util.spec_from_file_location("root_infer", REPO_ROOT / "infer.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_synthetic_wav(path: Path, wave_2t: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        sf.write(fh, wave_2t.T, sr, format="WAV", subtype="FLOAT")


def test_fp32_and_fp16_checkpoint_loading_and_fallback(tmp_path: Path) -> None:
    torch.manual_seed(42)
    ref_model = SeparatorExp22(checkpoint_blocks=False).float().eval()
    state = ref_model.state_dict()

    fp32_path = tmp_path / "best_ema.pt"
    fp16_path = tmp_path / "best_ema_fp16.pt"
    torch.save({"step": 36000, "weights": state}, fp32_path)
    torch.save({"step": 36000, "weights": {k: v.half() for k, v in state.items()}}, fp16_path)

    model_f32, meta_f32, dev_f32 = exp22_infer.load_model_exp22(fp32_path, device="cpu")
    model_f16, meta_f16, dev_f16 = exp22_infer.load_model_exp22(fp16_path, device="cpu")

    assert dev_f32 == torch.device("cpu")
    assert dev_f16 == torch.device("cpu")
    assert meta_f32["step"] == 36000
    assert meta_f16["step"] == 36000
    assert all(p.dtype == torch.float32 for p in model_f32.parameters())
    assert all(p.dtype == torch.float32 for p in model_f16.parameters())
    assert not model_f32.training and not model_f16.training

    rng = np.random.default_rng(7)
    mix = (0.1 * rng.standard_normal((2, 12000))).astype(np.float32)
    v32, i32 = exp22_infer.separate_waveform_exp22(
        model_f32, mix, overlap=0.5, device="cpu", chunk_samples=8192, batch_size=2
    )
    v16, i16 = exp22_infer.separate_waveform_exp22(
        model_f16, mix, overlap=0.5, device="cpu", chunk_samples=8192, batch_size=2
    )

    assert v32.shape == mix.shape and i32.shape == mix.shape
    assert np.isfinite(v32).all() and np.isfinite(i32).all()
    assert np.isfinite(v16).all() and np.isfinite(i16).all()
    assert np.max(np.abs(v32 + i32 - mix)) <= 1e-5
    assert np.max(np.abs(v16 + i16 - mix)) <= 1e-5
    assert np.max(np.abs(v32 - v16)) <= 5e-3

    # Verify automatic fallback from missing best_ema.pt -> best_ema_fp16.pt
    fp32_path.unlink()
    assert exp22_infer.resolve_checkpoint_path(fp32_path) == fp16_path
    model_fb, meta_fb, _ = exp22_infer.load_model_exp22(fp32_path, device="cpu")
    assert meta_fb["checkpoint_path"] == str(fp16_path)
    assert all(p.dtype == torch.float32 for p in model_fb.parameters())


def test_non_ascii_resampling_and_cli_single_and_dir(tmp_path: Path) -> None:
    root_infer = _load_root_infer_module()

    torch.manual_seed(99)
    ref_model = SeparatorExp22(checkpoint_blocks=False).float().eval()
    ckpt_path = tmp_path / "best_ema_fp16.pt"
    torch.save(
        {"step": 36000, "weights": {k: v.half() for k, v in ref_model.state_dict().items()}},
        ckpt_path,
    )

    # 0.25s at 22050 Hz -> resampled to 44100 Hz (11025 frames)
    rng = np.random.default_rng(123)
    audio_22k = (0.1 * rng.standard_normal((2, 5512))).astype(np.float32)
    non_ascii_wav = tmp_path / "inputs" / "пісня_тест_曲.wav"
    _write_synthetic_wav(non_ascii_wav, audio_22k, sr=22050)

    loaded, info = exp22_infer.read_audio_file(non_ascii_wav, target_sr=44100)
    assert loaded.shape == (2, 11024)
    assert info["resampled"] is True
    assert info["sample_rate"] == 44100

    # Test single-file CLI via root infer.py
    single_out = tmp_path / "out_single"
    rc = root_infer.main(
        [
            "--input",
            str(non_ascii_wav),
            "--output",
            str(single_out),
            "--checkpoint",
            str(tmp_path / "best_ema.pt"),
            "--overlap",
            "0.5",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    for stem_name in ("vocals.wav", "instrumental.wav"):
        stem_path = single_out / stem_name
        assert stem_path.is_file()
        with stem_path.open("rb") as fh:
            y, sr = sf.read(fh, dtype="float32", always_2d=True)
        assert sr == 44100
        assert y.shape == (11024, 2)
        assert np.isfinite(y).all()

    # Test directory batch mode via exp22_infer
    dir_out = tmp_path / "out_dir"
    results = exp22_infer.run_inference(
        non_ascii_wav.parent,
        dir_out,
        checkpoint_path=ckpt_path,
        overlap=0.5,
        device="cpu",
        chunk_samples=8192,
        batch_size=2,
    )
    assert len(results) == 1
    assert (dir_out / "пісня_тест_曲" / "vocals.wav").is_file()
    assert (dir_out / "пісня_тест_曲" / "instrumental.wav").is_file()
