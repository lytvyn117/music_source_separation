"""Unit tests for exp21_eval inference engine, MUSDB18-HQ guard, metrics, and CLI."""
import sys

sys.dont_write_bytecode = True

import io
import math
from pathlib import Path
import shutil
from tempfile import mkdtemp
import unittest
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch

TESTS_DIR = Path(__file__).resolve().parent
EXP21_EVAL_DIR = TESTS_DIR.parent
REPO_ROOT = EXP21_EVAL_DIR.parent
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP21_EVAL_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_musdb_exp21 import (
    MUSDB_STEMS,
    MusdbGuardError,
    StrictMusdbTestArchive,
    aggregate_musdb_rows,
    assert_musdb_test_member,
    compute_1s_median_sdr,
    compute_global_csdr,
    compute_musdb_song_metrics,
    compute_side_sdr_exp21,
    compute_vocal_bleed_exp21,
    is_musdb_train_overlap_song,
    normalize_musdb_artist,
)
from infer_exp21 import (
    DEFAULT_CHECKPOINT_PATH,
    EXPECTED_MODEL_PARAMETERS,
    SAMPLE_RATE,
    extract_state_dict,
    load_separator_exp21,
    main as infer_main,
    separate_waveform,
)


class _IdentitySeparator(torch.nn.Module):
    def forward(self, x: torch.Tensor):
        return x.clone(), torch.zeros_like(x)


class _LRAsymmetricSeparator(torch.nn.Module):
    """Intentionally L/R-asymmetric separator to verify TTA symmetrization."""

    def forward(self, x: torch.Tensor):
        v = torch.empty_like(x)
        v[:, 0, :] = 0.7 * x[:, 0, :] + 0.1 * x[:, 1, :]
        v[:, 1, :] = 0.3 * x[:, 1, :]
        return v, x - v


def _write_wav_bytes(audio_2t: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio_2t.T, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


class TestExp21EvalToolkit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.model, cls.meta = load_separator_exp21(
            DEFAULT_CHECKPOINT_PATH,
            arm="ema",
            device=cls.device,
        )

    def test_01_checkpoint_loader_best_ema_and_arm_validation(self) -> None:
        self.assertEqual(self.meta["n_parameters"], EXPECTED_MODEL_PARAMETERS)
        self.assertEqual(self.meta["step"], 34000)
        self.assertEqual(self.meta["arm"], "ema")
        self.assertFalse(self.model.training)

        x = torch.randn(1, 2, 44100, device=self.device, dtype=torch.float32) * 0.1
        with torch.inference_mode():
            v, i = self.model(x)
        self.assertEqual(v.shape, x.shape)
        self.assertEqual(i.shape, x.shape)
        self.assertTrue(torch.isfinite(v).all().item())
        self.assertTrue(torch.isfinite(i).all().item())
        self.assertLessEqual(float((v + i - x).abs().max().item()), 1e-5)

        # Verify extract_state_dict arm handling
        ema_only = {"weights_type": "ema", "weights": {"a": torch.zeros(1)}}
        sd, src = extract_state_dict(ema_only, arm="ema")
        self.assertIn("a", sd)
        self.assertEqual(src, "weights(ema)")
        with self.assertRaises(ValueError):
            extract_state_dict(ema_only, arm="raw")

        both_arms = {
            "raw_model": {"a": torch.ones(1)},
            "ema": {"weights": {"a": torch.zeros(1)}},
        }
        sd_raw, src_raw = extract_state_dict(both_arms, arm="raw")
        self.assertEqual(src_raw, "raw_model")
        self.assertEqual(float(sd_raw["a"].item()), 1.0)
        sd_ema, src_ema = extract_state_dict(both_arms, arm="ema")
        self.assertEqual(src_ema, "ema.weights")
        self.assertEqual(float(sd_ema["a"].item()), 0.0)

    def test_02_overlap_add_identity_reconstruction(self) -> None:
        id_model = _IdentitySeparator().eval()
        rng = np.random.default_rng(123)
        lengths = (50_000, 176_400, 250_123, 352_800, 411_777)
        for length in lengths:
            mix = (0.25 * rng.standard_normal((2, length))).astype(np.float32)
            for mode in ("baseline", "dense"):
                res = separate_waveform(
                    id_model,
                    mix,
                    mode=mode,
                    device="cpu",
                    chunk_samples=176_400,
                    batch_size=4,
                    precision="fp32",
                    mixture_consistency=True,
                )
                err_v = float(np.max(np.abs(res["vocals"] - mix)))
                err_mix = float(np.max(np.abs(res["vocals"] + res["instrumental"] - mix)))
                self.assertLessEqual(err_v, 1e-5, f"mode={mode}, len={length}, err_v={err_v}")
                self.assertLessEqual(err_mix, 1e-5, f"mode={mode}, len={length}, err_mix={err_mix}")

    def test_03_lr_swap_tta_equivariance(self) -> None:
        rng = np.random.default_rng(456)
        mix = (0.15 * rng.standard_normal((2, 200_000))).astype(np.float32)
        mix[0] *= 1.4
        mix_swapped = np.ascontiguousarray(mix[::-1, :])

        # 3a: Intentionally asymmetric model: dense is NOT equivariant, dense_lr_tta IS.
        asym = _LRAsymmetricSeparator().eval()
        dense_a = separate_waveform(asym, mix, mode="dense", device="cpu", chunk_samples=176_400)
        dense_b = separate_waveform(asym, mix_swapped, mode="dense", device="cpu", chunk_samples=176_400)
        self.assertGreater(float(np.max(np.abs(dense_a["vocals"] - dense_b["vocals"][::-1, :]))), 1e-2)

        tta_a = separate_waveform(asym, mix, mode="dense_lr_tta", device="cpu", chunk_samples=176_400)
        tta_b = separate_waveform(asym, mix_swapped, mode="dense_lr_tta", device="cpu", chunk_samples=176_400)
        self.assertLessEqual(float(np.max(np.abs(tta_a["vocals"] - tta_b["vocals"][::-1, :]))), 1e-6)

        # 3b: Real SeparatorExp20 in FP32
        real_a = separate_waveform(
            self.model,
            mix,
            mode="dense_lr_tta",
            device=self.device,
            batch_size=4,
            precision="fp32",
        )
        real_b = separate_waveform(
            self.model,
            mix_swapped,
            mode="dense_lr_tta",
            device=self.device,
            batch_size=4,
            precision="fp32",
        )
        err_v = float(np.max(np.abs(real_a["vocals"] - real_b["vocals"][::-1, :])))
        err_i = float(np.max(np.abs(real_a["instrumental"] - real_b["instrumental"][::-1, :])))
        self.assertLessEqual(err_v, 1e-4)
        self.assertLessEqual(err_i, 1e-4)

    def test_04_metric_math_parity(self) -> None:
        from validation import side_sdr as exp10_side_sdr

        rng = np.random.default_rng(789)
        sr = SAMPLE_RATE

        # Global cSDR: exact 20 dB and scale-sensitivity (2x target => 0 dB)
        ref = rng.standard_normal((2, sr * 4)).astype(np.float64)
        noise_10pct = rng.standard_normal((2, sr * 4)).astype(np.float64)
        noise_10pct *= np.sqrt(np.sum(ref**2) / np.sum(noise_10pct**2)) * 0.1
        self.assertAlmostEqual(compute_global_csdr(ref, ref + noise_10pct), 20.0, places=5)
        self.assertAlmostEqual(compute_global_csdr(ref, 2.0 * ref), 0.0, places=5)

        # 1s median SDR: silent segment (< 1e-8) skipped, known [10, 20, 30] dB -> median 20 dB
        seg_targets = []
        seg_ests = []
        # Segment 0: silent (energy < 1e-8) -> should be skipped even with large relative error
        seg_targets.append(np.zeros((2, sr), dtype=np.float64))
        seg_ests.append(np.ones((2, sr), dtype=np.float64) * 0.5)
        for db in (10.0, 20.0, 30.0):
            s = rng.standard_normal((2, sr)).astype(np.float64)
            n = rng.standard_normal((2, sr)).astype(np.float64)
            n *= np.sqrt(np.sum(s**2) / np.sum(n**2)) * (10.0 ** (-db / 20.0))
            seg_targets.append(s)
            seg_ests.append(s + n)
        full_t = np.concatenate(seg_targets, axis=1)
        full_e = np.concatenate(seg_ests, axis=1)
        med_1s, active_cnt = compute_1s_median_sdr(full_t, full_e, sample_rate=sr)
        self.assertEqual(active_cnt, 3)
        self.assertAlmostEqual(med_1s, 20.0, places=5)

        # Side SDR parity with exp10_scratch/validation.py
        mono = np.stack([ref[0], ref[0]], axis=0).astype(np.float32)
        self.assertIsNone(compute_side_sdr_exp21(mono, mono))
        stereo_ref = ref[:, :sr].astype(np.float32)
        stereo_pred = (ref[:, :sr] + noise_10pct[:, :sr]).astype(np.float32)
        self.assertAlmostEqual(
            compute_side_sdr_exp21(stereo_ref, stereo_pred),
            exp10_side_sdr(stereo_ref, stereo_pred),
            places=6,
        )

        # Vocal bleed coefficient (orthogonal inst & vocals)
        v = np.zeros((2, sr), dtype=np.float64)
        i = np.zeros((2, sr), dtype=np.float64)
        t_axis = np.linspace(0, 1, sr, endpoint=False)
        v[0] = np.sin(2 * np.pi * 100 * t_axis)
        i[1] = np.sin(2 * np.pi * 250 * t_axis)
        for alpha in (0.25, -0.15):
            pred_i = (i + alpha * v).astype(np.float32)
            abs_b, signed_b = compute_vocal_bleed_exp21(v.astype(np.float32), i.astype(np.float32), pred_i)
            self.assertAlmostEqual(signed_b, alpha, places=5)
            self.assertAlmostEqual(abs_b, abs(alpha), places=5)

        # End-to-end song metrics + aggregation check
        row = compute_musdb_song_metrics(
            "Test Artist - Song",
            (v + i).astype(np.float32),
            v.astype(np.float32),
            i.astype(np.float32),
            (v - 0.25 * v).astype(np.float32),
            (i + 0.25 * v).astype(np.float32),
            sample_rate=sr,
        )
        self.assertFalse(row["is_train_overlap_artist"])
        self.assertTrue(math.isfinite(row["vocal_sdr_db"]))

    def test_05_strict_musdb_archive_guard_and_47_song_filter(self) -> None:
        # Guard path validation
        for bad in (
            "train/Some Song/vocals.wav",
            "TRAIN/Some Song/vocals.wav",
            "test/../train/Some Song/vocals.wav",
            "README.txt",
            "",
        ):
            with self.assertRaises(MusdbGuardError):
                assert_musdb_test_member(bad)
        self.assertEqual(
            assert_musdb_test_member("test\\Artist - Song\\vocals.wav"),
            "test/Artist - Song/vocals.wav",
        )

        # Artist exclusion logic
        self.assertEqual(normalize_musdb_artist("Hollow Ground - Ill Fate"), "hollowground")
        self.assertTrue(is_musdb_train_overlap_song("Hollow Ground - Ill Fate"))
        self.assertTrue(is_musdb_train_overlap_song("Skelpolu - Resurrection"))
        self.assertTrue(is_musdb_train_overlap_song("The Long Wait - Dark Horses"))
        self.assertFalse(is_musdb_train_overlap_song("AM Contra - Heart Peripheral"))

        # Synthetic zip with both train/ and test/
        tmp_dir = Path(mkdtemp(prefix="exp21_test_zip_"))
        try:
            zip_path = tmp_dir / "mock_musdb.zip"
            rng = np.random.default_rng(11)
            v = (0.1 * rng.standard_normal((2, 4410))).astype(np.float32)
            d = (0.1 * rng.standard_normal((2, 4410))).astype(np.float32)
            b = (0.1 * rng.standard_normal((2, 4410))).astype(np.float32)
            o = (0.1 * rng.standard_normal((2, 4410))).astype(np.float32)
            m = v + d + b + o
            stems_bytes = {
                "mixture.wav": _write_wav_bytes(m),
                "vocals.wav": _write_wav_bytes(v),
                "drums.wav": _write_wav_bytes(d),
                "bass.wav": _write_wav_bytes(b),
                "other.wav": _write_wav_bytes(o),
            }
            with ZipFile(zip_path, "w") as zf:
                for song in ("Hollow Ground - Ill Fate", "Test Artist - Clean Song"):
                    for stem_name, payload in stems_bytes.items():
                        zf.writestr(f"test/{song}/{stem_name}", payload)
                zf.writestr("train/Forbidden Train Song/vocals.wav", stems_bytes["vocals.wav"])

            with StrictMusdbTestArchive(zip_path) as archive:
                songs = archive.list_test_songs()
                self.assertEqual(songs, ["Hollow Ground - Ill Fate", "Test Artist - Clean Song"])
                with self.assertRaises(MusdbGuardError):
                    archive.open("train/Forbidden Train Song/vocals.wav")
                loaded = archive.load_test_song("Test Artist - Clean Song")
                self.assertEqual(set(loaded.keys()), {"mixture", "vocals", "drums", "bass", "other"})
                self.assertEqual(loaded["vocals"].shape, (2, 4410))

            # Aggregation splits into All vs Strict
            dummy_rows = [
                {
                    "song": "Hollow Ground - Ill Fate",
                    "is_train_overlap_artist": True,
                    "vocal_sdr_db": 2.0,
                    "instrumental_sdr_db": 10.0,
                    "vocal_sdr_1s_median_db": 2.0,
                    "instrumental_sdr_1s_median_db": 10.0,
                    "v_side_sdr_db": 1.0,
                    "i_side_sdr_db": 8.0,
                    "abs_vocal_bleed_coeff": 0.2,
                    "signed_vocal_bleed_coeff": 0.2,
                },
                {
                    "song": "Test Artist - Clean Song",
                    "is_train_overlap_artist": False,
                    "vocal_sdr_db": 8.0,
                    "instrumental_sdr_db": 16.0,
                    "vocal_sdr_1s_median_db": 8.0,
                    "instrumental_sdr_1s_median_db": 16.0,
                    "v_side_sdr_db": 4.0,
                    "i_side_sdr_db": 12.0,
                    "abs_vocal_bleed_coeff": 0.1,
                    "signed_vocal_bleed_coeff": 0.1,
                },
            ]
            agg = aggregate_musdb_rows(dummy_rows)
            self.assertEqual(agg["all"]["n_songs"], 2)
            self.assertEqual(agg["strict_no_train_artists"]["n_songs"], 1)
            self.assertAlmostEqual(agg["strict_no_train_artists"]["median"]["vocal_sdr_db"], 8.0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # Verify real D:\musdb18hq.zip test/ listing (50 total, 47 strict) without reading train/
        real_zip = Path(r"D:\musdb18hq.zip")
        if real_zip.is_file():
            with StrictMusdbTestArchive(real_zip) as archive:
                songs = archive.list_test_songs()
                self.assertEqual(len(songs), 50)
                strict = [s for s in songs if not is_musdb_train_overlap_song(s)]
                self.assertEqual(len(strict), 47)

    def test_06_file_separation_cli_roundtrip(self) -> None:
        tmp_dir = Path(mkdtemp(prefix="exp21_cli_roundtrip_"))
        try:
            rng = np.random.default_rng(99)
            # 6a: 44.1 kHz stereo WAV via CLI main()
            in_stereo = tmp_dir / "input_44k_stereo.wav"
            out_stereo = tmp_dir / "out_stereo"
            n_frames = 88_200
            mix_stereo = (0.15 * rng.standard_normal((n_frames, 2))).astype(np.float32)
            sf.write(str(in_stereo), mix_stereo, SAMPLE_RATE, subtype="FLOAT")

            rc = infer_main(
                [
                    "--separate-file",
                    str(in_stereo),
                    "--out-dir",
                    str(out_stereo),
                    "--mode",
                    "dense_lr_tta",
                    "--batch-size",
                    "4",
                    "--precision",
                    "fp32",
                    "--device",
                    self.device.type,
                ]
            )
            self.assertEqual(rc, 0)
            v_wav, v_sr = sf.read(str(out_stereo / "vocals.wav"), dtype="float32", always_2d=True)
            i_wav, i_sr = sf.read(str(out_stereo / "instrumental.wav"), dtype="float32", always_2d=True)
            self.assertEqual(v_sr, SAMPLE_RATE)
            self.assertEqual(i_sr, SAMPLE_RATE)
            self.assertEqual(v_wav.shape, (n_frames, 2))
            self.assertEqual(i_wav.shape, (n_frames, 2))
            self.assertTrue(np.isfinite(v_wav).all() and np.isfinite(i_wav).all())

            # 6b: Mono 48 kHz WAV auto-conversion + resampling
            in_mono_48k = tmp_dir / "input_48k_mono.wav"
            out_mono_48k = tmp_dir / "out_mono_48k"
            mix_48k = (0.15 * rng.standard_normal((96_000, 1))).astype(np.float32)
            sf.write(str(in_mono_48k), mix_48k, 48_000, subtype="FLOAT")

            rc2 = infer_main(
                [
                    "--separate-file",
                    str(in_mono_48k),
                    "--out-dir",
                    str(out_mono_48k),
                    "--mode",
                    "baseline",
                    "--batch-size",
                    "4",
                    "--device",
                    self.device.type,
                ]
            )
            self.assertEqual(rc2, 0)
            v2, v2_sr = sf.read(str(out_mono_48k / "vocals.wav"), dtype="float32", always_2d=True)
            i2, i2_sr = sf.read(str(out_mono_48k / "instrumental.wav"), dtype="float32", always_2d=True)
            self.assertEqual(v2_sr, SAMPLE_RATE)
            self.assertEqual(i2_sr, SAMPLE_RATE)
            self.assertEqual(v2.shape, (88_200, 2))
            self.assertEqual(i2.shape, (88_200, 2))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        self.assertFalse(tmp_dir.exists())


if __name__ == "__main__":
    unittest.main()
