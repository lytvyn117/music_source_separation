"""Unit tests for exp22_capacity_bleed_fix/eval_musdb_exp22.py."""
import sys

sys.dont_write_bytecode = True

import io
import json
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
EXP22_DIR = TESTS_DIR.parent
REPO_ROOT = EXP22_DIR.parent
EXP21_DIR = REPO_ROOT / "exp21_expanded_data"
EXP20_DIR = REPO_ROOT / "exp20_rms_cap4_silence"
EXP10_DIR = REPO_ROOT / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP22_DIR), str(EXP21_DIR), str(EXP20_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_musdb_exp22 import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_MODES,
    EXPECTED_MODEL_PARAMETERS,
    MUSDB_METRIC_KEYS,
    MusdbGuardError,
    SAMPLE_RATE,
    StrictMusdbTestArchive,
    aggregate_musdb_rows,
    assert_musdb_test_member,
    build_arg_parser,
    compute_1s_median_sdr,
    compute_global_csdr,
    compute_inst_to_vocal_bleed_exp22,
    compute_musdb_song_metrics,
    compute_side_sdr_exp22,
    compute_vocal_bleed_exp22,
    extract_state_dict,
    is_musdb_train_overlap_song,
    load_exp21_musdb_reference,
    load_separator_exp22,
    normalize_musdb_artist,
    run_eval_musdb,
    separate_waveform,
)
from model_exp22 import SeparatorExp22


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


class TestExp22EvalToolkit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.model, cls.meta = load_separator_exp22(
            DEFAULT_CHECKPOINT_PATH,
            arm="ema",
            device=cls.device,
        )

    def test_01_checkpoint_loader_best_ema_and_arm_validation(self) -> None:
        self.assertIsInstance(self.model, SeparatorExp22)
        self.assertEqual(self.meta["n_parameters"], EXPECTED_MODEL_PARAMETERS)
        self.assertEqual(self.meta["n_parameters"], 31_716_740)
        self.assertEqual(self.meta["step"], 36000)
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

    def test_02_cli_defaults_modes_and_batch_size(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--eval-musdb"])
        self.assertEqual(args.modes, list(DEFAULT_MODES))
        self.assertEqual(args.modes, ["baseline", "dense"])
        self.assertNotIn("dense_lr_tta", args.modes)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.precision, "fp32")
        self.assertEqual(args.checkpoint, DEFAULT_CHECKPOINT_PATH)

        args_custom = parser.parse_args(
            ["--eval-musdb", "--batch-size", "4", "--modes", "baseline", "dense", "dense_lr_tta"]
        )
        self.assertEqual(args_custom.batch_size, 4)
        self.assertEqual(args_custom.modes, ["baseline", "dense", "dense_lr_tta"])

    def test_03_overlap_add_identity_and_lr_tta_equivariance(self) -> None:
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

        rng_tta = np.random.default_rng(456)
        mix_tta = (0.15 * rng_tta.standard_normal((2, 200_000))).astype(np.float32)
        mix_tta[0] *= 1.4
        mix_swapped = np.ascontiguousarray(mix_tta[::-1, :])

        asym = _LRAsymmetricSeparator().eval()
        dense_a = separate_waveform(asym, mix_tta, mode="dense", device="cpu", chunk_samples=176_400)
        dense_b = separate_waveform(asym, mix_swapped, mode="dense", device="cpu", chunk_samples=176_400)
        self.assertGreater(float(np.max(np.abs(dense_a["vocals"] - dense_b["vocals"][::-1, :]))), 1e-2)

        tta_a = separate_waveform(asym, mix_tta, mode="dense_lr_tta", device="cpu", chunk_samples=176_400)
        tta_b = separate_waveform(asym, mix_swapped, mode="dense_lr_tta", device="cpu", chunk_samples=176_400)
        self.assertLessEqual(float(np.max(np.abs(tta_a["vocals"] - tta_b["vocals"][::-1, :]))), 1e-6)

        real_a = separate_waveform(
            self.model, mix_tta, mode="dense_lr_tta", device=self.device, batch_size=4, precision="fp32"
        )
        real_b = separate_waveform(
            self.model, mix_swapped, mode="dense_lr_tta", device=self.device, batch_size=4, precision="fp32"
        )
        self.assertLessEqual(float(np.max(np.abs(real_a["vocals"] - real_b["vocals"][::-1, :]))), 1e-4)
        self.assertLessEqual(
            float(np.max(np.abs(real_a["instrumental"] - real_b["instrumental"][::-1, :]))), 1e-4
        )

    def test_04_metric_math_parity_and_inst_to_vocal_bleed(self) -> None:
        from train_exp22 import song_metrics_exp22
        from validation import side_sdr as exp10_side_sdr

        rng = np.random.default_rng(789)
        sr = SAMPLE_RATE

        ref = rng.standard_normal((2, sr * 4)).astype(np.float64)
        noise_10pct = rng.standard_normal((2, sr * 4)).astype(np.float64)
        noise_10pct *= np.sqrt(np.sum(ref**2) / np.sum(noise_10pct**2)) * 0.1
        self.assertAlmostEqual(compute_global_csdr(ref, ref + noise_10pct), 20.0, places=5)
        self.assertAlmostEqual(compute_global_csdr(ref, 2.0 * ref), 0.0, places=5)

        seg_targets = [np.zeros((2, sr), dtype=np.float64)]
        seg_ests = [np.ones((2, sr), dtype=np.float64) * 0.5]
        for db in (10.0, 20.0, 30.0):
            s = rng.standard_normal((2, sr)).astype(np.float64)
            n = rng.standard_normal((2, sr)).astype(np.float64)
            n *= np.sqrt(np.sum(s**2) / np.sum(n**2)) * (10.0 ** (-db / 20.0))
            seg_targets.append(s)
            seg_ests.append(s + n)
        med_1s, active_cnt = compute_1s_median_sdr(
            np.concatenate(seg_targets, axis=1),
            np.concatenate(seg_ests, axis=1),
            sample_rate=sr,
        )
        self.assertEqual(active_cnt, 3)
        self.assertAlmostEqual(med_1s, 20.0, places=5)

        mono = np.stack([ref[0], ref[0]], axis=0).astype(np.float32)
        self.assertIsNone(compute_side_sdr_exp22(mono, mono))
        stereo_ref = ref[:, :sr].astype(np.float32)
        stereo_pred = (ref[:, :sr] + noise_10pct[:, :sr]).astype(np.float32)
        self.assertAlmostEqual(
            compute_side_sdr_exp22(stereo_ref, stereo_pred),
            exp10_side_sdr(stereo_ref, stereo_pred),
            places=6,
        )

        # Orthogonal vocals (ch0) and inst (ch1)
        v = np.zeros((2, sr), dtype=np.float64)
        i = np.zeros((2, sr), dtype=np.float64)
        t_axis = np.linspace(0, 1, sr, endpoint=False)
        v[0] = np.sin(2 * np.pi * 100 * t_axis)
        i[1] = np.sin(2 * np.pi * 250 * t_axis)
        v_f32 = v.astype(np.float32)
        i_f32 = i.astype(np.float32)
        mix_f32 = (v + i).astype(np.float32)

        for alpha in (0.25, -0.15):
            pred_i = (i + alpha * v).astype(np.float32)
            abs_b, signed_b = compute_vocal_bleed_exp22(v_f32, i_f32, pred_i)
            self.assertAlmostEqual(signed_b, alpha, places=5)
            self.assertAlmostEqual(abs_b, abs(alpha), places=5)

        for beta in (0.20, -0.12):
            pred_v = (v + beta * i).astype(np.float32)
            pred_i = (mix_f32 - pred_v).astype(np.float32)
            i2v = compute_inst_to_vocal_bleed_exp22(v_f32, i_f32, pred_v)
            self.assertAlmostEqual(i2v, beta, places=5)
            train_metrics = song_metrics_exp22(mix_f32, v_f32, i_f32, pred_v, pred_i)
            self.assertAlmostEqual(i2v, train_metrics["inst_to_vocal_bleed_coeff"], places=6)

        row = compute_musdb_song_metrics(
            "Test Artist - Song",
            mix_f32,
            v_f32,
            i_f32,
            (v - 0.25 * v + 0.1 * i).astype(np.float32),
            (i + 0.25 * v - 0.1 * i).astype(np.float32),
            sample_rate=sr,
        )
        self.assertFalse(row["is_train_overlap_artist"])
        for key in MUSDB_METRIC_KEYS:
            if key != "v_side_sdr_db" and key != "i_side_sdr_db":
                self.assertTrue(math.isfinite(row[key]), f"Non-finite {key}: {row[key]}")

    def test_05_strict_musdb_archive_guard_and_47_song_filter(self) -> None:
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

        self.assertEqual(normalize_musdb_artist("Hollow Ground - Ill Fate"), "hollowground")
        self.assertTrue(is_musdb_train_overlap_song("Hollow Ground - Ill Fate"))
        self.assertTrue(is_musdb_train_overlap_song("Skelpolu - Resurrection"))
        self.assertTrue(is_musdb_train_overlap_song("The Long Wait - Dark Horses"))
        self.assertFalse(is_musdb_train_overlap_song("AM Contra - Heart Peripheral"))

        tmp_dir = Path(mkdtemp(prefix="exp22_test_zip_"))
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
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        real_zip = Path(r"D:\musdb18hq.zip")
        if real_zip.is_file():
            with StrictMusdbTestArchive(real_zip) as archive:
                songs = archive.list_test_songs()
                self.assertEqual(len(songs), 50)
                strict = [s for s in songs if not is_musdb_train_overlap_song(s)]
                self.assertEqual(len(strict), 47)

    def test_06_exp21_delta_reference_and_mock_report_pipeline(self) -> None:
        exp21 = load_exp21_musdb_reference()
        self.assertIsNotNone(exp21)
        dense_summary = exp21["modes"]["dense"]["summary"]
        self.assertAlmostEqual(dense_summary["all"]["median"]["vocal_sdr_db"], 6.9998, places=4)
        self.assertAlmostEqual(
            dense_summary["strict_no_train_artists"]["median"]["vocal_sdr_db"], 7.0839, places=4
        )

        tmp_dir = Path(mkdtemp(prefix="exp22_mock_eval_"))
        try:
            zip_path = tmp_dir / "mock_musdb.zip"
            results_dir = tmp_dir / "results"
            rng = np.random.default_rng(33)
            sr = SAMPLE_RATE
            v = (0.15 * rng.standard_normal((2, sr * 2))).astype(np.float32)
            d = (0.1 * rng.standard_normal((2, sr * 2))).astype(np.float32)
            b = (0.1 * rng.standard_normal((2, sr * 2))).astype(np.float32)
            o = (0.1 * rng.standard_normal((2, sr * 2))).astype(np.float32)
            m = v + d + b + o
            stems_bytes = {
                "mixture.wav": _write_wav_bytes(m),
                "vocals.wav": _write_wav_bytes(v),
                "drums.wav": _write_wav_bytes(d),
                "bass.wav": _write_wav_bytes(b),
                "other.wav": _write_wav_bytes(o),
            }
            with ZipFile(zip_path, "w") as zf:
                for song in ("Hollow Ground - Ill Fate", "AM Contra - Heart Peripheral"):
                    for stem_name, payload in stems_bytes.items():
                        zf.writestr(f"test/{song}/{stem_name}", payload)

            def _mock_loader(**kwargs):
                return _IdentitySeparator().eval(), {
                    "checkpoint_path": "mock.pt",
                    "step": 36000,
                    "arm": "ema",
                    "n_parameters": EXPECTED_MODEL_PARAMETERS,
                }

            report = run_eval_musdb(
                modes=("baseline", "dense"),
                batch_size=4,
                precision="fp32",
                musdb_zip=zip_path,
                results_dir=results_dir,
                device="cpu",
                model_loader=_mock_loader,
            )
            self.assertEqual(report["n_songs"], 2)
            self.assertEqual(report["strict_n_songs"], 1)
            self.assertEqual(list(report["modes"].keys()), ["baseline", "dense"])
            self.assertIsNotNone(report["comparison_vs_exp21"])
            self.assertAlmostEqual(
                report["comparison_vs_exp21"]["reference_dense_anchors"]["all_median_vocal_sdr_db"],
                6.9998,
                places=4,
            )
            self.assertAlmostEqual(
                report["comparison_vs_exp21"]["reference_dense_anchors"]["strict_median_vocal_sdr_db"],
                7.0839,
                places=4,
            )

            json_file = results_dir / "musdb18hq_test_report.json"
            md_file = results_dir / "MUSDB18HQ_TEST_REPORT.md"
            self.assertTrue(json_file.is_file())
            self.assertTrue(md_file.is_file())
            loaded_json = json.loads(json_file.read_text(encoding="utf-8"))
            for key in MUSDB_METRIC_KEYS:
                self.assertIn(key, loaded_json["modes"]["dense"]["summary"]["all"]["median"])
            md_text = md_file.read_text(encoding="utf-8")
            self.assertIn("Inst-to-Voc Bleed", md_text)
            self.assertIn("6.9998", md_text)
            self.assertIn("7.0839", md_text)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        self.assertFalse(tmp_dir.exists())


if __name__ == "__main__":
    unittest.main()
