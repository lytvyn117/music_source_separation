"""Unit tests for Exp15 forensic metrics, loss probes, permutation tests, seal guards, and TTA consistency."""
import sys

sys.dont_write_bytecode = True

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
EXP15_DIR = TESTS_DIR.parent
EXP10_DIR = EXP15_DIR.parent / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"
for _p in (str(EXP15_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import loss_probes
import metrics_ext
import run_exp15
from scratch_model import RATE, SEGMENT, Separator
import seal
from validation import METRICS, artist_macro


class TestActiveInactiveSideMetrics(unittest.TestCase):
    def test_exact_partition_and_thresholds(self):
        rng = np.random.default_rng(123)
        # 4 full 1-second frames + 1234 trailing partial samples:
        # frame 0: active (-20 dBFS stereo vocal, non-zero side)
        # frame 1: quiet bleed (-50 dBFS -> inactive at -45, active at -55 and -80)
        # frame 2: ultra-quiet bleed (-65 dBFS -> inactive at -45 and -55, active at -80)
        # frame 3: silent (0.0 -> inactive at -45, -55, and -80)
        n = 4 * RATE + 1234
        ref = np.zeros((2, n), dtype=np.float64)
        pred = np.zeros((2, n), dtype=np.float64)

        def make_stereo_at_dbfs(dbfs: float, length: int) -> np.ndarray:
            raw = rng.standard_normal((2, length))
            cur_rms = np.sqrt(np.mean(raw ** 2))
            target_rms = 10.0 ** (dbfs / 20.0)
            return raw * (target_rms / cur_rms)

        ref[:, 0:RATE] = make_stereo_at_dbfs(-20.0, RATE)
        ref[:, RATE:2 * RATE] = make_stereo_at_dbfs(-50.0, RATE)
        ref[:, 2 * RATE:3 * RATE] = make_stereo_at_dbfs(-65.0, RATE)
        ref[:, 3 * RATE:4 * RATE] = 0.0
        ref[:, 4 * RATE:] = make_stereo_at_dbfs(-20.0, 1234)

        pred = ref + make_stereo_at_dbfs(-35.0, n)
        res = metrics_ext.active_inactive_side_metrics(ref, pred, sample_rate=RATE)

        self.assertEqual(res["total_1s_frames"], 4)
        self.assertEqual(res["active_1s_frames"], 1)
        self.assertEqual(res["inactive_1s_frames"], 3)
        self.assertAlmostEqual(res["active_sample_fraction"], 0.25, places=12)
        self.assertAlmostEqual(
            res["active_side_error_energy"] + res["inactive_side_error_energy"],
            res["framed_side_error_energy"],
            places=10,
        )
        self.assertAlmostEqual(
            res["active_side_error_fraction"] + res["inactive_side_error_fraction"],
            1.0,
            places=12,
        )
        self.assertAlmostEqual(res["inactive_frame_fractions"]["-45.0"], 0.75, places=12)
        self.assertAlmostEqual(res["inactive_frame_fractions"]["-55.0"], 0.50, places=12)
        self.assertAlmostEqual(res["inactive_frame_fractions"]["-80.0"], 0.25, places=12)
        self.assertAlmostEqual(sum(res["dbfs_shell_fractions"].values()), 1.0, places=12)
        self.assertTrue(math.isfinite(res["full_v_side_sdr_db"]))
        self.assertTrue(math.isfinite(res["active_only_v_side_sdr_db"]))

    def test_edge_cases_all_zero_mono_and_short(self):
        # All-zero references
        z = np.zeros((2, 2 * RATE), dtype=np.float64)
        pred = np.full((2, 2 * RATE), 0.01, dtype=np.float64)
        pred[1] = -0.01
        res_zero = metrics_ext.active_inactive_side_metrics(z, pred)
        self.assertTrue(math.isnan(res_zero["full_v_side_sdr_db"]))
        self.assertTrue(math.isnan(res_zero["active_only_v_side_sdr_db"]))
        self.assertAlmostEqual(res_zero["inactive_side_error_fraction"], 1.0, places=12)
        self.assertAlmostEqual(res_zero["inactive_pred_side_rms"], 0.01, places=12)

        # Pure mono (L == R)
        mono = np.ones((2, 2 * RATE), dtype=np.float64) * 0.1
        res_mono = metrics_ext.active_inactive_side_metrics(mono, mono)
        self.assertTrue(math.isnan(res_mono["full_v_side_sdr_db"]))
        self.assertTrue(math.isnan(res_mono["active_only_v_side_sdr_db"]))
        self.assertEqual(res_mono["inactive_side_error_fraction"], 0.0)

        # Shorter than 1 second
        short = np.zeros((2, 1000), dtype=np.float64)
        res_short = metrics_ext.active_inactive_side_metrics(short, short)
        self.assertEqual(res_short["total_1s_frames"], 0)
        self.assertEqual(res_short["active_sample_fraction"], 0.0)


class TestLossProbes(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(909)
        self.model = Separator(checkpoint_blocks=False).eval()

    def test_zero_loss_and_zero_grad_at_exact_target(self):
        # Include active frame (0) + quiet -60 dBFS frame (1) + quiet -90 dBFS frame (2) + zero frame (3)
        t = torch.zeros((2, 2, 4 * RATE), dtype=torch.float32)
        t[:, :, :RATE] = 0.2 * torch.randn(2, 2, RATE)
        t[:, :, RATE:2 * RATE] = 1e-3 * torch.randn(2, 2, RATE)
        t[:, :, 2 * RATE:3 * RATE] = 3e-5 * torch.randn(2, 2, RATE)
        mix = t + 0.2 * torch.randn_like(t)
        est = t.clone().detach().requires_grad_(True)

        terms = loss_probes.compute_all_loss_terms(self.model, mix, est, t)
        for name, val in terms.items():
            self.assertEqual(float(val.item()), 0.0, msg=f"{name} non-zero when estimate == target")
            grad = torch.autograd.grad(val, est, retain_graph=True)[0]
            self.assertEqual(float(grad.abs().max().item()), 0.0, msg=f"{name} non-zero grad when estimate == target")

    def test_asym_leak_dead_zone_asymmetry(self):
        v = 0.2 * torch.randn(1, 2, RATE)
        mix = v + 0.1 * torch.randn_like(v)
        # Under-extraction P = +0.02 (inside old (0, 0.05] dead zone): est = 0.98 * v
        est_under = (0.98 * v).detach().requires_grad_(True)
        loss_under = loss_probes.asym_leak_loss(mix, est_under, v)
        grad_under = torch.autograd.grad(loss_under, est_under)[0]
        self.assertGreater(float(loss_under.item()), 0.0)
        self.assertGreater(float(grad_under.abs().max().item()), 0.0)

        # Mild over-extraction P = -0.02: est = 1.02 * v -> exact 0
        est_over_mild = (1.02 * v).detach().requires_grad_(True)
        loss_over_mild = loss_probes.asym_leak_loss(mix, est_over_mild, v)
        grad_over_mild = torch.autograd.grad(loss_over_mild, est_over_mild)[0]
        self.assertEqual(float(loss_over_mild.item()), 0.0)
        self.assertEqual(float(grad_over_mild.abs().max().item()), 0.0)

        # Strong over-extraction P = -0.10: est = 1.10 * v -> 0.15 * 0.05^2
        est_over_strong = (1.10 * v).detach().requires_grad_(True)
        loss_over_strong = loss_probes.asym_leak_loss(mix, est_over_strong, v)
        self.assertAlmostEqual(float(loss_over_strong.item()), 0.15 * (0.05 ** 2), places=6)

    def test_finite_on_zero_mono_and_antiphase(self):
        base = torch.randn(2, 1, 2 * RATE)
        inputs = {
            "all_zero": (torch.zeros(2, 2, 2 * RATE), torch.zeros(2, 2, 2 * RATE), torch.zeros(2, 2, 2 * RATE)),
            "pure_mono": (base.repeat(1, 2, 1), 0.5 * base.repeat(1, 2, 1), 0.3 * base.repeat(1, 2, 1)),
            "anti_phase": (
                torch.cat([base, -base], dim=1),
                0.5 * torch.cat([base, -base], dim=1),
                0.3 * torch.cat([base, -base], dim=1),
            ),
        }
        for label, (mix, est0, tgt) in inputs.items():
            est = est0.clone().detach().requires_grad_(True)
            terms = loss_probes.compute_all_loss_terms(self.model, mix, est, tgt)
            for k, v in terms.items():
                self.assertTrue(bool(torch.isfinite(v)), msg=f"{label}/{k} loss not finite")
                g = torch.autograd.grad(v, est, retain_graph=True)[0]
                self.assertTrue(bool(torch.isfinite(g).all()), msg=f"{label}/{k} grad not finite")

    def test_measure_batch_gradients_leaves_no_grads(self):
        # Short >1024-sample stereo batch (2s = 88200 samples)
        x = torch.randn(1, 2, 2 * RATE)
        v = 0.5 * x
        probe = loss_probes.measure_batch_gradients(self.model, x, v, resolutions=(512, 1024, 2048, 4096))
        self.assertEqual(probe["n_bands"], 62)
        self.assertEqual(probe["n_blocks"], 12)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        for k in loss_probes.ALL_PROBE_TERM_NAMES:
            self.assertEqual(len(probe["readout_band_grad_l2"][k]), 62)
            self.assertEqual(len(probe["project_band_grad_l2"][k]), 62)
            self.assertEqual(len(probe["block_grad_l2"][k]), 12)
            self.assertTrue(math.isfinite(probe["param_grad_l2"][k]))

    def test_reflect_pad_equivalence_and_cuda_deterministic_probe(self):
        torch.manual_seed(909)
        mix = torch.randn(2, 2, 2 * RATE, dtype=torch.float32)
        tgt = 0.4 * torch.randn(2, 2, 2 * RATE, dtype=torch.float32)
        est = (0.3 * torch.randn(2, 2, 2 * RATE, dtype=torch.float32)).requires_grad_(True)
        val_det = loss_probes.reflect_mr_ms_logmag_loss(mix, est, tgt, resolutions=(512, 1024, 2048, 4096))
        grad_det = torch.autograd.grad(val_det, est)[0]

        est_ref = est.detach().clone().requires_grad_(True)
        per_res = []
        for n_fft in (512, 1024, 2048, 4096):
            win = torch.hann_window(n_fft, dtype=torch.float32)
            hop = n_fft // 4
            def stft_ms_ref(w):
                z = torch.stft(w.flatten(0, 1), n_fft, hop, window=win, center=True, pad_mode="reflect", return_complex=True).unflatten(0, (w.size(0), 2))
                return 0.5 * (z[:, 0] + z[:, 1]), 0.5 * (z[:, 0] - z[:, 1])
            xm, xs = stft_ms_ref(mix)
            vm, vs = stft_ms_ref(tgt)
            em, es = stft_ms_ref(est_ref)
            sm_sq = xm.abs().square().mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)
            sm = sm_sq.sqrt()
            ss = (0.25 * sm_sq + 0.75 * xs.abs().square().mean(dim=(1, 2), keepdim=True)).clamp_min(1e-8).sqrt()
            l_vm = (torch.log1p(em.abs() / sm) - torch.log1p(vm.abs() / sm)).abs().mean()
            l_im = (torch.log1p((xm - em).abs() / sm) - torch.log1p((xm - vm).abs() / sm)).abs().mean()
            l_vs = (torch.log1p(es.abs() / ss) - torch.log1p(vs.abs() / ss)).abs().mean()
            l_is = (torch.log1p((xs - es).abs() / ss) - torch.log1p((xs - vs).abs() / ss)).abs().mean()
            per_res.append(0.25 * (l_vm + l_im + l_vs + l_is))
        val_ref = torch.stack(per_res).mean()
        grad_ref = torch.autograd.grad(val_ref, est_ref)[0]

        self.assertAlmostEqual(float(val_det.item()), float(val_ref.item()), places=7)
        self.assertLessEqual(float((grad_det - grad_ref).abs().max().item()), 1e-7)

        if torch.cuda.is_available():
            import os
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            prev_det = torch.are_deterministic_algorithms_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                dev = torch.device("cuda")
                m_cu = Separator(checkpoint_blocks=False).to(dev).eval()
                x_cu = mix.to(dev)
                v_cu = tgt.to(dev)
                probe_cu = loss_probes.measure_batch_gradients(m_cu, x_cu, v_cu, resolutions=(512, 1024, 2048, 4096))
                self.assertTrue(all(p.grad is None for p in m_cu.parameters()))
                for k in loss_probes.ALL_PROBE_TERM_NAMES:
                    self.assertTrue(math.isfinite(probe_cu["param_grad_l2"][k]))
                    self.assertTrue(math.isfinite(probe_cu["output_grad_l2"][k]))
            finally:
                torch.use_deterministic_algorithms(prev_det)


class TestPermutationAndSeal(unittest.TestCase):
    def test_exact_7_artist_permutation_pvalue(self):
        deltas = {f"a{i}": 0.1 * (i + 1) for i in range(7)}
        res = metrics_ext.exact_artist_permutation_test(deltas, higher_is_better=True)
        self.assertEqual(res["n_artists"], 7)
        self.assertEqual(res["n_sign_assignments"], 128)
        self.assertAlmostEqual(res["exact_p_two_sided"], 2.0 / 128.0, places=12)
        self.assertEqual(res["artists_improved"], 7)
        self.assertAlmostEqual(res["worst_artist_delta"], 0.1, places=12)
        # Removing 0.7 -> mean(0.1..0.6)=0.35; removing 0.1 -> mean(0.2..0.7)=0.45
        self.assertAlmostEqual(res["loao_min"], 0.35, places=12)
        self.assertAlmostEqual(res["loao_max"], 0.45, places=12)
        self.assertAlmostEqual(res["hodges_lehmann_delta"], 0.4, places=12)

    def test_seal_rejects_unallowlisted_and_holdout(self):
        roster = seal.load_exp10_roster()
        train_uuid = next(iter(roster["train"]))
        dev_uuid = next(iter(roster["development"]))
        self.assertEqual(seal.assert_allowed_uuid(train_uuid, roster, role="train"), train_uuid)
        self.assertEqual(seal.assert_allowed_uuid(dev_uuid, roster, role="development"), dev_uuid)

        with self.assertRaises(ValueError):
            seal.assert_allowed_uuid("00000000-0000-0000-0000-000000000000", roster)
        with self.assertRaises(ValueError):
            seal.assert_allowed_uuid(train_uuid, roster, role="development")
        with self.assertRaises(ValueError):
            seal.assert_allowed_uuid(dev_uuid, roster, role="train")

        forbidden_paths = [
            "exp10_scratch/preserved_exp09/split_external_final.json",
            "data/raw/test/some_song.wav",
            "data/MUSDB18/test/foo.stem.mp4",
            "exp10_scratch/runs/exp10_seed909/checkpoints/step_006000/state.pt",
            "moisesdb/moisesdb_v0.1/ffffffff-ffff-ffff-ffff-ffffffffffff/vocals/track.wav",
        ]
        for bad in forbidden_paths:
            with self.assertRaises(ValueError, msg=f"Expected rejection for {bad}"):
                seal.assert_safe_path(bad, roster=roster)


class TestMaskAndTTAConsistency(unittest.TestCase):
    def test_mask_extraction_and_tta_mixture_consistency(self):
        torch.manual_seed(909)
        device = torch.device("cpu")
        model_a = Separator(checkpoint_blocks=False).to(device).eval().requires_grad_(False)
        model_b = Separator(checkpoint_blocks=False).to(device).eval().requires_grad_(False)

        # Synthetic stereo mixture slightly longer than 1 segment (5 seconds)
        rng = np.random.default_rng(77)
        mix = rng.uniform(-0.8, 0.8, size=(2, SEGMENT + RATE)).astype(np.float32)

        x_tensor = torch.from_numpy(mix[:, :SEGMENT][None]).to(device)
        with torch.no_grad():
            mask_out = metrics_ext.extract_prediction_and_mask(model_a, x_tensor)
        self.assertLessEqual(mask_out["reconstruction_max_abs_error"], 1e-6)
        self.assertEqual(sum(len(h._forward_hooks) for h in model_a.readout), 0)

        pv_raw, pi_raw, _ = run_exp15.predict_song_2s(model_a, mix, device, hop_seconds=2)
        pv_ema, pi_ema, _ = run_exp15.predict_song_2s(model_b, mix, device, hop_seconds=2)
        pv_blend, pi_blend = run_exp15.blend_predictions(mix, pv_raw, pv_ema, alpha=0.5)
        pv_swap, pi_swap, _ = run_exp15.predict_channel_swap_tta(model_a, mix, device, pred_v_base=pv_raw, hop_seconds=2)
        pv_pol, pi_pol, _ = run_exp15.predict_polarity_flip_tta(model_a, mix, device, pred_v_base=pv_raw, hop_seconds=2)

        tol = 2e-5 * max(1.0, float(np.abs(mix).max()))
        for name, (pv, pi) in (
            ("raw", (pv_raw, pi_raw)),
            ("ema", (pv_ema, pi_ema)),
            ("blend", (pv_blend, pi_blend)),
            ("swap_tta", (pv_swap, pi_swap)),
            ("pol_tta", (pv_pol, pi_pol)),
        ):
            err = float(np.abs(pv + pi - mix).max())
            self.assertLessEqual(err, tol, msg=f"{name} mixture consistency error {err} > {tol}")


class TestSafeArtistMacroAndStageCache(unittest.TestCase):
    def test_safe_artist_macro_parity_when_complete(self):
        rows = [
            {
                "artist_key": "alpha",
                "vocal_sdr_db": 8.0,
                "instrumental_sdr_db": 12.0,
                "v_side_sdr_db": 5.5,
                "i_side_sdr_db": 9.5,
                "abs_vocal_bleed_coeff": 0.02,
            },
            {
                "artist_key": "alpha",
                "vocal_sdr_db": 10.0,
                "instrumental_sdr_db": 14.0,
                "v_side_sdr_db": 7.5,
                "i_side_sdr_db": 11.5,
                "abs_vocal_bleed_coeff": 0.04,
            },
            {
                "artist_key": "beta",
                "vocal_sdr_db": 6.0,
                "instrumental_sdr_db": 10.0,
                "v_side_sdr_db": 4.0,
                "i_side_sdr_db": 8.0,
                "abs_vocal_bleed_coeff": 0.01,
            },
        ]
        expected = artist_macro(rows)
        actual = metrics_ext.safe_artist_macro(rows)
        self.assertEqual(actual["artist_macro"], expected)
        for key in METRICS:
            self.assertEqual(actual["valid_artist_counts"][key], 2)
            self.assertEqual(actual["missing_metric_artists"][key], [])

    def test_safe_artist_macro_handles_none_v_side_sdr_db(self):
        rows = [
            {
                "artist_key": "alpha",
                "vocal_sdr_db": 8.0,
                "instrumental_sdr_db": 12.0,
                "v_side_sdr_db": 5.0,
                "i_side_sdr_db": 9.0,
                "abs_vocal_bleed_coeff": 0.02,
            },
            {
                "artist_key": "beta",
                "vocal_sdr_db": 10.0,
                "instrumental_sdr_db": 14.0,
                "v_side_sdr_db": 7.0,
                "i_side_sdr_db": 11.0,
                "abs_vocal_bleed_coeff": 0.04,
            },
            {
                "artist_key": "centenary",
                "vocal_sdr_db": 9.0,
                "instrumental_sdr_db": 13.0,
                "v_side_sdr_db": None,
                "i_side_sdr_db": 10.0,
                "abs_vocal_bleed_coeff": 0.03,
            },
        ]
        with self.assertRaises(ValueError):
            artist_macro(rows)

        res = metrics_ext.safe_artist_macro(rows)
        self.assertAlmostEqual(res["artist_macro"]["v_side_sdr_db"], 6.0, places=12)
        self.assertAlmostEqual(res["artist_macro"]["vocal_sdr_db"], 9.0, places=12)
        self.assertEqual(res["valid_artist_counts"]["v_side_sdr_db"], 2)
        self.assertEqual(res["missing_metric_artists"]["v_side_sdr_db"], ["centenary"])
        for key in ("vocal_sdr_db", "instrumental_sdr_db", "i_side_sdr_db", "abs_vocal_bleed_coeff"):
            self.assertEqual(res["valid_artist_counts"][key], 3)
            self.assertEqual(res["missing_metric_artists"][key], [])

        # Verify markdown report renders cleanly with missing_metric_artists & valid_artist_counts
        dummy_arm = {
            "artist_macro": {
                "vocal_sdr_db": 9.0,
                "vocal_si_sdr_db": 8.5,
                "instrumental_sdr_db": 13.0,
                "v_side_sdr_db": 6.0,
                "active_only_v_side_sdr_db": 6.1,
                "i_side_sdr_db": 10.0,
                "abs_vocal_bleed_coeff": 0.03,
                "inactive_side_error_fraction": 0.1,
            }
        }
        dummy_perm = {
            "mean_delta": 0.1,
            "exact_p_two_sided": 0.5,
            "artists_improved": 4,
        }
        dummy_probe = {
            "median_param_grad_l2": {k: 1.0 for k in loss_probes.ALL_PROBE_TERM_NAMES},
            "median_output_grad_l2": {k: 0.5 for k in loss_probes.ALL_PROBE_TERM_NAMES},
        }
        dummy_results = {
            "timestamp_utc": "2026-11-28T00:00:00+00:00",
            "seal": {"checkpoint_sha256": "abc"},
            "config": {"checkpoint_step": 24000},
            "stage1_development": {
                "arms": {"raw": dummy_arm},
                "comparisons_vs_raw": {
                    "ema": {
                        k: dummy_perm
                        for k in ("vocal_sdr_db", "v_side_sdr_db", "active_only_v_side_sdr_db", "abs_vocal_bleed_coeff")
                    }
                },
            },
            "stage2_train_and_manifest": {
                "train_panel": {"raw": res, "ema": res},
                "manifest": {"inactive_fractions": {"-45.0": 0.1, "-55.0": 0.05, "-80.0": 0.01}},
                "cirm_audit": {"median_ideal_p95": 1.5, "median_ideal_p99": 2.5, "mean_oracle_cap2_vs_cap4_sdr_loss_db": -0.2},
                "boundary_and_scale_audit": {"mean_edge_to_interior_rmse_ratio": 1.01},
            },
            "stage3_gradients": {
                "raw_step24000": {"overall": dummy_probe},
                "seed909_step0": {"overall": dummy_probe},
            },
            "exp18_calibration": {
                "generalization_gap_raw_vocal_sdr_db": 0.0,
                "calibrated_candidate_weights": {"asym_leak": {"geometric_mean_weight": 1.0}},
            },
        }
        md = run_exp15._render_markdown_report(dummy_results)
        self.assertIn("centenary", md)
        self.assertIn("valid_artist_counts", md)

    def test_stage_cache_roundtrip_and_key_invalidation(self):
        cfg = {"seed": 909, "checkpoint_step": 24000}
        cfg_sha = run_exp15._config_sha256(cfg)
        ckpt_sha = "deadbeef" * 8
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "stage2_cache.json"
            payload = {"stage2_out": {"ok": True}, "crops_by_stratum": {"silent_quiet": []}}
            run_exp15._save_stage_cache(cache_path, "stage2", ckpt_sha, cfg_sha, payload)

            hit = run_exp15._load_stage_cache(cache_path, "stage2", ckpt_sha, cfg_sha)
            self.assertEqual(hit, payload)
            self.assertIsNone(run_exp15._load_stage_cache(cache_path, "stage1", ckpt_sha, cfg_sha))
            self.assertIsNone(run_exp15._load_stage_cache(cache_path, "stage2", "0" * 64, cfg_sha))
            self.assertIsNone(run_exp15._load_stage_cache(cache_path, "stage2", ckpt_sha, "1" * 64))

        parser = run_exp15._build_arg_parser()
        parsed = parser.parse_args(["--authorize-full-diagnostics", "--resume"])
        self.assertTrue(parsed.authorize_full_diagnostics)
        self.assertTrue(parsed.resume)


if __name__ == "__main__":
    unittest.main()
