"""Unit tests for Exp17 calibrated loss, extended validation, permutation gates, and model parity."""
import sys

sys.dont_write_bytecode = True

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from contextlib import contextmanager
import json
from pathlib import Path
import unittest

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
EXP17_DIR = TESTS_DIR.parent
EXP10_DIR = EXP17_DIR.parent / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP17_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from loss_candidates import normalized_mse_loss
from loss_exp17 import (
    EXP17_TERM_NAMES,
    EXP17_WEIGHTS,
    asym_leak_loss,
    exp17_calibrated_loss,
)
from scratch_model import RATE, SEGMENT, Separator, seed_all
from scratch_train import model_digest
from train_exp17 import (
    artist_macro_exp17,
    evaluate_exp17,
    evaluate_pilot_gates,
    exact_artist_permutation_test,
    load_config,
    song_metrics_exp17,
)


def _synthetic_dev_panel():
    """Create a 16-song, 7-artist synthetic panel matching Exp10's structure."""
    # Distribute 16 songs across 7 artists: 3, 3, 2, 2, 2, 2, 2
    counts = [3, 3, 2, 2, 2, 2, 2]
    dev = {}
    idx = 0
    for a_idx, cnt in enumerate(counts):
        artist = f"artist_{a_idx}"
        for _ in range(cnt):
            uid = f"00000000-0000-0000-0000-{idx:012d}"
            dev[uid] = {"uuid": uid, "artist_key": artist}
            idx += 1
    return dev


def _make_val_arm(dev, offsets_by_artist):
    songs = []
    for uid, meta in dev.items():
        off = offsets_by_artist[meta["artist_key"]]
        songs.append(
            {
                "uuid": uid,
                "artist_key": meta["artist_key"],
                "vocal_sdr_db": 6.20 + off["vocal_sdr_db"],
                "instrumental_sdr_db": 12.14 + off["instrumental_sdr_db"],
                "v_side_sdr_db": 1.01 + off["v_side_sdr_db"],
                "i_side_sdr_db": 8.76 + off["i_side_sdr_db"],
                "abs_vocal_bleed_coeff": 0.193 + off["abs_vocal_bleed_coeff"],
                "signed_vocal_bleed_coeff": 0.193 + off["abs_vocal_bleed_coeff"],
                "vocal_si_sdr_db": 5.5,
                "instrumental_si_sdr_db": 11.5,
                "inst_to_vocal_bleed_coeff": -0.02,
                "mixture_max_abs": 1e-6,
            }
        )
    return {"songs": songs, "artist_macro": artist_macro_exp17(songs)}


class TestExp17(unittest.TestCase):
    def test_zero_loss_and_zero_grad_at_estimate_equals_target(self):
        torch.manual_seed(123)
        mix = torch.randn(2, 2, RATE * 2)
        tgt = torch.randn(2, 2, RATE * 2)
        est = tgt.clone().detach().requires_grad_(True)
        total, breakdown = exp17_calibrated_loss(mix, est, tgt)
        self.assertEqual(float(total.item()), 0.0)
        for name in EXP17_TERM_NAMES:
            self.assertEqual(float(breakdown[name].item()), 0.0)
            self.assertEqual(float(breakdown["weighted"][name].item()), 0.0)
        total.backward()
        self.assertIsNotNone(est.grad)
        self.assertEqual(float(est.grad.abs().max().item()), 0.0)

    def test_edge_cases_finite_loss_and_gradients(self):
        torch.manual_seed(456)
        b, l = 2, RATE * 2
        cases = {
            "all_zero": (torch.zeros(b, 2, l), torch.zeros(b, 2, l), torch.zeros(b, 2, l)),
            "all_zero_est_nonzero": (
                torch.zeros(b, 2, l),
                0.01 * torch.randn(b, 2, l),
                torch.zeros(b, 2, l),
            ),
            "pure_mono": (
                torch.randn(b, 1, l).expand(b, 2, l).clone(),
                torch.randn(b, 1, l).expand(b, 2, l).clone(),
                torch.randn(b, 1, l).expand(b, 2, l).clone(),
            ),
            "anti_phase": (
                torch.cat([a := torch.randn(b, 1, l), -a], dim=1),
                torch.cat([c := torch.randn(b, 1, l), -c], dim=1),
                torch.cat([d := torch.randn(b, 1, l), -d], dim=1),
            ),
            "silent_vocal": (
                torch.randn(b, 2, l),
                0.05 * torch.randn(b, 2, l),
                torch.zeros(b, 2, l),
            ),
        }
        for name, (mix, est_raw, tgt) in cases.items():
            with self.subTest(case=name):
                est = est_raw.detach().requires_grad_(True)
                total, breakdown = exp17_calibrated_loss(mix, est, tgt)
                self.assertTrue(bool(torch.isfinite(total)), f"Non-finite total in {name}")
                self.assertGreaterEqual(float(total.item()), 0.0)
                total.backward()
                self.assertIsNotNone(est.grad)
                self.assertTrue(bool(torch.isfinite(est.grad).all()), f"Non-finite grad in {name}")
                for term in EXP17_TERM_NAMES:
                    self.assertTrue(bool(torch.isfinite(breakdown[term])), f"Non-finite {term} in {name}")

    def test_loss_weight_wiring_and_no_inact_terms(self):
        cfg = load_config()
        expected = {
            "complex_mse": 1.0,
            "logmag_l1": 0.5,
            "wave_l1": 2.0,
            "side_l1": 0.25,
            "asym_leak": 0.123,
            "reflect_mr_ms_logmag": 3.5,
        }
        self.assertEqual(EXP17_WEIGHTS, expected)
        self.assertEqual(cfg["loss_weights"], expected)
        self.assertNotIn("leakage", cfg["loss_weights"])
        for forbidden in ("inact_l2_45", "inact_l2_55", "inact_l2_80"):
            self.assertNotIn(forbidden, cfg["loss_weights"])
            self.assertIn(forbidden, cfg["omitted_loss_terms"])

        torch.manual_seed(789)
        mix = torch.randn(2, 2, RATE * 2)
        tgt = torch.randn(2, 2, RATE * 2)
        est = (tgt + 0.1 * torch.randn_like(tgt)).detach().requires_grad_(True)
        total, breakdown = exp17_calibrated_loss(mix, est, tgt)
        reconstructed = sum(expected[k] * breakdown[k] for k in EXP17_TERM_NAMES)
        self.assertAlmostEqual(float(total.item()), float(reconstructed.item()), places=6)
        self.assertEqual(set(breakdown["weighted"].keys()), set(EXP17_TERM_NAMES))

    def test_asym_leak_removes_positive_deadzone(self):
        # Construct P_j = +0.03 (inside Exp10's [-0.05, +0.05] dead-zone)
        tgt = torch.full((1, 2, RATE), 0.1, dtype=torch.float32)
        est = (0.97 * tgt).detach().requires_grad_(True)
        mix = tgt.clone()
        dummy_model = Separator(checkpoint_blocks=False)
        exp10_terms = normalized_mse_loss(dummy_model, mix, est, tgt)
        self.assertEqual(float(exp10_terms["leakage"].item()), 0.0)
        al = asym_leak_loss(mix, est, tgt)
        self.assertAlmostEqual(float(al.item()), 0.03**2, places=6)
        g = torch.autograd.grad(al, est)[0]
        self.assertGreater(float(g.abs().max().item()), 0.0)

    def test_reflect_stft_deterministic_cuda_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        prev = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            mix = torch.randn(2, 2, RATE * 2, device="cuda")
            tgt = torch.randn(2, 2, RATE * 2, device="cuda")
            est = (tgt + 0.1 * torch.randn_like(tgt)).detach().requires_grad_(True)
            total, _ = exp17_calibrated_loss(mix, est, tgt)
            total.backward()
            self.assertTrue(bool(torch.isfinite(est.grad).all()))
        finally:
            torch.use_deterministic_algorithms(prev)

    def test_extended_validation_metrics_and_permutation_gates(self):
        # Synthetic song_metrics_exp17 and evaluate_exp17 check
        rng = np.random.default_rng(7)
        n = RATE * 2
        vocals = 0.2 * rng.standard_normal((2, n)).astype(np.float32)
        inst = 0.3 * rng.standard_normal((2, n)).astype(np.float32)
        mix = vocals + inst
        pred_v = (0.95 * vocals + 0.05 * inst).astype(np.float32)
        pred_i = mix - pred_v
        sm = song_metrics_exp17(mix, vocals, inst, pred_v, pred_i)
        for key in (
            "vocal_sdr_db",
            "instrumental_sdr_db",
            "v_side_sdr_db",
            "i_side_sdr_db",
            "abs_vocal_bleed_coeff",
            "signed_vocal_bleed_coeff",
            "vocal_si_sdr_db",
            "instrumental_si_sdr_db",
            "inst_to_vocal_bleed_coeff",
        ):
            self.assertTrue(np.isfinite(sm[key]), f"Non-finite metric {key}")

        # Test exact 128-permutation test when all 7 artists improve equally
        deltas = {f"artist_{i}": 0.3 for i in range(7)}
        perm = exact_artist_permutation_test(deltas, higher_is_better=True)
        self.assertEqual(perm["n_sign_assignments"], 128)
        self.assertAlmostEqual(perm["exact_p_two_sided"], 2.0 / 128.0, places=9)
        self.assertAlmostEqual(perm["hodges_lehmann_delta"], 0.3, places=9)
        self.assertEqual(perm["artists_improved"], 7)

        # Test GO / NO-GO / artist-spread gates on synthetic 16-song / 7-artist panel
        dev = _synthetic_dev_panel()
        cfg = load_config()
        gates = cfg["pilot_gates_step_6000"]
        zero_off = {
            f"artist_{i}": {
                "vocal_sdr_db": 0.0,
                "instrumental_sdr_db": 0.0,
                "v_side_sdr_db": 0.0,
                "i_side_sdr_db": 0.0,
                "abs_vocal_bleed_coeff": 0.0,
            }
            for i in range(7)
        }
        base_arm = _make_val_arm(dev, zero_off)
        exp10_val = {"raw": base_arm, "ema": base_arm}

        # Case 1: GO (Raw passes on 5/7 artists, EMA has safe bleed <= +1pp)
        go_raw_off = {
            f"artist_{i}": {
                "vocal_sdr_db": 0.15 if i < 5 else -0.01,
                "instrumental_sdr_db": 0.02,
                "v_side_sdr_db": 0.40 if i < 5 else -0.05,
                "i_side_sdr_db": 0.20,
                "abs_vocal_bleed_coeff": -0.02 if i < 5 else 0.005,
            }
            for i in range(7)
        }
        go_val = {"raw": _make_val_arm(dev, go_raw_off), "ema": base_arm}
        res_go = evaluate_pilot_gates(go_val, exp10_val, dev, gates)
        self.assertEqual(res_go["decision"], "GO")
        self.assertTrue(res_go["raw_qualifies_go"])

        # Case 2: Blocked from GO if other branch suffers catastrophic bleed regression (> +1.00 pp)
        bad_ema_off = {
            f"artist_{i}": {**zero_off[f"artist_{i}"], "abs_vocal_bleed_coeff": 0.015}
            for i in range(7)
        }
        blocked_val = {"raw": _make_val_arm(dev, go_raw_off), "ema": _make_val_arm(dev, bad_ema_off)}
        res_blocked = evaluate_pilot_gates(blocked_val, exp10_val, dev, gates)
        self.assertNotEqual(res_blocked["decision"], "GO")
        self.assertFalse(res_blocked["raw_qualifies_go"])

        # Case 3: NO_GO if both branches worsen bleed > +0.50 pp
        nogo_off = {
            f"artist_{i}": {**zero_off[f"artist_{i}"], "abs_vocal_bleed_coeff": 0.008}
            for i in range(7)
        }
        nogo_arm = _make_val_arm(dev, nogo_off)
        res_nogo = evaluate_pilot_gates({"raw": nogo_arm, "ema": nogo_arm}, exp10_val, dev, gates)
        self.assertEqual(res_nogo["decision"], "NO_GO")

    def test_evaluate_exp17_with_synthetic_loader(self):
        dev = {"00000000-0000-0000-0000-000000000000": {"uuid": "00000000-0000-0000-0000-000000000000", "artist_key": "a0"}}
        rng = np.random.default_rng(99)
        refs_arr = 0.1 * rng.standard_normal((2, SEGMENT + 1000, 2)).astype(np.float32)

        @contextmanager
        def _loader(_dev, _key):
            yield refs_arr

        model = Separator(checkpoint_blocks=False).eval().requires_grad_(False)
        res = evaluate_exp17(model, dev, torch.device("cpu"), reference_loader=_loader)
        self.assertEqual(len(res["songs"]), 1)
        self.assertIn("vocal_si_sdr_db", res["artist_macro"])
        self.assertIn("inst_to_vocal_bleed_coeff", res["artist_macro"])

    def test_initial_model_sha256_parity_with_exp10_seed909(self):
        cfg = load_config()
        seed_all(909, deterministic=True)
        model = Separator(checkpoint_blocks=True)
        n_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(n_params, cfg["expected_model_parameters"])
        self.assertEqual(model_digest(model), cfg["expected_initial_model_sha256"])


if __name__ == "__main__":
    unittest.main()
