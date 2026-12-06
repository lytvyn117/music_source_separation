"""Unit tests for Exp18B SeparatorV2B, amplitude envelope preservation, optimizer/EMA hygiene, and gates."""
import sys

sys.dont_write_bytecode = True

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from contextlib import contextmanager
import math
from pathlib import Path
import shutil
import stat
from tempfile import mkdtemp
import unittest

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel

TESTS_DIR = Path(__file__).resolve().parent
EXP18B_DIR = TESTS_DIR.parent
EXP10_DIR = EXP18B_DIR.parent / "exp10_scratch"
EXP09_CORE_DIR = EXP10_DIR / "exp09_core"

for _p in (str(EXP18B_DIR), str(EXP10_DIR), str(EXP09_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from checkpoint import Store, write_json
from model_v2b import (
    _ROPE_CACHE,
    BANDS_V2,
    RATE,
    SEGMENT,
    WIDTH,
    SeparatorV2B,
    clear_rope_cache,
    compute_bounded_mask,
    derive_bands_v2,
    head_hidden_dim,
)
from scratch_model import BANDS, seed_all
from scratch_train import model_digest
from train_exp18b import (
    BACKENDS,
    EXP10_LOSS_WEIGHTS,
    Experiment18B,
    WarmupEMA,
    _render_pilot_markdown,
    artist_macro_exp18b,
    build_optimizer_param_groups,
    build_warmup_cosine_scheduler,
    ema_decay_at_step,
    ema_digest,
    evaluate_exp18b,
    evaluate_pilot_gates,
    exact_artist_permutation_test,
    inspect_param_group_names,
    load_config,
    song_metrics_exp18b,
)


def _synthetic_dev_panel():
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
    return {"songs": songs, "artist_macro": artist_macro_exp18b(songs)}


class TestExp18B(unittest.TestCase):
    def test_bands_v2_and_parameter_audit_and_param_groups(self):
        cfg = load_config()
        self.assertEqual(cfg["loss_objective"], "normalized_mse_bleed")
        self.assertEqual(cfg["loss_weights"], EXP10_LOSS_WEIGHTS)
        self.assertEqual(len(BANDS_V2), 76)
        self.assertEqual(sum(BANDS_V2), 1025)
        self.assertLessEqual(max(BANDS_V2), 33)
        self.assertEqual(derive_bands_v2((48, 128, 129)), (24, 24, 32, 32, 32, 32, 32, 32, 32, 33))
        self.assertEqual(sum(BANDS), 1025)

        seed_all(909, deterministic=True)
        model = SeparatorV2B(checkpoint_blocks=True)
        n_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(n_params, 15201308)
        self.assertEqual(n_params, cfg["expected_model_parameters"])
        self.assertEqual(model_digest(model), cfg["expected_initial_model_sha256"])

        split_names = inspect_param_group_names(model)
        groups = build_optimizer_param_groups(model, weight_decay=0.01)
        self.assertEqual(groups[0]["weight_decay"], 0.01)
        self.assertEqual(groups[1]["weight_decay"], 0.0)
        self.assertEqual(len(groups[0]["params"]), len(split_names["decay"]))
        self.assertEqual(len(groups[1]["params"]), len(split_names["no_decay"]))

        all_names = [name for name, _ in model.named_parameters()]
        self.assertEqual(set(split_names["decay"]) & set(split_names["no_decay"]), set())
        self.assertEqual(set(split_names["decay"]) | set(split_names["no_decay"]), set(all_names))

        self.assertIn("band_pos_emb", split_names["no_decay"])
        for name, param in model.named_parameters():
            if "norm" in name.lower() or name.endswith(".bias") or name == "band_pos_emb" or param.ndim < 2:
                self.assertIn(name, split_names["no_decay"], f"{name} should have zero weight decay")
            else:
                self.assertIn(name, split_names["decay"], f"{name} should have weight decay 0.01")

    def test_project_preserves_time_frequency_amplitude_envelope(self):
        seed_all(909, deterministic=True)
        model = SeparatorV2B(checkpoint_blocks=False).eval().requires_grad_(False)

        # Verify self.project has no RMSNorm layers and consists purely of Linear(8 * band_w, WIDTH).
        self.assertFalse(any(isinstance(m, torch.nn.RMSNorm) for m in model.project.modules()))
        self.assertEqual(len(model.project), len(BANDS_V2))
        for proj, band_w in zip(model.project, BANDS_V2):
            self.assertIsInstance(proj, torch.nn.Linear)
            self.assertEqual(proj.in_features, 8 * band_w)
            self.assertEqual(proj.out_features, WIDTH)
        # Readout heads still retain RMSNorm(WIDTH).
        for head in model.readout:
            self.assertIsInstance(head[0], torch.nn.RMSNorm)

        torch.manual_seed(31)
        base = 0.5 * torch.randn(2, 10, 1025, 8, dtype=torch.float32)
        values = torch.cat([base, 4.0 * base], dim=1)
        with torch.no_grad():
            tokens = model.project_bands(values)
            norm_first = float(tokens[:, :10].norm())
            norm_second = float(tokens[:, 10:].norm())
            ratio = norm_second / norm_first
            self.assertGreater(ratio, 3.85)
            self.assertLess(ratio, 4.15)

            biases = torch.stack([p.bias for p in model.project], dim=0)[None, None, :, :]
            unbiased_first = tokens[:, :10] - biases
            unbiased_second = tokens[:, 10:] - biases
            self.assertLessEqual(float((unbiased_second - 4.0 * unbiased_first).abs().max()), 1e-5)

            # Scale a single frequency band (band index 50) by 3.0 and verify localized proportionality.
            band_idx = 50
            b_start = sum(BANDS_V2[:band_idx])
            b_end = b_start + BANDS_V2[band_idx]
            values_band_scaled = values.clone()
            values_band_scaled[:, :, b_start:b_end, :] *= 3.0
            tokens_band_scaled = model.project_bands(values_band_scaled)

            band_ratio = float(tokens_band_scaled[:, :, band_idx].norm() / tokens[:, :, band_idx].norm())
            self.assertGreater(band_ratio, 2.85)
            self.assertLess(band_ratio, 3.15)
            unbiased_orig_band = tokens[:, :, band_idx] - biases[:, :, band_idx]
            unbiased_scaled_band = tokens_band_scaled[:, :, band_idx] - biases[:, :, band_idx]
            self.assertLessEqual(float((unbiased_scaled_band - 3.0 * unbiased_orig_band).abs().max()), 1e-5)

            other_mask = torch.ones(len(BANDS_V2), dtype=torch.bool)
            other_mask[band_idx] = False
            self.assertEqual(
                float((tokens_band_scaled[:, :, other_mask] - tokens[:, :, other_mask]).abs().max()),
                0.0,
            )

    def test_rms_scale_equivariance_zero_input_and_mixture_consistency(self):
        seed_all(909, deterministic=True)
        model = SeparatorV2B(checkpoint_blocks=False).eval().requires_grad_(False)
        torch.manual_seed(17)
        x = 0.08 * torch.randn(2, 2, 8820, dtype=torch.float32)
        with torch.no_grad():
            v0, i0 = model(x)
            self.assertLessEqual(float((v0 + i0 - x).abs().max()), 1e-5)
            for scale in (0.25, 0.5, 2.0, 4.0):
                with self.subTest(scale=scale):
                    vs, is_ = model(scale * x)
                    self.assertLessEqual(float((vs - scale * v0).abs().max()), 1e-5)
                    self.assertLessEqual(float((vs + is_ - scale * x).abs().max()), 1e-5)
            vz, iz = model(torch.zeros_like(x))
            self.assertEqual(float(vz.abs().max()), 0.0)
            self.assertEqual(float(iz.abs().max()), 0.0)

    def test_mask_cap_and_full_rank_glu_heads(self):
        for band_w in BANDS_V2:
            self.assertGreaterEqual(head_hidden_dim(band_w), 4 * band_w)

        eps = torch.tensor([[1e-5, 0.0]], dtype=torch.float32)
        slope = float(compute_bounded_mask(eps)[0, 0] / eps[0, 0])
        self.assertAlmostEqual(slope, 1.0, places=5)

        for mag in (3.0, 5.0, 10.0, 100.0, 5000.0):
            parts = torch.tensor([[mag, mag]], dtype=torch.float32)
            norm = float(torch.view_as_complex(compute_bounded_mask(parts)).abs().item())
            self.assertGreater(norm, 2.0)
            self.assertLess(norm, 4.0)

        seed_all(909, deterministic=True)
        model = SeparatorV2B(checkpoint_blocks=False).eval().requires_grad_(False)
        with torch.no_grad():
            for head in model.readout:
                head[-1].weight.mul_(200.0)
            x = 0.08 * torch.randn(1, 2, 8820, dtype=torch.float32)
            _, _, mask = model(x, return_mask=True)
            max_mag = float(mask.abs().max())
            self.assertGreater(max_mag, 2.0)
            self.assertLess(max_mag, 4.0)

    def test_rope_cache_and_band_pos_emb(self):
        clear_rope_cache()
        seed_all(909, deterministic=True)
        model = SeparatorV2B(checkpoint_blocks=False).train()
        x = 0.08 * torch.randn(2, 2, 8820, dtype=torch.float32)
        vocals, inst = model(x)
        loss = vocals.square().mean() + 0.1 * inst.square().mean()
        loss.backward()

        expected_frames = 8820 // 441 + 1
        self.assertEqual(list(_ROPE_CACHE.keys()), [(expected_frames, torch.device("cpu"), torch.float32)])
        self.assertIsNotNone(model.band_pos_emb.grad)
        self.assertTrue(bool(torch.isfinite(model.band_pos_emb.grad).all()))
        self.assertGreater(float(model.band_pos_emb.grad.abs().max()), 0.0)

    def test_warmup_cosine_lr_and_warmup_ema_progression(self):
        model = torch.nn.Linear(4, 2)
        groups = build_optimizer_param_groups(model, weight_decay=0.01)
        opt = torch.optim.AdamW(groups, lr=3e-4, weight_decay=0.01, foreach=False, fused=False)
        sched = build_warmup_cosine_scheduler(
            opt, lr=3e-4, warmup_steps=500, total_steps=24000, start_factor=0.01, eta_min=3e-5
        )
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 3e-6, places=12)
        lrs = {}
        for step in range(1, 24001):
            opt.step()
            sched.step()
            if step in (1, 500, 6000, 24000):
                lrs[step] = opt.param_groups[0]["lr"]

        self.assertAlmostEqual(lrs[1], 3e-4 * (0.01 + 0.99 / 500.0), places=12)
        self.assertAlmostEqual(lrs[500], 3e-4, places=12)
        expected_6k = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1.0 + math.cos(math.pi * (6000 - 500) / 23500.0))
        self.assertAlmostEqual(lrs[6000], expected_6k, places=12)
        self.assertAlmostEqual(lrs[24000], 3e-5, places=12)

        self.assertAlmostEqual(ema_decay_at_step(1), 2.0 / 11.0, places=12)
        self.assertAlmostEqual(ema_decay_at_step(10), 11.0 / 20.0, places=12)
        self.assertAlmostEqual(ema_decay_at_step(100), 101.0 / 110.0, places=12)
        self.assertAlmostEqual(ema_decay_at_step(1000), 1001.0 / 1010.0, places=12)
        self.assertAlmostEqual(ema_decay_at_step(8990), 0.999, places=12)
        self.assertAlmostEqual(ema_decay_at_step(24000), 0.999, places=12)

        with torch.no_grad():
            model.weight.fill_(1.0)
            model.bias.fill_(0.0)
        ema = WarmupEMA(model, max_decay=0.999)
        with torch.no_grad():
            model.weight.fill_(2.0)
        d1 = ema.update(model)
        self.assertAlmostEqual(d1, 2.0 / 11.0, places=12)
        expected_w = d1 * 1.0 + (1.0 - d1) * 2.0
        self.assertAlmostEqual(float(ema.weights["weight"][0, 0]), expected_w, places=6)

    def test_deterministic_checkpoint_save_and_resume_parity(self):
        cfg = load_config()
        use_cuda = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        device = torch.device("cuda" if use_cuda else "cpu")
        prev_det = torch.are_deterministic_algorithms_enabled()
        temp_root = Path(mkdtemp(prefix="exp18b_unit_ckpt_", dir=EXP18B_DIR))
        try:
            seed_all(cfg["seed"], deterministic=True)
            torch.manual_seed(2026)
            batches = [
                (
                    0.08 * torch.randn(2, 2, RATE, device=device),
                    0.04 * torch.randn(2, 2, RATE, device=device),
                )
                for _ in range(4)
            ]
            identity = "b" * 64
            ckpt_dir = temp_root / "ckpt"
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            with Store(ckpt_dir, identity, interval=2, maximum=cfg["t_max"]) as store:
                cm = sdpa_kernel(BACKENDS) if use_cuda else contextmanager(lambda: (yield))()
                with cm:
                    run = Experiment18B(cfg, identity, device)
                    write_json(ckpt_dir / "run.json", {"identity": identity})
                    losses = []
                    for batch in batches:
                        m = run.update(batch)
                        losses.append(m["loss"])
                        if run.step == 2:
                            run.record(
                                {
                                    "raw": {
                                        "artist_macro": {
                                            "vocal_sdr_db": 0.0,
                                            "instrumental_sdr_db": 0.0,
                                            "v_side_sdr_db": 0.0,
                                            "i_side_sdr_db": 0.0,
                                            "abs_vocal_bleed_coeff": 0.1,
                                        }
                                    },
                                    "ema": {
                                        "artist_macro": {
                                            "vocal_sdr_db": 0.0,
                                            "instrumental_sdr_db": 0.0,
                                            "v_side_sdr_db": 0.0,
                                            "i_side_sdr_db": 0.0,
                                            "abs_vocal_bleed_coeff": 0.1,
                                        }
                                    },
                                }
                            )
                            store.commit(run.state())
                    expected_raw_sha = model_digest(run.raw.model)
                    expected_ema_sha = ema_digest(run.ema)
                    expected_sched = run.raw.scheduler.state_dict()

            seed_all(cfg["seed"], deterministic=True)
            with Store(ckpt_dir, identity, interval=2, maximum=cfg["t_max"]) as store:
                cm = sdpa_kernel(BACKENDS) if use_cuda else contextmanager(lambda: (yield))()
                with cm:
                    resumed = Experiment18B(cfg, identity, device)
                    resumed.restore(store.recover())
                    resumed_losses = []
                    for batch in batches[2:]:
                        resumed_losses.append(resumed.update(batch)["loss"])
                    self.assertEqual(model_digest(resumed.raw.model), expected_raw_sha)
                    self.assertEqual(ema_digest(resumed.ema), expected_ema_sha)
                    self.assertEqual(resumed.raw.scheduler.state_dict(), expected_sched)
                    self.assertAlmostEqual(resumed_losses[-1], losses[-1], places=7)
        finally:
            torch.use_deterministic_algorithms(prev_det)
            if temp_root.exists():
                for item in temp_root.rglob("*"):
                    try:
                        os.chmod(item, stat.S_IREAD | stat.S_IWRITE)
                    except OSError:
                        pass
                shutil.rmtree(temp_root, ignore_errors=True)

    def test_extended_metrics_and_step6000_gates(self):
        rng = np.random.default_rng(7)
        n = RATE * 2
        vocals = 0.2 * rng.standard_normal((2, n)).astype(np.float32)
        inst = 0.3 * rng.standard_normal((2, n)).astype(np.float32)
        mix = vocals + inst
        pred_v = (0.95 * vocals + 0.05 * inst).astype(np.float32)
        pred_i = mix - pred_v
        sm = song_metrics_exp18b(mix, vocals, inst, pred_v, pred_i)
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

        dev_one = {
            "00000000-0000-0000-0000-000000000000": {
                "uuid": "00000000-0000-0000-0000-000000000000",
                "artist_key": "a0",
            }
        }
        refs_arr = 0.1 * np.random.default_rng(99).standard_normal((2, SEGMENT + 1000, 2)).astype(np.float32)

        @contextmanager
        def _loader(_dev, _key):
            yield refs_arr

        model = SeparatorV2B(checkpoint_blocks=False).eval().requires_grad_(False)
        eval_res = evaluate_exp18b(model, dev_one, torch.device("cpu"), reference_loader=_loader)
        self.assertEqual(len(eval_res["songs"]), 1)
        self.assertIn("vocal_si_sdr_db", eval_res["artist_macro"])

        deltas = {f"artist_{i}": 0.3 for i in range(7)}
        perm = exact_artist_permutation_test(deltas, higher_is_better=True)
        self.assertEqual(perm["n_sign_assignments"], 128)
        self.assertAlmostEqual(perm["exact_p_two_sided"], 2.0 / 128.0, places=9)
        self.assertEqual(perm["artists_improved"], 7)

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

        go_raw_off = {
            f"artist_{i}": {
                "vocal_sdr_db": 0.25 if i < 5 else -0.02,
                "instrumental_sdr_db": 0.15,
                "v_side_sdr_db": 0.20,
                "i_side_sdr_db": 0.10,
                "abs_vocal_bleed_coeff": 0.002,
            }
            for i in range(7)
        }
        go_val = {"raw": _make_val_arm(dev, go_raw_off), "ema": base_arm}
        res_go = evaluate_pilot_gates(go_val, exp10_val, dev, gates)
        self.assertEqual(res_go["decision"], "GO")
        self.assertTrue(res_go["raw_qualifies_go"])

        md = _render_pilot_markdown(
            {
                "generated_utc": "2026-11-30T00:00:00+00:00",
                "exp18b_step_6000": go_val,
                "gate_evaluation": res_go,
                "comparison_vs_exp12": None,
            }
        )
        self.assertIn("EXP18B SeparatorV2B Step-6,000 Pilot Report", md)
        self.assertIn("**GO**", md)

        bad_ema_off = {
            f"artist_{i}": {**zero_off[f"artist_{i}"], "abs_vocal_bleed_coeff": 0.015}
            for i in range(7)
        }
        res_blocked = evaluate_pilot_gates(
            {"raw": _make_val_arm(dev, go_raw_off), "ema": _make_val_arm(dev, bad_ema_off)},
            exp10_val,
            dev,
            gates,
        )
        self.assertEqual(res_blocked["decision"], "INCONCLUSIVE")
        self.assertFalse(res_blocked["raw_qualifies_go"])

        neg_loao_off = {
            f"artist_{i}": {
                "vocal_sdr_db": 0.40 if i < 6 else -2.50,
                "instrumental_sdr_db": 0.20,
                "v_side_sdr_db": 0.20,
                "i_side_sdr_db": 0.10,
                "abs_vocal_bleed_coeff": 0.0,
            }
            for i in range(7)
        }
        res_loao = evaluate_pilot_gates({"raw": _make_val_arm(dev, neg_loao_off), "ema": base_arm}, exp10_val, dev, gates)
        self.assertEqual(res_loao["decision"], "INCONCLUSIVE")
        self.assertFalse(res_loao["branches"]["raw"]["checks"]["vocal_sdr_loao_min_positive"])

        nogo_off = {
            f"artist_{i}": {**zero_off[f"artist_{i}"], "vocal_sdr_db": -0.08}
            for i in range(7)
        }
        nogo_arm = _make_val_arm(dev, nogo_off)
        res_nogo = evaluate_pilot_gates({"raw": nogo_arm, "ema": nogo_arm}, exp10_val, dev, gates)
        self.assertEqual(res_nogo["decision"], "NO_GO")


if __name__ == "__main__":
    unittest.main()
