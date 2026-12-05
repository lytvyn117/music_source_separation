"""Independently reproduce the fixed 1,044-crop amplitude audit on approved audio."""
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

PREFLIGHT = Path(__file__).resolve().parent
sys.path.insert(0, str(PREFLIGHT.parents[1]))

from checkpoint import file_hash, read_json, write_json
from data import ARCHIVE, ROOT
from remix import RemixSource
from scratch_model import RATE, SEGMENT
from train_exp11 import bind

QUANTILES = (.05, .50, .90, .95, .99, 1)
THRESHOLDS = (-60, -50, -45)


def quantify(values):
    return dict(zip(("p05", "p50", "p90", "p95", "p99", "max"),
                    np.quantile(values, QUANTILES, method="linear").tolist()))


def measure(wave):
    magnitude = np.abs(wave)
    return (float(np.sqrt(np.square(wave, dtype=np.float64).mean())), float(magnitude.max()),
            int((magnitude > 1.).sum()), int((magnitude == 1.).sum()))


def summarize(rows):
    a = np.asarray(rows)
    sample_values = len(a) * 2 * SEGMENT
    return {
        "crops": len(a), "rms": quantify(a[:, 0]), "peak": quantify(a[:, 1]),
        "scalar_samples": sample_values,
        "scalar_samples_above_full_scale": int(a[:, 2].sum()),
        "scalar_samples_equal_full_scale": int(a[:, 3].sum()),
        "scalar_samples_above_full_scale_pct": float(100 * a[:, 2].sum() / sample_values),
        "crops_above_full_scale": int(np.count_nonzero(a[:, 2])),
        "crops_above_full_scale_pct": float(100 * np.count_nonzero(a[:, 2]) / len(a)),
    }


def verify_archived(stats, archived, samples, label):
    rms, peak, over, _ = stats
    if (not np.isclose(rms, archived["rms"], rtol=1e-12, atol=1e-14)
            or peak != archived["peak"] or over / samples != archived["fraction_over_full_scale"]):
        raise ValueError(f"Previously reported levels do not reproduce at {label}")


def main():
    cfg, roster = bind()
    old_path = ROOT / "audio_audit.json"
    old = read_json(old_path)
    expected = old["observations"]
    arms = defaultdict(list)
    vocal_rms, remixed_vocal_rms, gates, remixed_gates = [], [], [], []
    ratios = defaultdict(list)
    consumed = 0
    with TemporaryDirectory(dir=PREFLIGHT) as folder:
        with RemixSource(ARCHIVE, Path(folder), roster, cfg["exp09_settings"]["seed"]) as sampler:
            print(f"Staged {sampler.staging['songs']} approved songs", flush=True)
            for update in range(0, 6000, 23):
                _, crops, exp11, vocals, _ = sampler.arrays(update)
                for crop, mix, vocal in zip(crops, exp11, vocals):
                    archived = expected[consumed]
                    consumed += 1
                    if asdict(crop) != archived["crop"]:
                        raise ValueError("Independently generated audio address differs")
                    x, v, _ = sampler.readers[crop.vocal_uuid](crop.vocal_start, SEGMENT)
                    if not np.array_equal(v.T.view(np.uint32), vocal.view(np.uint32)):
                        raise ValueError(f"Vocal waveform changed for {crop}")
                    base, new = measure(x.T), measure(mix)
                    verify_archived(base, archived["exp10"], x.size, crop)
                    verify_archived(new, archived["exp11"], mix.size, crop)
                    arms["original_all"].append(base)
                    arms["exp11_all"].append(new)
                    v_ms = np.square(vocal, dtype=np.float64)
                    vrms = float(v_ms.mean() ** .5)
                    quiet_seconds = (v_ms.reshape(2, 4, RATE).mean(axis=(0, 2)) <= .005**2).tolist()
                    vocal_rms.append(vrms)
                    gates.extend(quiet_seconds)
                    if crop.remixed:
                        arms["paired_originals"].append(base)
                        arms["remixed"].append(new)
                        remixed_vocal_rms.append(vrms)
                        remixed_gates.extend(quiet_seconds)
                        for side, mixture_rms in (("paired_originals", base[0]), ("remixed", new[0])):
                            ratios[side].append(20 * np.log10(max(vrms, 1e-12) / max(mixture_rms, 1e-12)))
                    else:
                        arms["exp11_original_branch"].append(new)
    if consumed != len(expected):
        raise ValueError("Audit did not reproduce every saved crop")
    amplitudes = {k: summarize(v) for k, v in arms.items()}
    base, remix = (amplitudes[k]["rms"]["p05"] for k in ("paired_originals", "remixed"))

    def vocal_report(values, active_gates):
        return {
            "crops": len(values), "absolute_rms": quantify(values),
            "crops_below_dbfs": {str(threshold): int((np.asarray(values) < 10**(threshold / 20)).sum())
                                  for threshold in THRESHOLDS},
            "seconds_below_or_at_loss_gate": int(sum(active_gates)), "seconds_measured": len(active_gates),
        }

    result = {
        "input_audio_audit_sha256": file_hash(old_path), "sample_recomputed": consumed,
        "all_vocal_targets_bitwise_equal": True,
        "rms_p05_relative_increase_pct": 100 * (remix / base - 1),
        "amplitudes": amplitudes,
        "identical_vocal_statistics_original_and_new": {
            "all": vocal_report(vocal_rms, gates), "remix_pairs": vocal_report(remixed_vocal_rms, remixed_gates),
        },
        "vocal_to_mixture_rms_db": {
            k: {"quantiles_db": quantify(v), "crops_below_minus20_db": int((np.asarray(v) < -20).sum())}
            for k, v in ratios.items()
        },
    }
    write_json(PREFLIGHT / "audio_distribution.json", result)
    print(f"Recomputed {consumed} crops and {amplitudes['remixed']['crops']} pairs. "
          f"Paired RMS p05 increase: {result['rms_p05_relative_increase_pct']:.4f}%.", flush=True)


if __name__ == "__main__":
    main()
