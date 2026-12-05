"""Read-only baseline hash checks and complete pilot vocal-address parity."""
from pathlib import Path
import json
import shutil
import sys

PREFLIGHT = Path(__file__).resolve().parent
sys.path.insert(0, str(PREFLIGHT.parents[1]))

from checkpoint import file_hash, read_json, write_json
from data import ROOT
from remix import RemixSource
from train_exp11 import PILOT_UPDATES, bind

EXP10 = ROOT.parent / "exp10_scratch"
EXP09 = ROOT.parent.parent / "music_source_separation_exp09_scratch"
RUN10 = EXP10 / "runs" / "exp10_seed909"
RUN09 = EXP09 / "runs" / "exp09_mse_seed909"


def verify_artifacts():
    frozen = read_json(ROOT / "baseline_preservation.json")
    items = {Path(path): digest for path, digest in frozen["checks_against_frozen_provenance"].items()}
    items.update({RUN10 / name: digest for name, digest in frozen["exp10_run_artifact_sha256"].items()})
    items[RUN09 / "steps.jsonl"] = frozen["exp09_step_log_sha256"]
    recorded = read_json(EXP10 / "exp09_preservation.json")
    for row in recorded:
        items[EXP10 / "preserved_exp09" / row["path"]] = row["sha256"]
        items[EXP09 / row["path"]] = row["sha256"]
    mismatches, inaccessible = [], []
    for path, expected in items.items():
        try:
            digest = file_hash(path)
        except OSError as exc:
            inaccessible.append({"path": str(path), "error": str(exc)})
        else:
            if digest != expected:
                mismatches.append(str(path))
    if mismatches or inaccessible:
        raise ValueError(f"Frozen artifact check failed: {mismatches=}, {inaccessible=}")
    return {"matching_sha256": len(items),
            "published_exp10_numbered_bundles": sorted(p.name for p in (RUN10 / "checkpoints").iterdir()),
            "numbered_exp10_payloads_verified": False}


def verify_vocal_addresses():
    cfg, roster = bind()
    settings = cfg["exp09_settings"]
    sampler = RemixSource(None, None, roster, settings["seed"])
    remixed = samples = 0
    with (RUN10 / "steps.jsonl").open(encoding="utf-8") as log:
        for update in range(PILOT_UPDATES):
            baseline = json.loads(next(log))
            group, crops = sampler.address(update)
            if baseline["step"] != update + 1 or baseline["shard"] != group:
                raise ValueError("Optimizer counter or shard differs from Exp10")
            if [[c.vocal_uuid, c.vocal_start] for c in crops] != baseline["crops"]:
                raise ValueError(f"Vocal sources changed at index {update}")
            samples += len(crops)
            remixed += sum(c.remixed for c in crops)
    return {"address_matches": samples, "remixed": remixed, "total_crop_positions": samples}


def main():
    free = shutil.disk_usage(ROOT).free
    if free < 12 * 1024**3 or (ROOT / "runs").exists():
        raise ValueError("Insufficient disk or unexpected pilot output directory")
    result = {
        "free_GiB": free / 1024**3, "pilot_started": False,
        "preservation": verify_artifacts(), "pilot_vocal_addresses": verify_vocal_addresses(),
    }
    write_json(PREFLIGHT / "safety.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
