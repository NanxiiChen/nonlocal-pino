"""Freeze the next unseen spline-wall draws and measure FEM costs from the original runs."""
import argparse
import json
import math
from pathlib import Path

from ml_collections import ConfigDict
import numpy as np

from examples.channel_nsch2d.cohort import load
from examples.channel_nsch2d.geometry import sample_parameters


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def freeze(count, output):
    spec = read(ROOT / "artifacts/channel_main_figure_icefire_r.json")
    config = ConfigDict(read(spec["config"]))
    manifest = load(Path(spec["reserved_manifest"]), config)
    run = Path(spec["run"])
    if count < 1 or manifest["count"] != 3 or len(config.geometry.coefficients) != 16:
        raise ValueError("Expected a positive extension of the three original spline-wall geometries")
    seen = []
    for file in ("known_inputs.npz", "reserved_geometries.npz", "evaluation_inputs.npz"):
        with np.load(run/file, allow_pickle=False) as arrays:
            seen.extend(np.atleast_2d(arrays["amplitudes"]))
    refresh = [json.loads(line) for line in (run/"online_inputs.jsonl").read_text().splitlines()]
    seen.extend(row["training_amplitudes"] for row in refresh)
    protected = {np.asarray(row, dtype=np.float32).tobytes() for row in seen}
    protected_count = len(protected)
    draws = []
    for i in range(manifest["count"], manifest["count"] + count):
        rng = np.random.default_rng(np.random.SeedSequence([manifest["draw_seed"], manifest["draw_namespace"], i]))
        vector = sample_parameters(config, rng)
        key = np.asarray(vector, dtype=np.float32).tobytes()
        if key in protected:
            raise ValueError(f"Duplicate or previously used geometry at draw {i}")
        protected.add(key)
        draws.append(dict(draw_id=i, coefficients=vector.tolist()))
    timings = []
    for case in manifest["cases"]:
        folder = Path(case["root"])
        if read(folder/"reference-validation.json")["status"] != "passed":
            raise ValueError(f"Expected validated historical FEM trio in {folder}")
        rows = {}
        for name in ("coarse","time","fine"):
            metadata = read(folder/f"bdf-{name}.json")
            if (metadata["status"] not in ("completed_not_refinement_validated", "completed")
                    or not np.isfinite(metadata["seconds"]) or metadata["seconds"] <= 0):
                raise ValueError(f"Invalid numerical timing in {folder}, stage {name}")
            rows[name] = dict(seconds=metadata["seconds"], grid=metadata["grid"], dt=metadata["dt"])
        timings.append(dict(draw_id=case["draw_id"], root=str(folder), solves=rows,
                            total_seconds=sum(v["seconds"] for v in rows.values())))
    max_seconds = max(c["total_seconds"] for c in timings)
    reference_batch = read(Path(spec["reserved_manifest"]).parents[1]/"progress.json")
    workers = reference_batch["workers"]
    if workers != 4 or reference_batch["stage"] != "completed":
        raise ValueError("Expected the completed four-worker timing record")
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(stage="geometry_only_no_new_FEM_results", checkpoint=spec["checkpoint"],
        config=spec["config"], original_manifest=spec["reserved_manifest"], draw_seed=manifest["draw_seed"],
        draw_namespace=manifest["draw_namespace"], original_test_ids=[c["draw_id"] for c in manifest["cases"]],
        rolling_training_draws_checked=len(refresh), protected_distinct_in_training_precision=protected_count,
        selection="Next deterministic prior draws with no model or reference outputs used",
        new_geometries=draws, historical_timings=timings,
        observed_four_worker_batch=dict(seconds=reference_batch["seconds"], cases=reference_batch["cases"],
            note="Included nominal development geometry; coarse results reused on this archived batch."),
        projection="Estimated FEM compute only: ceil(new_count / 4) times the maximum archived per-case trio cost",
        planning=[dict(new_count=n, workers=workers,
            estimated_FEM_minutes=math.ceil(n/workers)*max_seconds/60) for n in (16,24,64)])
    output.write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    freeze(args.count, args.output)
