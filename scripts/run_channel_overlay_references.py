"""Run and validate the matched FEM refinement trios for the frozen mid-channel gallery."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from ml_collections import ConfigDict
import numpy as np

from examples.channel_nsch2d.geometry import with_nominal
from examples.channel_nsch2d.validate_reference import assess


REPO = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify(stage, grid, dt, vector, config):
    meta = read(stage.with_suffix(".json"))
    if meta["grid"] != list(grid) or meta["dt"] != dt:
        raise ValueError(f"Unexpected FEM grid or time step in {stage}")
    np.testing.assert_array_equal(meta["amplitudes"], vector)
    with np.load(stage, allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["amplitudes"], vector)
        expected_times = np.linspace(0, config.physical.terminal_time, config.reference.snapshots)
        np.testing.assert_array_equal(raw["time"], expected_times)
        fields = raw["fields"]
        if fields.shape != (13, 3840, 5) or not np.isfinite(fields).all():
            raise ValueError(f"Invalid FEM fields in {stage}")


def solve(case, folder, name, grid, dt, config):
    final = folder / f"bdf-{name}.npz"
    coeff = case["coefficients"]
    if final.is_file() and final.with_suffix(".json").is_file():
        verify(final, grid, dt, coeff, config)
        return "reused"
    with TemporaryDirectory(dir=folder, prefix=f"inflight-{name}-") as tmp:
        out = Path(tmp) / final.name
        cmd = [
            sys.executable, "-m", "examples.channel_nsch2d.solver",
            "--saved-config", str(folder / "config.json"), "--grid", *map(str, grid),
            "--dt", str(dt), "--query-grid", "96", "40", "--common-query-grid", "96", "40",
            "--parameters", *map(str, coeff), "--output", str(out),
        ]
        with (folder / f"{name}.log").open("a") as log:
            subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
        verify(out, grid, dt, coeff, config)
        out.replace(final)
        out.with_suffix(".json").replace(final.with_suffix(".json"))
    return "solved"


def run(plan_path, root, workers):
    if workers < 1:
        raise ValueError("Expected a positive worker count")
    if not os.environ.get("CONDA_PREFIX") or Path(os.environ["CONDA_PREFIX"]).name != "fenicsenv":
        raise ValueError("Activate fenicsenv before running the independent FEM")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    plan = read(plan_path)
    config = ConfigDict(read(plan["config"]))
    cases = plan["new_geometries"]
    np.testing.assert_array_equal([c["draw_id"] for c in cases], np.arange(3, 27))
    root.mkdir(parents=True, exist_ok=True)
    stages = [("fine", config.reference.fine_grid, config.reference.refined_dt),
              ("time", config.reference.fine_grid, config.reference.dt),
              ("coarse", config.reference.coarse_grid, config.reference.refined_dt)]
    folders = {}
    for case in cases:
        folder = root / f"case_{case['draw_id']:03d}"
        folder.mkdir(exist_ok=True)
        current = with_nominal(config, case["coefficients"])
        current.reference.root = str(folder)
        cfg = json.loads(current.to_json())
        path = folder / "config.json"
        if path.exists() and read(path) != cfg:
            raise ValueError(f"Conflicting saved configuration for {folder}")
        write(path, cfg)
        folders[case["draw_id"]] = folder
    start = time.monotonic()
    failed = []
    finished = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for name, grid, dt in stages:
            for case in cases:
                draw_id = case["draw_id"]
                job = pool.submit(solve, case, folders[draw_id], name, grid, dt, config)
                jobs[job] = (draw_id, name)
        for job in as_completed(jobs):
            key = jobs[job]
            try:
                state = job.result()
            except Exception as exc:
                failed.append(dict(case=key[0], stage=key[1], error=repr(exc)))
            else:
                finished.append(dict(case=key[0], stage=key[1], state=state))
            progress = dict(workers=workers, seconds=time.monotonic() - start, finished=finished, failed=failed)
            write(root / "progress.json", progress)
            print(f"{key}: {len(finished)} completed; {len(failed)} failed", flush=True)
    if failed:
        raise RuntimeError(f"FEM stage errors recorded in {root/'progress.json'}")
    passed = []
    for i, folder in folders.items():
        local = ConfigDict(read(folder / "config.json"))
        paths = [folder / f"bdf-{k}.npz" for k in ("coarse", "time", "fine")]
        with (folder / "refinement.log").open("w") as log, redirect_stdout(log):
            try:
                gate = assess(local, *paths)
            except RuntimeError as exc:
                failed.append(dict(case=i, error=str(exc)))
                continue
        if gate["common_queries"]["status"] != "passed":
            raise ValueError(f"Common physical queries failed for {folder}")
        passed.append(i)
    summary = dict(passed=passed, failed=failed, workers=workers,
                   plan=str(plan_path.resolve()), seconds=time.monotonic() - start)
    write(root / "cohort-refinement.json", summary)
    if failed:
        raise RuntimeError(f"Reference refinement failures in {root/'cohort-refinement.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    run(args.plan, args.root.resolve(), args.workers)
