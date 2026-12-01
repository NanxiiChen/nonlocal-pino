"""Draw the corrosion comparison model's ranked evolution on the documented FEM64 cohort."""
import argparse
import csv
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from scripts.prepare_ranked_main_fields import error, read, select, write
from scripts.render_ranked_main_figures import REPO, render_from_spec


def draw(output):
    source = REPO / "assets/ceramic-full64"
    index = read(source / "field_index.json")
    with (source / "case_errors.csv").open() as stream:
        errors = {int(row["test_id"]): float(row["phi_relative_l2_pct"])
                  for row in csv.DictReader(stream) if row["method"] == "nonlocal_replay"}
    method = index["methods"]["nonlocal_replay"]
    records = []
    for case in index["cases"]:
        i = case["test_id"]
        prediction = case["predictions"]["nonlocal_replay"]
        with np.load(case["reference"]) as ref, np.load(prediction) as pred:
            np.testing.assert_array_equal(pred["points"], ref["points"])
            np.testing.assert_array_equal(pred["times"], ref["times"])
            np.testing.assert_allclose(ref["physical_time"], np.arange(11)*35, atol=1e-12, rtol=0)
            score = error(pred["prediction"][..., 0], ref["fields"][..., 0])
            np.testing.assert_allclose(100*score, errors[i], rtol=1e-12, atol=1e-13)
        records.append(dict(index=i, prediction=prediction, reference=case["reference"], error=score))
    if sorted(r["index"] for r in records) != list(range(64)) or method["checkpoint_step"] != 20000:
        raise ValueError("Expected the full matched final-20k cohort")
    selected = select(records)
    spec = read(REPO/"artifacts/particle_corrosion_main_figure.json")
    spec.update(checkpoint=method["checkpoint"], config=method["configuration"])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        write(work/"ceramic_ranking.json", dict(checkpoint=method["checkpoint"], count=len(records),
                                                records=records, selected=selected))
        fig = render_from_spec("ceramic", work, spec)
        for kind in ("pdf", "png"):
            copyfile(fig["outputs"][kind], output/f"ceramic-evolution.{kind}")
    write(output/"ceramic-evolution.json", dict(
        field_index="assets/ceramic-full64/field_index.json", scores="assets/ceramic-full64/case_errors.csv",
        method="nonlocal_replay", checkpoint=method["checkpoint"], checkpoint_sha256=method["checkpoint_sha256"],
        cohort=len(records), rank_rule=fig["selection"], rank_metric=fig["metric"],
        ranked_over_times_s=index["physical_times_seconds"], displayed_times_s=[0, 70, 175, 280, 350],
        selected=[dict(test_id=r["index"], rank=r["rank_label"], error_pct=100*r["error"],
                       panel_errors_pct=[100*value for value in r["panel_errors"]]) for r in fig["selected"]],
        replicate=".venv/bin/python -m scripts.render_ceramic_matched_gallery --output assets/pino-case-coverage"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    draw(parser.parse_args().output)
