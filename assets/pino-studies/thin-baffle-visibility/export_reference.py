"""Export the two stored FEM trajectories and verify the published open curve."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def export(opening_record, refinement_record, published_curves, output):
    replay = json.loads(opening_record.read_text())
    levels = json.loads(refinement_record.read_text())
    time = np.array(replay["time"])
    mass0 = 0.49 * 0.36 / 2
    open_pct = 100 * np.array(replay["opened"]["right_mass"]) / mass0
    sealed_pct = 100 * np.array(replay["sealed"]["right_mass"]) / mass0
    with published_curves.open() as f:
        published = list(csv.DictReader(f))
    np.testing.assert_array_equal(time, [float(row["time"]) for row in published])
    np.testing.assert_allclose(open_pct, [float(row["fem_pct"]) for row in published],
                               atol=2e-11, rtol=0)
    np.testing.assert_array_equal(sealed_pct, np.zeros(51))
    fine = levels["levels"][-1]
    np.testing.assert_allclose(100 * np.array(fine["right_fraction"]), open_pct, atol=2e-11, rtol=0)
    np.testing.assert_allclose([replay["archived"]["initial_total"], fine["initial_mass"]],
                               mass0, atol=2e-15, rtol=0)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "reference.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("time", "open_fem_pct", "sealed_fem_pct"))
        writer.writerows(zip(time, open_pct, sealed_pct, strict=True))
    source = {
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (opening_record, refinement_record, published_curves)},
        "equation": levels["PDE"], "method": levels["method"], "mesh": levels["mesh"],
        "initial": levels["initial"], "initial_total_mass": mass0,
        "right_mass_definition": levels["right_fraction_definition"],
        "open_mesh": {k: fine[k] for k in ("h", "dt", "triangles", "vertices")},
        "sealed_geometry": replay["opening"],
        "seal_method": "Duplicate all 25 shared interface vertices on the right. "
                       "Preserve triangles, coordinates and initial field. Natural Neumann on both traces.",
        "refinement_discrepancy_pp": {k.replace("_fraction", "_pp"): 100*v
                                      for k, v in levels["sensitivity"].items()},
        "max_relative_total_mass_drift": {k: replay[k]["max_relative_total_mass_drift"]
                                          for k in ("opened", "sealed")},
    }
    (output / "reference_provenance.json").write_text(json.dumps(source, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("opening-record", "refinement-record", "published-curves", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    export(**vars(parser.parse_args()))
