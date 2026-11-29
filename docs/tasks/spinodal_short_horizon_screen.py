"""Screen smaller graph horizons on the development meshes with a qualified ROM."""

import argparse
import json
from pathlib import Path
import time

from ml_collections import ConfigDict
import numpy as np

from docs.tasks.spinodal_direct_analysis import clearances, moments, project, reconstruction, regions, relative
from docs.tasks.spinodal_direct_solve import graph, read_fields, read_json
from docs.tasks.spinodal_reduced_nonlocal import basis, decompose, integrate
from examples.confined_ch2d.geometry import _generate, quadrature
from examples.confined_ch2d.problem import initial_field


def run(args):
    original = read_json(args.original / str(args.index) / "run.json")
    spec = original["specification"]
    data = read_fields(args.original / str(args.index) / "fields.npz",
                       ("points", "volumes", "vertices", "cells", "holes", "time"))
    ref = read_fields(args.fem / f"condition_{args.index}.npz",
                      ("points", "volumes", "holes", "time", "phi"))
    for key in ("time", "holes"):
        np.testing.assert_array_equal(data[key], ref[key])
    args.output.mkdir(parents=True, exist_ok=False)
    c = ConfigDict(spec)
    c.geometry.holes = data["holes"].tolist()
    if args.h == original["h"]:
        vertices, cells = data["vertices"], data["cells"]
    else:
        vertices, cells = _generate(c, args.h, args.output / "mesh.msh", arrays=True)
    points, volumes = quadrature(vertices, cells)
    if args.h == original["h"]:
        np.testing.assert_array_equal(points, data["points"])
        np.testing.assert_array_equal(volumes, data["volumes"])
    ref_masks = regions(*clearances(ref["points"], ref["holes"], spec["geometry"]))
    operators = reconstruction(points, ref["points"], data["holes"])
    phi0 = initial_field(points, c, xp=np)
    rows = []
    for delta in args.horizons:
        start = time.perf_counter()
        S, modes = decompose(points, volumes, data["holes"], delta, args.modes)
        U, lam, mean, y0 = basis(volumes, S, modes, phi0)
        out = integrate(U, lam, mean, y0, volumes, data["time"], spec["physical"], .02, 1e-8)
        estimated = project(out["phi"], operators)
        _, pairs, visible = graph(points, volumes, data["holes"], delta, True)
        stats = moments(dict(points=points, volumes=volumes, holes=data["holes"],
                             pairs=pairs, visible=visible), spec, delta, "visible")
        errors = {name: relative(estimated[:, mask], ref["phi"][:, mask], ref["volumes"][mask])["pooled"]
                  for name, mask in ref_masks.items()}
        equal = relative(estimated, ref["phi"], np.ones(len(ref["points"])))["pooled"]
        row = dict(delta=delta, h=args.h, index=args.index, nodes=len(points), modes=args.modes,
                   estimated_equal_node=equal, estimated_areas=errors, graph=stats,
                   elapsed_seconds=time.perf_counter()-start)
        rows.append(row)
        print(json.dumps({**row, "graph":None}), flush=True)
    (args.output/"audit.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--fem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--h", type=float, required=True)
    parser.add_argument("--modes", type=int, required=True)
    parser.add_argument("--horizons", nargs="+", type=float, required=True)
    run(parser.parse_args())
