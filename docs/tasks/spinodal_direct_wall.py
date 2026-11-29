"""Audit full-ball, regional radial, and regional visible IC operators."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from docs.tasks.spinodal_direct_analysis import clearances, project, reconstruction, regions, relative
from docs.tasks.spinodal_direct_solve import graph, read_fields, read_json
from docs.tasks.spinodal_reference_gap_diagnostic import symbol


def continuum(points, holes, spec, delta, angles):
    """Polar quadrature with the exact ray intervals cut by CAD boundaries."""
    theta = 2*np.pi*(np.arange(angles)+.5)/angles
    direction = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    axes, center = np.asarray(spec["geometry"]["axes"]), np.asarray(spec["geometry"]["center"])
    waves = np.asarray(spec["initial"]["waves"])
    kvec = np.pi*waves[:, :2]/axes
    amplitude = spec["initial"]["amplitude"]*waves[:, 2]
    omega = direction @ kvec.T
    nodes, weights = leggauss(12)
    out = {name: [] for name in ("radial", "visible")}
    for start in range(0, len(points), 16):
        query = points[start:start+16]
        scaled = (query-center)/axes
        a = np.sum((direction/axes)**2, axis=1)
        b = scaled @ (direction/axes).T
        c = np.sum(scaled**2, axis=1)[:, None]-1
        outer = np.minimum(delta, (-b+np.sqrt(b*b-a*c))/a)
        visible = outer.copy()
        angle0 = (query-center) @ kvec.T+waves[:, 3]
        phi0 = np.cos(angle0) @ amplitude

        def integrate(low, high):
            half = .5*(high-low)
            radii = half[..., None]*nodes+.5*(high+low)[..., None]
            field = np.cos(angle0[:, None, None, :]+radii[..., None]*omega[None, :, None, :]) @ amplitude
            moment = radii*(1-radii/delta)**2*(phi0[:, None, None]-field)
            return np.sum(half * (moment @ weights), axis=1)*240/(angles*delta**4)

        radial = integrate(np.zeros_like(outer), outer)
        for x, y, radius in holes:
            centered = query-[x, y]
            b = centered @ direction.T
            c = np.sum(centered*centered, axis=1)[:, None]-radius**2
            discriminant = b*b-c
            cut = (b < 0) & (discriminant > 0)
            q = np.sqrt(np.maximum(discriminant, 0.0))
            entry = np.where(cut, -b-q, outer)
            exit_ = np.where(cut, -b+q, outer)
            radial -= integrate(np.minimum(entry, outer), np.minimum(exit_, outer))
            visible = np.minimum(visible, entry)
        out["radial"].append(radial)
        out["visible"].append(integrate(np.zeros_like(visible), visible))
    return {name: np.concatenate(values) for name, values in out.items()}


def examine(args):
    bank = read_json(args.native_bank / "manifest.json")
    spec = bank["specification"]
    src = args.native_bank / bank["conditions"][args.index]["file"]
    old = read_fields(src, ("holes", "points", "volumes"))
    holes, q, volumes = (old[key] for key in ("holes", "points", "volumes"))
    masks = regions(*clearances(q, holes, spec["geometry"]))
    waves = np.asarray(spec["initial"]["waves"])
    kvec = np.pi*waves[:, :2]/spec["geometry"]["axes"]
    k2 = np.sum(kvec*kvec, axis=1)
    amplitude = spec["initial"]["amplitude"]*waves[:, 2]
    center = spec["geometry"]["center"]
    modes = np.cos((q-center) @ kvec.T+waves[:, 3])*amplitude
    local = modes @ k2

    rows = {}
    for setting in args.settings:
        tag, delta = setting.split(":")
        delta = float(delta)
        masks["full_horizon_interior"] = np.minimum(*clearances(q, holes, spec["geometry"])) > delta
        full = modes @ np.array([symbol(k, delta) for k in np.sqrt(k2)])
        coarse, fine = (continuum(q, holes, spec, delta, n) for n in (args.angles//2, args.angles))
        for name in ("radial", "visible"):
            np.testing.assert_allclose(fine[name][masks["full_horizon_interior"]],
                                       full[masks["full_horizon_interior"]], atol=2e-8, rtol=2e-8)
        field_src = args.study / tag / str(args.index) / "fields.npz"
        run = read_json(field_src.with_name("run.json"))
        if run["visibility"] != "visible" or run["delta"] != delta:
            raise ValueError("Expected the visible graph at the stated delta")
        data = read_fields(field_src, ("points", "volumes", "phi"))
        A, _, _ = graph(data["points"], data["volumes"], holes, delta, True)
        action = project((A @ data["phi"][0])[None, :],
                         reconstruction(data["points"], q, holes))[0]
        audit = {}
        for name, mask in masks.items():
            def norm_of_difference(first, second):
                # Norm each difference by the analytic local IC operator on the same set.
                return relative((local+first-second)[None, mask],
                                local[None, mask], volumes[mask])["pooled"]

            audit[name] = dict(
                count=int(mask.sum()),
                finite_horizon_full_ball_vs_local=norm_of_difference(full, local),
                domain_truncation_radial_vs_full=norm_of_difference(fine["radial"], full),
                visibility_visible_vs_radial=norm_of_difference(fine["visible"], fine["radial"]),
                discrete_and_transfer_vs_visible=norm_of_difference(action, fine["visible"]),
                continuum_angular_refinement=norm_of_difference(coarse["visible"], fine["visible"]),
                total_graph_vs_local=norm_of_difference(action, local),
            )
        rows[tag] = dict(delta=delta, field_path=str(field_src), regions=audit)
    return dict(index=args.index, query_source=str(src), n_angles=args.angles,
                radial_gauss_order=12, metric="Relative to analytic local initial operator norm",
                limitations="The initial phase generally has nonzero local normal derivative. These are operator contrasts and their norms are not additive.",
                settings=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--native-bank", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--angles", type=int, required=True)
    parser.add_argument("--settings", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.angles < 128 or args.angles % 2:
        raise ValueError("An even angular count of at least 128 is required")
    with args.output.open("x") as stream:
        stream.write(json.dumps(examine(args), indent=2, allow_nan=False)+"\n")
