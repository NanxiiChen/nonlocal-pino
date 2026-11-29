"""Qualify a volume-weighted Galerkin reduction of the native Spinodal graph."""

import argparse
import json
from pathlib import Path
import time

from ml_collections import ConfigDict
import numpy as np
from scipy import linalg, sparse
from scipy.integrate import solve_ivp

from docs.tasks.spinodal_direct_solve import graph, max_abs, read_fields, read_json
from examples.confined_ch2d.problem import initial_field


def decompose(points, volumes, holes, delta, count):
    """Eigenvectors of the positive graph in the cell-volume inner product."""
    A, _, _ = graph(points, volumes, holes, delta, True)
    return spectral_decomposition(A, volumes, count)


def spectral_decomposition(A, volumes, count):
    """Symmetric volume-similar representation of a conservative graph."""
    n = len(volumes)
    if not 0 < count < n - 1:
        raise ValueError(f"Invalid nonconstant mode count {count} for {n} nodes")
    if sparse.csgraph.connected_components(A, directed=False, return_labels=False) != 1:
        raise ValueError("Projected graph must be connected")
    root = np.sqrt(volumes)
    S = (sparse.diags(root) @ A @ sparse.diags(1 / root)).tocsc()
    if max_abs((S - S.T).data) > 1e-8:
        raise ValueError("Graph must be self-adjoint in the volume inner product")
    eigenvalues, eigenvectors = sparse.linalg.eigsh(
        S, k=count+1, sigma=-1e-2, which="LM", tol=1e-10,
        v0=np.sin(1.13*np.arange(n)) + np.cos(.77*np.arange(n)),
    )
    np.testing.assert_allclose(eigenvalues[0], 0, atol=5e-9, rtol=0)
    np.testing.assert_allclose(np.abs(eigenvectors[:, 0] @ root), np.linalg.norm(root),
                               atol=1e-9, rtol=0)
    if eigenvalues[1] <= 0:
        raise ValueError("Nonconstant graph modes must have positive stiffness")
    return S, eigenvectors[:, 1:]


def basis(volumes, S, modes, phi0):
    """Include the exact initial state and exclude constant-mode evolution.

    With volume-orthonormal columns U and G=U.T V A U, the mixed reduced
    equations are y_t=-M G z and z=U.T V beta*(phi**3-phi)+epsilon**2 G y.
    They dissipate the graph energy restricted to phi=mass_mean+U y.
    """
    root = np.sqrt(volumes)
    unit_constant = root / np.linalg.norm(root)
    mass_mean = float(volumes @ phi0 / volumes.sum())
    centered = root * (phi0 - mass_mean)
    q, _ = np.linalg.qr(modes - unit_constant[:, None]*(unit_constant @ modes))
    remainder = centered - q @ (q.T @ centered)
    if np.linalg.norm(remainder) > 1e-13:
        q, _ = np.linalg.qr(np.column_stack((q, remainder)))
    stiffness = q.T @ (S @ q)
    eigenvalues, rotation = linalg.eigh(stiffness, check_finite=False)
    if np.any(eigenvalues <= 0):
        raise ValueError("Galerkin stiffness must be positive on the zero-mean subspace")
    q = q @ rotation
    U = q / root[:, None]
    y0 = q.T @ centered
    np.testing.assert_allclose(U @ y0 + mass_mean, phi0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(volumes @ U, 0, atol=1e-10, rtol=0)
    return U, eigenvalues, mass_mean, y0


def integrate(U, eigenvalues, mass_mean, y0, volumes, times, physics, max_step, rtol):
    measure = U.T * volumes
    potential = physics["beta"]
    gradient = physics["epsilon"]**2 * eigenvalues
    mobility = physics["mobility"] * eigenvalues

    def rhs(t, y):
        phi = mass_mean + U @ y
        return -mobility * (measure @ (potential * (phi**3-phi)) + gradient*y)

    def jac(t, y):
        phi = mass_mean + U @ y
        derivative = (measure * (potential * (3*phi**2-1))) @ U
        return -mobility[:, None] * (derivative + np.diag(gradient))

    start = time.perf_counter()
    solution = solve_ivp(rhs, (times[0], times[-1]), y0, method="BDF", jac=jac,
                         t_eval=times, max_step=max_step, rtol=rtol, atol=rtol*.01)
    if not solution.success or not np.isfinite(solution.y).all():
        raise ValueError(solution.message)
    phi = mass_mean + solution.y.T @ U.T
    energy = .25*potential*((phi**2-1)**2 @ volumes) + .5*((solution.y**2).T @ gradient)
    return dict(phi=phi, mass=phi@volumes, energy=energy, coefficients=solution.y.T, seconds=time.perf_counter()-start,
                evaluations=solution.nfev, factorizations=solution.nlu)


def run(args):
    record = read_json(args.reference / "run.json")
    if record["visibility"] != "visible":
        raise ValueError("Require the independently solved visible-kernel graph")
    data = read_fields(args.reference / "fields.npz", ("points","volumes","holes","time","phi"))
    spec = record["specification"]
    phi0 = initial_field(data["points"], ConfigDict(spec), xp=np)
    np.testing.assert_allclose(data["phi"][0], phi0, atol=1e-13, rtol=0)
    if not args.counts or len(set(args.counts)) != len(args.counts):
        raise ValueError("Distinct positive mode counts required")
    start = time.perf_counter()
    S, modes = decompose(data["points"], data["volumes"], data["holes"], record["delta"],
                         max(args.counts))
    eigensolve_seconds = time.perf_counter()-start
    print("eigensolve", record["index"], eigensolve_seconds, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for count in args.counts:
        U, lam, mean, y0 = basis(data["volumes"], S, modes[:, :count], phi0)
        out = integrate(U, lam, mean, y0, data["volumes"], data["time"],
                        spec["physical"], args.max_step, args.rtol)
        difference = out["phi"] - data["phi"]
        mass_drift = max_abs(out["mass"] - out["mass"][0])
        energy_up = max(0., float(np.diff(out["energy"]).max()))
        if max(mass_drift, energy_up) > 1e-9:
            raise ValueError(f"Reduced dynamics failed invariants: mass={mass_drift}, energy={energy_up}")
        error = float(np.linalg.norm(difference)/np.linalg.norm(data["phi"]))
        area_error = float(np.sqrt(np.sum(difference**2*data["volumes"])/
                                   np.sum(data["phi"]**2*data["volumes"])))
        rows.append(dict(modes=count, augmented_modes=len(lam), eigenvalue_range=[lam[0],lam[-1]],
                         equal_node_gap=error, area_gap=area_error, mass_drift=mass_drift,
                         energy_increase=energy_up, **{key:out[key] for key in (
                             "seconds","evaluations","factorizations")}))
        np.savez_compressed(args.output / f"modes-{count}.npz", phi=out["phi"], mass=out["mass"],
                            energy=out["energy"], time=data["time"], points=data["points"],
                            volumes=data["volumes"], holes=data["holes"])
        print(rows[-1],flush=True)
    (args.output/"audit.json").write_text(json.dumps(dict(reference=str(args.reference),
        spec=spec, horizon=record["delta"], h=record["h"], index=record["index"],
        max_step=args.max_step, rtol=args.rtol, eigensolve_seconds=eigensolve_seconds,
        comparisons=rows),indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", nargs="+", type=int, required=True)
    parser.add_argument("--max-step", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    run(parser.parse_args())
