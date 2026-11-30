"""Compute paired endpoint and first-crossing metrics on the 51 common times."""
import argparse
import csv
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def column(rows, name):
    return np.array([float(row[name]) for row in rows])


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def crossings(geometry, method, observable, time, values):
    rows = []
    for threshold in (0.01, 0.10, 0.50):
        matches = np.flatnonzero((values[:-1] < threshold) & (values[1:] >= threshold))
        row = dict(geometry=geometry, method=method, observable=observable, threshold_pct=threshold,
                   reached=bool(matches.size), t_lower=None, t_upper=None, t_interpolated=None)
        if matches.size:
            i = matches[0]
            t = np.interp(threshold, values[i:i+2], time[i:i+2])
            row.update(t_lower=time[i], t_upper=time[i+1], t_interpolated=t)
        rows.append(row)
    return rows


def summarize(output, reference):
    rows = read_rows(output / "mass_exchange.csv")
    refs = read_rows(reference)
    time = column(refs, "time")
    if len(rows) != 4*51 or len(refs) != 51 or np.any(np.diff(time) <= 0):
        raise ValueError("Expected four complete 51-time trajectories and their common FEM times")
    arrival, endpoints = [], []
    for geometry in ("open", "sealed"):
        fem = column(refs, geometry + "_fem_pct")
        arrival.extend(crossings(geometry, "FEM", "right_mass_pct", time, fem))
        for visibility in ("on", "off"):
            arm = [r for r in rows if (r["geometry"], r["visibility"]) == (geometry, visibility)]
            np.testing.assert_allclose(column(arm, "time"), time, atol=1e-16, rtol=0)
            right = column(arm, "right_mass_pct")
            opening = column(arm, "opening_cumulative_pct")
            solid = column(arm, "solid_cumulative_pct")
            total = column(arm, "total_mass")
            balance = right - right[0] - opening - solid
            np.testing.assert_allclose(balance, 0, atol=1e-10, rtol=0)
            endpoints.append(dict(geometry=geometry, visibility=visibility, time=time[-1],
                                  initial_right_mass_pct=right[0], final_right_mass_pct=right[-1],
                                  opening_net_pct=opening[-1], solid_net_pct=solid[-1],
                                  fem_final_right_mass_pct=fem[-1], final_signed_error_pp=right[-1]-fem[-1],
                                  curve_rmse_pp=np.sqrt(np.trapezoid((right-fem)**2, time)/(time[-1]-time[0])),
                                  max_abs_balance_pp=np.max(np.abs(balance)),
                                  max_abs_relative_total_mass_drift=np.max(np.abs(total-total[0]))/total[0]))
            for name, values in (("right_mass_pct", right), ("opening_cumulative_pct", opening)):
                arrival.extend(crossings(geometry, "visibility_" + visibility, name, time, values))
    write_rows(output / "endpoints.csv", endpoints)
    write_rows(output / "arrivals.csv", arrival)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    summarize(**vars(parser.parse_args()))
