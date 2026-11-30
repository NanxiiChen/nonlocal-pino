"""Freeze a geometry-only ceramic test selection and draw matched terminal fronts."""
import argparse
import csv
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from examples.particle_corrosion2d.geometry import boundary


PICKS = [0, 3, 6, 9, 12, 15]


def load_json(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def polygons(case):
    theta = np.arange(256) * (2*np.pi/256)
    particles = case["geometry"]["particles"]
    if len(particles) != 6 or case["mesh"]["boundary_points"] != len(theta):
        raise ValueError("Expected six fitted 256-sided particles")
    return [boundary(particle, theta)[0] for particle in particles]


def fitted_polygons(case, xy, triangles):
    """Recover the six hole cycles and verify every segment is a boundary edge."""
    tree = cKDTree(xy)
    n = len(xy)
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    keys = edges.min(axis=1) * n + edges.max(axis=1)
    unique, multiplicity = np.unique(keys, return_counts=True)
    exterior = unique[multiplicity == 1]
    fitted = []
    for polygon in polygons(case):
        distance, indices = tree.query(polygon)
        next_index = np.roll(indices, -1)
        cycle = np.minimum(indices, next_index)*n + np.maximum(indices, next_index)
        if (distance.max() > 1e-12 or len(np.unique(indices)) != len(polygon)
                or not np.isin(cycle, exterior).all()):
            raise ValueError(f"Unmatched fitted wall on ID {case['index']}")
        fitted.append(xy[indices])
    return fitted


def point_segment_distance(vertices, ends, nearest_vertex, bound):
    edges = np.roll(ends, -1, axis=0) - ends
    length2 = np.einsum("ij,ij->i", edges, edges)
    # Every point on a segment lies within half its length of an endpoint.
    # A vertex of the opposite polygon farther away cannot improve the bound.
    active = vertices[nearest_vertex <= bound + np.sqrt(length2.max())/2 + 1e-14]
    if not len(active):
        return bound
    disp = active[:, None, :] - ends
    t = np.clip(np.einsum("ijk,jk->ij", disp, edges)/length2, 0, 1)
    return np.linalg.norm(disp - t[..., None]*edges, axis=2).min()


def polygon_gap(first, second):
    dist_a = cKDTree(second).query(first)[0]
    dist_b = cKDTree(first).query(second)[0]
    upper = dist_a.min()
    max_chords = [np.linalg.norm(np.roll(p,-1,axis=0)-p, axis=1).max() for p in (first, second)]
    if upper <= sum(max_chords)/2:
        raise ValueError("Cannot certify disjoint boundaries by the vertex-distance bound")
    return min(point_segment_distance(first, second, dist_a, upper),
               point_segment_distance(second, first, dist_b, upper))


def immutable(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing selection differs from geometry-only replay: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def freeze(path, output):
    data = load_json(path)
    cases = sorted(data["cases"], key=lambda c: c["index"])
    if data["actual_boundary_points"] != 256 or [c["index"] for c in cases] != list(range(64)):
        raise ValueError("Expected the 64 original fitted FEM geometries")
    scale = data["config"]["nondim"]["L_c"] * 1e6
    np.testing.assert_allclose(scale, 50, atol=1e-12, rtol=0)
    entries, boundary_hashes = [], []
    for case in cases:
        # Only these geometry arrays are decompressed. No concentration, phase,
        # prediction, per-case error or solver quality is used in this command.
        with np.load(path.parent / case["file"], allow_pickle=False) as ref:
            walls = fitted_polygons(case, ref["points"], ref["triangles"])
        pairs = list(combinations(range(6), 2))
        gaps = [scale*polygon_gap(walls[a], walls[b]) for a,b in pairs]
        nearest = int(np.argmin(gaps))
        entries.append(dict(test_id=case["index"], min_surface_gap_um=gaps[nearest],
                            first_particle_0based=pairs[nearest][0],
                            second_particle_0based=pairs[nearest][1]))
        boundary_hashes.append(dict(test_id=case["index"], file=case["file"],
                                    boundary_sha256=sha(np.stack(walls).astype("<f8").tobytes())))
    entries.sort(key=lambda r: (r["min_surface_gap_um"], r["test_id"]))
    for rank, row in enumerate(entries):
        row.update(gap_rank_1based=rank+1, stratum=1+rank//16)
    display = []
    for s in range(4):
        block = sorted(entries[16*s:16*(s+1)], key=lambda r: r["test_id"])
        for rank,row in enumerate(block):
            row.update(id_rank_within_stratum_1based=rank+1, selected=int(rank in PICKS))
        display.append([block[pos]["test_id"] for pos in PICKS])
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(entries[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(entries, key=lambda r: r["test_id"]))
    csv_bytes = buf.getvalue().encode()
    receipt = dict(geometry_source=str(path.resolve()), fem_mesh_inputs="points and triangles only",
                   basis="Smallest Euclidean separation of two of the six disjoint fitted 256-edge"
                         " particle boundaries. Bidirectional vertex-to-segment minimum, physical micrometres.",
                   strata="Ascending (minimum gap, integer test ID), 16 IDs per stratum.",
                   selection="Ascending integer ID in each stratum, choose the stated zero-based ranks.",
                   zero_based_picks=PICKS, ids_by_figure_row=display, vertices_per_particle=256,
                   physical_length_scale_um=scale, geometry_records=boundary_hashes,
                   selection_csv_sha256=sha(csv_bytes))
    output.mkdir(parents=True, exist_ok=True)
    immutable(output/"front_selection.csv", csv_bytes)
    immutable(output/"front_selection.json", (json.dumps(receipt, indent=2)+"\n").encode())
    return display


def draw(publication, output, font):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import font_manager, pyplot as plt, tri as mtri
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon

    selection = load_json(output/"front_selection.json")
    if sha((output/"front_selection.csv").read_bytes()) != selection["selection_csv_sha256"]:
        raise ValueError("Geometry selection has changed")
    phase_study = load_json(publication)
    original = load_json(Path(phase_study["source_selection"]))
    reference = Path(original["reference"]["manifest"])
    if str(reference.resolve()) != selection["geometry_source"]:
        raise ValueError("Selection and evaluated cohort differ")
    reference_cases = {r["index"]: r for r in load_json(reference)["cases"]}
    arms = [a for a in phase_study["arms"] if a["key"] == "nonlocal_replay"]
    if len(arms) != 1 or phase_study["checkpoint_step"] != 20000:
        raise ValueError("Expected one original final-20k Nonlocal arm")
    arm = arms[0]
    evaluation = Path(arm["evaluation"])
    endpoint = load_json(evaluation)
    if (Path(endpoint["run"])/endpoint["checkpoint"] != Path(arm["checkpoint"])
            or endpoint["steps"] != 20000 or Path(endpoint["reference"]) != reference.parent
            or sorted(row["index"] for row in endpoint["records"]) != list(range(64))):
        raise ValueError("Nonlocal endpoint does not match the requested checkpoint or test set")
    if freeze(reference, output) != selection["ids_by_figure_row"]:
        raise ValueError("Recorded selection failed independent geometry-only replay")

    font = font.resolve(strict=True)
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
    if family != "Helvetica" or Path(font_manager.findfont(
            font_manager.FontProperties(family=family), fallback_to_default=False)).resolve() != font:
        raise ValueError(f"Unexpected font selection for {font}")
    style = {"font.family": family, "font.size": 6, "legend.fontsize": 6,
             "text.color": "#222222", "axes.edgecolor": "#595959",
             "axes.linewidth": .4, "xtick.color": "#222222", "ytick.color": "#222222",
             "xtick.direction": "in", "ytick.direction": "in",
             "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
             "mathtext.fontset": "dejavusans", "mathtext.fallback": None,
             "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False}
    colors = {"Nonlocal PINO": "#E64B35", "Local FEM": "#333333", "Particle": "#DADADA"}
    # The dark short dash-dot line leaves the underlying Nonlocal front visible
    # where both contours track the same interface.
    fem_line = (0, (3.4, 1.7, 0.7, 1.7))
    size = np.array([170., 98.])
    scale = selection["physical_length_scale_um"]
    panels = []
    with mpl.rc_context(style):
        fig = plt.figure(figsize=size/25.4)
        fig.text(13/size[0], .962, "Front at 350 s", fontsize=7, va="center")
        legend = [Line2D([0],[0],color=colors["Nonlocal PINO"],lw=.95,label="Nonlocal PINO"),
                  Line2D([0],[0],color=colors["Local FEM"],lw=.74,ls=fem_line,label="Local FEM"),
                  Patch(facecolor=colors["Particle"],edgecolor="#999999",lw=.35,label="Ceramic particle")]
        fig.legend(handles=legend, loc="center", bbox_to_anchor=(.62,.962), frameon=False,
                   ncol=3, handlelength=2.7, columnspacing=2)
        fig.text(.018,.50,"Depth (µm)", rotation=90, ha="center", va="center", fontsize=7)
        fig.text(.53,.020,"x (µm)", ha="center", va="center", fontsize=7)
        for row,group in enumerate(selection["ids_by_figure_row"]):
            top = 84.8 - row*19.8
            fig.text(6.2/size[0],(top+1.15)/size[1],f"Q{row+1}", fontsize=6,
                     ha="left", va="bottom")
            for col,test_id in enumerate(group):
                case = reference_cases[test_id]
                ref_path = reference.parent/case["file"]
                pred_path = evaluation.parent/f"prediction_{test_id:03d}.npz"
                with np.load(ref_path, allow_pickle=False) as truth, np.load(pred_path, allow_pickle=False) as pred:
                    xy, triangles = truth["points"], truth["triangles"]
                    np.testing.assert_array_equal(pred["points"], xy)
                    np.testing.assert_array_equal(pred["times"], truth["times"])
                    np.testing.assert_allclose(truth["physical_time"], np.arange(11)*35, rtol=0, atol=1e-12)
                    local = truth["fields"][-1,:,0]
                    predicted = pred["prediction"][-1,:,0]
                np.testing.assert_allclose([xy[:,0].min(), xy[:,0].max(), xy[:,1].min(), xy[:,1].max()],
                                           [0,1,0,.6], rtol=0, atol=1e-12)
                walls = fitted_polygons(case, xy, triangles)
                tri = mtri.Triangulation(xy[:,0]*scale, xy[:,1]*scale, triangles)
                left = 13 + col*26
                ax = fig.add_axes([left/size[0], (top-14.4)/size[1], 24/size[0], 14.4/size[1]])
                for polygon in walls:
                    ax.add_patch(Polygon(polygon*scale, closed=True, facecolor=colors["Particle"],
                                         edgecolor="#999999", lw=.28))
                pieces = {}
                for name, field, line, width in (("Nonlocal PINO", predicted, "-", .83),
                                                  ("Local FEM", local, fem_line, .58)):
                    if not np.isfinite(field).all() or not field.min() < .5 < field.max():
                        raise ValueError(f"Missing {name} front for ID {test_id}")
                    contour = ax.tricontour(tri, field, levels=[.5], colors=[colors[name]],
                                            linewidths=[width], linestyles=[line])
                    segments = contour.allsegs[0]
                    lengths = [float(np.linalg.norm(np.diff(seg,axis=0),axis=1).sum()) for seg in segments]
                    if not lengths or min(lengths) <= 0:
                        raise ValueError(f"Empty {name} contour on ID {test_id}")
                    pieces[name] = dict(components=len(lengths), total_length_um=sum(lengths))
                ax.set(xlim=(0,50), ylim=(30,0), aspect="equal",
                       xticks=[0,25,50], yticks=[0,15,30])
                ax.tick_params(length=1.8, width=.4, pad=1.55, bottom=row==3, left=col==0,
                               labelbottom=row==3, labelleft=col==0)
                if row == 3:
                    ticks = ax.get_xticklabels()
                    ticks[0].set_ha("left")
                    ticks[-1].set_ha("right")
                fig.text(left/size[0],(top+1.15)/size[1],f"ID {test_id:03d}", fontsize=6,
                         ha="left", va="bottom")
                panels.append(dict(test_id=test_id, stratum=row+1, reference=str(ref_path),
                                   prediction=str(pred_path), particle_count=len(walls),
                                   nodes=len(xy), triangles=len(triangles), fronts=pieces))
        stem = output/"ceramic_fronts24"
        fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(stem.with_suffix(".png"), dpi=300, pil_kwargs={"optimize":True})
        plt.close(fig)
    caption = ("Terminal corrosion fronts at 350 s on 24 of 64 independent local FEM test geometries. "
               "Gray polygons show the six fitted ceramic particles. The solid Nonlocal PINO and "
               "dash-dot local FEM curves are the phase-field 0.5 contours on the common triangular mesh. "
               "Rows Q1–Q4 are strata of 16 geometries ordered by increasing minimum particle surface gap. "
               "Within each stratum, the 1st, 4th, 7th, 10th, 13th and 16th IDs in numerical order "
               "were fixed before loading predictions. Each panel spans 50 by 30 µm, with depth increasing downward.")
    record = dict(caption=caption, figure_size_mm=size.tolist(), font=str(font),
                  numpy=np.__version__, matplotlib=mpl.__version__, checkpoint=arm["checkpoint"],
                  selection_receipt="front_selection.json", front_level=.5, time_seconds=350,
                  triangulation="Piecewise-linear isolines on fitted reference triangles",
                  method_colors=colors, panels=panels)
    (output/"front_figure.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="command", required=True)
    select = ops.add_parser("freeze")
    select.add_argument("--reference-manifest", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    plot = ops.add_parser("draw")
    plot.add_argument("--publication", type=Path, required=True)
    plot.add_argument("--output", type=Path, required=True)
    plot.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        print(freeze(args.reference_manifest, args.output))
    else:
        draw(args.publication, args.output, args.font)
