"""Draw a random sample of ceramic phase fields with fitted FEM fronts."""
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
SAMPLE_SEED = 42
REPO = Path(__file__).resolve().parents[1]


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
    """Replay the historical spacing-group selection for its original archive only."""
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


def ranked_source(publication):
    """Resolve the exact main-figure evaluation and fingerprint its weights and published pair."""
    row, = [r for r in load_json(publication)["rows"] if r["example"] == "particle_corrosion2d"]
    gallery = row["gallery"]
    checkpoint = Path(row["checkpoint"])
    source = load_json(REPO/gallery["source_receipt"])
    audit = load_json(Path(source["independent_reload_audit"]))
    pool = load_json(Path(audit["pool_audit"]))
    if (row["n"] != 64 or row["reference"] != "FEM" or row["checkpoint_step"] != 20000
            or source["checkpoint"] != str(checkpoint) or source["checkpoint_step"] != row["checkpoint_step"]
            or source["checkpoint_sha256"] != row["checkpoint_sha256"]
            or sha(checkpoint.read_bytes()) != row["checkpoint_sha256"]
            or audit["checkpoint"] != str(checkpoint) or audit["status"] != "passed"
            or audit["budget"] != 20000 or audit["sample_count"] != 64
            or Path(audit["reference"])/"manifest.json" != Path(source["reference_manifest"])
            or pool["status"] != "passed" or pool["run"] != str(checkpoint.parent)
            or pool["distinct_sampled_geometries"] != 256 or pool["installed_new_geometries"] != 0
            or pool["evaluation_overlap"] != 0):
        raise ValueError("Expected the verified fixed-256 20k checkpoint and its main-figure FEM reference")
    for export in gallery["exports"].values():
        if sha((REPO/export["source"]).read_bytes()) != export["sha256"]:
            raise ValueError("The featured Ceramic figure differs from its publication record")
    if ([s["id"] for s in row["scores"]] != list(range(64))
            or [r["index"] for r in source["records"]] != list(range(64))):
        raise ValueError("The ranked Ceramic cohort must cover all test IDs in order")
    return row, source


def draw(publication, output, font):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import font_manager, pyplot as plt, tri as mtri
    from matplotlib.patches import Polygon
    from scripts.render_electropolish_main_figure import phase_error, scientific_error_label

    # Draw independently of any score or particle spacing.
    display = np.random.default_rng(SAMPLE_SEED).choice(np.arange(64), size=24, replace=False)
    ranked, source = ranked_source(publication)
    reference = Path(source["reference_manifest"])
    study = load_json(reference)
    ids = sorted(r["index"] for r in study["cases"])
    if study["backend"] != "local_p1_lumped_fem" or study["actual_boundary_points"] != 256 or ids != list(range(64)):
        raise ValueError("Expected the 64 original fitted FEM geometries")
    reference_cases = {r["index"]: r for r in study["cases"]}
    scale = study["config"]["nondim"]["L_c"] * 1e6
    np.testing.assert_allclose(scale, 50, rtol=0, atol=1e-12)

    font = font.resolve(strict=True)
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
    if family != "Helvetica" or Path(font_manager.findfont(
            font_manager.FontProperties(family=family), fallback_to_default=False)).resolve() != font:
        raise ValueError(f"Unexpected font selection for {font}")
    phase = source["style"]
    if source["field_channel"] != "phase, index 0" or phase["limits"] != [0, 1]:
        raise ValueError("The featured and companion figures must share the phase convention")
    style = {"font.family": family, "font.size": 6,
             "text.color": "#222222", "axes.edgecolor": "#222222",
             "axes.linewidth": phase["axes_linewidth"], "xtick.color": "#222222", "ytick.color": "#222222",
             "xtick.direction": "in", "ytick.direction": "in",
             "xtick.labelsize": 6, "ytick.labelsize": 6,
             "mathtext.fontset": "dejavusans", "mathtext.fallback": None,
             "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False}
    size = np.array([170., 96.])
    label_style = dict(phase, figure_mm=size.tolist(), font_file=str(font))
    pdf_dpi = 320
    width, height = 23.5, 14.1
    bar_rect = [phase["colorbar_x_mm"], 15., phase["colorbar_width_mm"], 66.]
    norm = mpl.colors.Normalize(*phase["limits"])
    output.mkdir(parents=True, exist_ok=True)
    panels = []
    with mpl.rc_context(style):
        fig = plt.figure(figsize=size/25.4)
        for row,group in enumerate(display.reshape(4, 6).tolist()):
            bottom = 5.7 + (3-row)*23.5
            for col,test_id in enumerate(group):
                case = reference_cases[test_id]
                pair = source["records"][test_id]
                ref_path, pred_path = Path(pair["reference"]), Path(pair["prediction"])
                if (ref_path != reference.parent/case["file"] or
                        pred_path != Path(ranked["checkpoint"]).parent/f"prediction_{test_id:03d}.npz"):
                    raise ValueError(f"Main field source mismatch for ID {test_id}")
                with np.load(ref_path, allow_pickle=False) as truth, np.load(pred_path, allow_pickle=False) as pred:
                    xy, triangles = truth["points"], truth["triangles"]
                    np.testing.assert_array_equal(pred["points"], xy)
                    np.testing.assert_array_equal(pred["times"], truth["times"])
                    np.testing.assert_allclose(truth["physical_time"], np.arange(11)*35, rtol=0, atol=1e-12)
                    local = truth["fields"][-1,:,0]
                    predicted = pred["prediction"][-1,:,0]
                error = phase_error(predicted, local)
                np.testing.assert_allclose(error["relative_l2"],
                                           [pair["terminal_error"], ranked["scores"][test_id]["terminal"]],
                                           rtol=0, atol=1e-14)
                if error["spatial_nodes"] != len(xy):
                    raise ValueError(f"Missing phase samples on ID {test_id}")
                np.testing.assert_allclose([xy[:,0].min(), xy[:,0].max(), xy[:,1].min(), xy[:,1].max()],
                                           [0,1,0,.6], rtol=0, atol=1e-12)
                walls = fitted_polygons(case, xy, triangles)
                tri = mtri.Triangulation(xy[:,0]*scale, xy[:,1]*scale, triangles)
                left = 3 + col*(width+2)
                rect = [left, bottom, width, height]
                ax = fig.add_axes(np.array(rect)/np.tile(size, 2))
                if predicted.min() < norm.vmin or predicted.max() > norm.vmax:
                    raise ValueError(f"Prediction outside the shared phase range on ID {test_id}")
                image = ax.tripcolor(tri, predicted, shading="gouraud", cmap=phase["cmap"],
                                     norm=norm, rasterized=True)
                pieces = {}
                for name, field in (("Nonlocal PINO", predicted), ("Local FEM", local)):
                    if not np.isfinite(field).all() or not field.min() < .5 < field.max():
                        raise ValueError(f"Missing {name} front for ID {test_id}")
                    contour = ax.tricontour(tri, field, levels=[.5], colors=phase["contour_color"],
                                            linewidths=phase["contour_linewidth"],
                                            linestyles=phase["contour_linestyle"])
                    if name == "Nonlocal PINO":
                        # Retain both contour lengths in the receipt. Color shows the prediction.
                        contour.remove()
                    segments = contour.allsegs[0]
                    lengths = [float(np.linalg.norm(np.diff(seg,axis=0),axis=1).sum()) for seg in segments]
                    if not lengths or min(lengths) <= 0:
                        raise ValueError(f"Empty {name} contour on ID {test_id}")
                    pieces[name] = dict(components=len(lengths), total_length_um=sum(lengths))
                for polygon in walls:
                    ax.add_patch(Polygon(polygon*scale, closed=True, facecolor=phase["hole_color"],
                                         edgecolor=phase["hole_edge_color"], lw=phase["hole_linewidth"], zorder=4))
                ax.set(xlim=(0,50), ylim=(30,0), aspect="equal", xticks=[], yticks=[])
                sample = len(panels)+1
                ax.set_title(f"Sample {sample}", fontsize=6, pad=2.5)
                label = scientific_error_label(fig, left+width/2, bottom-2.8, error["relative_l2"], label_style)
                if label["width_mm"] > width:
                    raise ValueError(f"Error label wider than panel for ID {test_id}")
                panels.append(dict(display_sample=sample, test_id=test_id, reference=str(ref_path),
                                   prediction=str(pred_path), particle_count=len(walls),
                                   reference_sha256=sha(ref_path.read_bytes()), prediction_sha256=sha(pred_path.read_bytes()),
                                   phase_relative_l2=error["relative_l2"], error_formula=label["latex"],
                                   nodes=len(xy), triangles=len(triangles), fronts=pieces))
        bar = fig.colorbar(image, cax=fig.add_axes(np.array(bar_rect)/np.tile(size, 2)), ticks=[0,.5,1])
        bar.ax.set_title("φ", fontsize=7, pad=phase["colorbar_label_pad_pt"])
        bar.ax.tick_params(width=phase["axes_linewidth"], length=2, pad=2)
        bar.solids.set_rasterized(True)
        stem = output/"ceramic_fronts24"
        fig.savefig(stem.with_suffix(".pdf"), dpi=pdf_dpi, metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(stem.with_suffix(".png"), dpi=phase["png_dpi"], pil_kwargs={"optimize":True})
        plt.close(fig)
    with (output/"front_samples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["display_sample", "test_id", "phase_relative_l2"],
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(panels)
    caption = ("Color shows the phase at 350 s from the featured 20k Nonlocal PINO trained on 256 fixed "
               "geometries. Figures 1 and 3 use the original three-model comparison. Dashed lines trace the local FEM "
               "φ = 0.5 contour. Beige regions mark the six inert particles. Each panel spans 50 × 30 µm "
               "with depth increasing downward. We drew 24 of the 64 test geometries uniformly at random "
               "without replacement. Sample numbers follow the draw order. Each relative L² error compares "
               "the phase fields at 350 s with equal weight on all fitted nodes.")
    record = dict(caption=caption, figure_size_mm=size.tolist(), font=str(font),
                  math_italic_font_file=phase["math_italic_font_file"],
                  numpy=np.__version__, matplotlib=mpl.__version__, checkpoint=ranked["checkpoint"],
                  checkpoint_sha256=ranked["checkpoint_sha256"], publication=str(publication.resolve()),
                  main_receipt=ranked["gallery"]["source_receipt"], training_library_size=256,
                  geometry_source=str(reference), front_level=.5, time_seconds=350,
                  triangulation="Gouraud phase colors and linear FEM contours on fitted reference triangles",
                  sampling="numpy.random.default_rng(seed).choice(np.arange(64), size=24, replace=False)",
                  sampling_seed=SAMPLE_SEED, pdf_dpi=pdf_dpi, png_dpi=phase["png_dpi"],
                  sample_map="front_samples.csv", cmap=phase["cmap"], limits=phase["limits"],
                  reference_color=phase["contour_color"], particle_color=phase["hole_color"],
                  colorbar_mm=bar_rect, seed=source["runtime_seed"], config=source["config"],
                  checkpoint_step=ranked["checkpoint_step"], panels=panels)
    (output/"front_figure.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="command", required=True)
    select = ops.add_parser("freeze", help="Replay the archived spacing groups, independent of draw")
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
