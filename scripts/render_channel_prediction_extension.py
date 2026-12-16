"""Predict and plot the frozen 24-case channel extension at the FEM-selected time."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from ml_collections import ConfigDict

from examples.channel_nsch2d.geometry import validate_parameters
from examples.channel_nsch2d.problem import boundary, initial_field, quadrature, walls


ROOT = Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "assets/pino-case-coverage"
STEM = "channel-midpass24-predictions"
COMPANION_MM = (170, 107)


def read(path):
    return json.loads(Path(path).read_text())


def encoder_data(a, c):
    a = validate_parameters(a, c)
    points, volume = quadrature(a, c, c.sample.Nx, c.sample.Ny)
    bc, bw = boundary(a, c)
    return dict(amplitudes=a, boundary=bc, boundary_weights=bw,
                domain=np.column_stack((points, initial_field(points, c, xp=np))),
                domain_weights=volume)


def query(a, c):
    x, eta = np.meshgrid((np.arange(96) + .5) * c.geometry.length / 96,
                         (np.arange(40) + .5) / 40, indexing="ij")
    bottom, top = walls(x, a, c, xp=np)
    return np.stack((x, bottom + eta * (top - bottom)), axis=-1).reshape(-1, 2)


def infer(archive):
    start = perf_counter()
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from examples.channel_nsch2d.network import build_network, encode, fields

    plan_path = COVERAGE / "channel-test-extension.json"
    plan = read(plan_path)
    spec = read(ROOT / "artifacts/channel_main_figure_icefire_r.json")
    c = ConfigDict(read(plan["config"]))
    candidates = plan["new_geometries"]
    ids = np.array([r["draw_id"] for r in candidates])
    np.testing.assert_array_equal(ids, np.arange(3, 27))
    coeff = np.array([r["coefficients"] for r in candidates], dtype=float)
    if len(np.unique(coeff.astype("float32"), axis=0)) != len(ids):
        raise ValueError("Duplicated candidate geometries in training precision")
    if (c.train.compute_dtype != "float32" or "boundary_sampling" in c or
            spec["checkpoint"] != plan["checkpoint"] or spec["checkpoint_step"] != 20000):
        raise ValueError("Expected the original 20k float32 channel model and its boundary quadrature")
    with (COVERAGE / "channel-centroids.csv").open() as f:
        selected = [r for r in csv.DictReader(f) if int(r["selected"])]
    if [int(r["geometry_id"]) for r in selected] != [0, 1, 2] or {float(r["model_time"]) for r in selected} != {4}:
        raise ValueError("The three FEM trajectories must select the common t = 4 frame")

    with np.load(Path(plan["checkpoint"]).parent / "known_inputs.npz") as bank:
        verification = encoder_data(bank["amplitudes"][0], c)
        for key, value in verification.items():
            np.testing.assert_array_equal(value, bank[key][0])
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", c.train.matmul_precision)
    if jax.default_backend() != "cpu":
        raise ValueError("Set JAX_PLATFORMS=cpu for this CPU replay")
    key, _ = jax.random.split(jax.random.PRNGKey(c.train.seed))
    model = eqx.tree_deserialise_leaves(plan["checkpoint"], build_network(c, key))
    predict = eqx.filter_jit(lambda net, data, x, ts:
        fields(net, encode(net, data), x, ts, data["amplitudes"], c)[..., 0])
    time_vector = jnp.asarray([4.0], dtype=jnp.float32)

    def phase(a):
        xy = query(a, c)
        inputs = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in encoder_data(a, c).items()}
        result = np.asarray(predict(model, inputs, jnp.asarray(xy, dtype=jnp.float32), time_vector))[0]
        if result.shape != (3840,) or not np.isfinite(result).all() or not result.min() < 0 < result.max():
            raise ValueError("Bad phase array or missing droplet")
        return xy, result

    historic = read(plan["original_manifest"])
    checks = []
    for row in historic["cases"]:
        i, a = row["index"], np.array(row["amplitudes"])
        xy, estimate = phase(a)
        with np.load(spec["records"][i + 1]["prediction"]) as old:
            np.testing.assert_array_equal(a, old["amplitudes"])
            np.testing.assert_allclose(xy, old["points"], rtol=0, atol=1e-13)
            np.testing.assert_array_equal(old["time"], np.arange(13) / 2)
            target = old["fields"][8, :, 0]
        max_diff = float(np.max(abs(estimate - target)))
        rel = float(np.linalg.norm(estimate - target) / np.linalg.norm(target))
        if max_diff > 1e-4 or rel > 2e-5:
            raise ValueError(f"Historical GPU-to-CPU phase replay failed at ID {i}: {max_diff=}, {rel=}")
        checks.append(dict(id=i, maximum_phase_difference=max_diff, relative_phase_difference=rel))
    elapsed_old = perf_counter() - start
    print(f"Replayed three original geometries in {elapsed_old:.2f}s: {checks}", flush=True)
    xy, estimates = [], []
    for a in coeff:
        pos, values = phase(a)
        xy.append(pos)
        estimates.append(values)
    elapsed_new = perf_counter() - start - elapsed_old
    receipt = dict(scope="Frozen prediction only on 24 new spline-wall geometries; no new FEM",
                   checkpoint=plan["checkpoint"], checkpoint_sha256=hashlib.sha256(Path(plan["checkpoint"]).read_bytes()).hexdigest(),
                   config=plan["config"], plan=str(plan_path.relative_to(ROOT)),
                   plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                   time_selection="assets/pino-case-coverage/channel-centroids.csv", model_time=4,
                   original_all_three_replay=checks,
                   checked_encoder_inputs_against_original_bank=list(verification),
                   points_per_case=3840, grid=[96, 40], jax_version=jax.__version__, backend=jax.default_backend(),
                   construction_and_three_case_replay_seconds=elapsed_old, new24_predictions_seconds=elapsed_new)
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(".partial.npz")
    np.savez_compressed(partial, ids=ids, amplitudes=coeff, points=np.stack(xy), phase=np.stack(estimates),
                        model_time=4.0, receipt=json.dumps(receipt, allow_nan=False))
    partial.replace(archive)
    print(f"Saved all 24 new predictions in {elapsed_new:.2f}s at {archive}", flush=True)


def load_predictions(archive):
    spec = read(ROOT / "artifacts/channel_main_figure_icefire_r.json")
    c = ConfigDict(read(spec["config"]))
    plan = read(COVERAGE / "channel-test-extension.json")
    with np.load(archive, allow_pickle=False) as data:
        ids, amplitudes, coords, values = (data[k] for k in ("ids", "amplitudes", "points", "phase"))
        time, receipt = float(data["model_time"]), json.loads(str(data["receipt"]))
    np.testing.assert_array_equal(ids, [r["draw_id"] for r in plan["new_geometries"]])
    np.testing.assert_array_equal(amplitudes, [r["coefficients"] for r in plan["new_geometries"]])
    if (ids.tolist() != list(range(3, 27)) or coords.shape != (24, 3840, 2)
            or values.shape != (24, 3840) or not np.isfinite(values).all()
            or values.min() < spec["style"]["limits"][0] or values.max() > spec["style"]["limits"][1] or time != 4
            or receipt["checkpoint"] != spec["checkpoint"]):
        raise ValueError("Unexpected frozen array, geometry selection, phase scale or time")
    return spec, c, ids, amplitudes, coords, values, time, receipt


def draw_grid(output, stem, spec, c, ids, amplitudes, coords, values, time, *, labels=None, fem_phases=None,
              panel_errors=None):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt, patheffects
    from matplotlib.colors import ListedColormap, Normalize
    from docs.tasks.ceramic_fem_comparison_figures import style
    from scripts.render_electropolish_main_figure import scientific_error_label
    from scripts.render_channel_terminal_gallery import centroid_history

    settings = spec["style"]
    colors = read(ROOT / settings["cmap_file"])
    if settings["cmap"] != colors["name"] + "_r" or settings["limits"] != [-1.2, 1.2]:
        raise ValueError("Expected the same icefire phase scale as the paired gallery")
    cmap = ListedColormap(colors["colors"][::-1])
    norm = Normalize(*settings["limits"])
    ranked_style = panel_errors is not None
    if ranked_style:
        if fem_phases is None or labels is None or len(ids) != 24 or len(panel_errors) != len(ids):
            raise ValueError("The ranked companion requires 24 labelled channels and FEM references")
        ww, hh = COMPANION_MM
        pw, col_step, row_step, first_bottom = 35.6, 38.1, 17.4, 92.5
        error_style = {**settings, "figure_mm": COMPANION_MM}
    else:
        ww, hh = 170., 105.
        pw, col_step, row_step, first_bottom = 39., 41.3, 15.65, 91.5
    ph = pw * c.geometry.height / c.geometry.length
    rows, contours, wall_fills = [], [], []
    if labels is None:
        labels = [f"ID {i:02d}" for i in ids]
    with mpl.rc_context(style()):
        fig = plt.figure(figsize=(ww / 25.4, hh / 25.4))
        for index, (i, a, node, phase, label) in enumerate(zip(ids, amplitudes, coords, values, labels, strict=True)):
            np.testing.assert_array_equal(node, query(a, c))
            row, col = divmod(index, 4)
            left, bottom = 3.5 + col_step * col, first_bottom - row_step * row
            x, y = node.reshape(96, 40, 2).transpose(2, 0, 1)
            phase = phase.reshape(96, 40)
            px = np.r_[0, x[:, 0], c.geometry.length]
            low, high = walls(px, a, c, xp=np)
            eta = np.r_[0, (np.arange(40) + .5) / 40, 1]
            mesh_y = low[:, None] + (high - low)[:, None] * eta
            mesh_x = np.broadcast_to(px[:, None], mesh_y.shape)
            np.testing.assert_allclose(mesh_y[1:-1, 1:-1], y, rtol=0, atol=1e-13)
            area = (c.geometry.length / 96) * (high[1:-1] - low[1:-1])[:, None] / 40
            obs = centroid_history(x, y, phase[None], area)
            rows.append(dict(draw_id=i, model_time=time, normalized_time=time / c.physical.terminal_time,
                             spatial_points=3840, predicted_phase_min=phase.min(), predicted_phase_max=phase.max(),
                             predicted_centroid_x=obs["x"][0], predicted_centroid_y=obs["y"][0],
                             predicted_droplet_area=obs["area"][0]))
            ax = fig.add_axes([left / ww, bottom / hh, pw / ww, ph / hh])
            field = ax.pcolormesh(mesh_x, mesh_y, np.pad(phase, 1, mode="edge"), cmap=cmap,
                                  norm=norm, shading="gouraud", rasterized=True)
            line_phase = phase if fem_phases is None else fem_phases[index].reshape(96, 40)
            if ranked_style:
                front = ax.contour(x, y, line_phase, levels=[0], colors=settings["contour_color"],
                                   linewidths=settings["contour_linewidth"], linestyles=settings["contour_linestyle"])
            else:
                front = ax.contour(x, y, line_phase, levels=[0], colors="white", linewidths=.44)
                if fem_phases is not None:
                    front.set_path_effects([patheffects.withStroke(linewidth=.85, foreground="#353535")])
            segments = [segment.copy() for segment in front.allsegs[0] if len(segment) > 2]
            if not segments or any(not np.isfinite(segment).all() for segment in segments):
                raise ValueError(f"Invalid zero-phase interface for draw {i}")
            contours.append(segments)
            wall_x = np.linspace(0, c.geometry.length, spec["wall_plot_points"])
            lower, upper = walls(wall_x, a, c, xp=np)
            for boundary, limit in ((lower, 0), (upper, c.geometry.height)):
                wall_fills.append(ax.fill_between(wall_x, boundary, limit,
                                                  color=settings["wall_color"], lw=0, zorder=3))
                ax.plot(wall_x, boundary, color=settings["wall_edge_color"], lw=.35, zorder=4)
            ax.set(xlim=(0, c.geometry.length), ylim=(0, c.geometry.height),
                   aspect="equal", xticks=[], yticks=[])
            if ranked_style:
                ax.set_title(label, fontsize=6, pad=2.5)
                error_label = scientific_error_label(fig, left + pw / 2, bottom - settings["error_gap_mm"],
                                                     panel_errors[index], error_style)
                if error_label["width_mm"] > pw:
                    raise ValueError(f"Phase error label overflows for draw {i}")
            else:
                fig.text(left / ww, (bottom + ph + .55) / hh, label, va="bottom", fontsize=6)
        if ranked_style:
            bar_height = 80
            cax = fig.add_axes([settings["colorbar_x_mm"] / ww, (hh - bar_height) / (2 * hh),
                                settings["colorbar_width_mm"] / ww, bar_height / hh])
            bar = fig.colorbar(field, cax=cax, ticks=settings["colorbar_ticks"])
            bar.ax.set_title("φ", fontsize=7, pad=settings["colorbar_label_pad_pt"])
            bar.ax.tick_params(length=2, pad=2)
        else:
            bar = fig.colorbar(field, cax=fig.add_axes([74 / ww, 6.7 / hh, 30 / ww, 1.6 / hh]),
                               orientation="horizontal", ticks=[-1.2, 0, 1.2])
            bar.ax.tick_params(length=2, pad=1.5)
            fig.text(71 / ww, 7.5 / hh, "Predicted phase", va="center", ha="right", fontsize=6)
            fig.text(108 / ww, 7.5 / hh, "t = 4", va="center", ha="left", fontsize=6)
        if fem_phases is not None and not ranked_style:
            sample = mpl.lines.Line2D([125 / ww, 131 / ww], [7.5 / hh] * 2, color="white",
                                      lw=.44, transform=fig.transFigure)
            sample.set_path_effects([patheffects.withStroke(linewidth=.85, foreground="#353535")])
            fig.add_artist(sample)
            fig.text(132.2 / ww, 7.5 / hh, "FEM interface", va="center", fontsize=6)
        fig.savefig(output / f"{stem}.png", dpi=300)
        # A straight wall needs just its endpoints in the vector PDF. Keep every
        # turn, every curved segment and the original 450-dpi phase/color layers.
        for fill in wall_fills:
            path, = fill.get_paths()
            vertices = path.vertices[:-1]  # set_verts closes the ring again.
            x, y = vertices.T
            straight = ((y[:-2] == y[1:-1]) & (y[1:-1] == y[2:])
                        & ((x[1:-1] - x[:-2]) * (x[2:] - x[1:-1]) > 0))
            fill.set_verts([vertices[np.r_[True, ~straight, True]]])
        fig.savefig(output / f"{stem}.pdf", dpi=450, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
    return rows, contours


def render(archive, output):
    from scripts.render_channel_terminal_gallery import write_rows

    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    spec, c, ids, amplitudes, coords, values, time, receipt = load_predictions(archive)
    rows, _ = draw_grid(output, STEM, spec, c, ids, amplitudes, coords, values, time)
    write_rows(output / f"{STEM}.csv", rows)
    receipt.update(archive=str(archive.resolve()), archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                   shown_ids=ids.tolist(), field="predicted phase with each prediction's own zero contour",
                   phase_limits=spec["style"]["limits"], font=spec["style"]["font_file"],
                   figure_mm=[170, 105], plot_and_validation_seconds=perf_counter() - start)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predict", action="store_true", help="Recompute fields from the frozen checkpoint on CPU")
    args = parser.parse_args()
    begin = perf_counter()
    if args.predict:
        infer(args.archive)
    receipt = render(args.archive, args.output)
    if args.predict:
        receipt["inference_and_figure_wall_seconds"] = perf_counter() - begin
    (args.output / f"{STEM}.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
