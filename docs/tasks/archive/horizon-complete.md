# Complete the Case II horizon sweep

## Goal and acceptance

Run only the four missing seed-42, 10k controls at \(h=1/100,1/150\)
and \(\delta/h=1.75,2.25\). Retain the original training and FD101
protocol, verify all new outputs and the 18 configurations, then redraw
the [selected blue-green figure](../../../assets/pino-studies/electropolish-horizon/case_ii_sensitivity.pdf).
Panel (c) uses
\(\delta=0.015\) on the three main grids. No other seeds.

## Status

Complete on 2026-12-18. No blocker or pending action. The 48 GiB RTX
4090 and driver matched the historical sweep.
The isolated source export at 0d3dba8 matches all 29 training sources
for each baseline. CPU preparation validated the four graphs and the
capacity bounds against previously completed ratio-3 controls.

All eight serial stages exited successfully in 50 min 58 s from
08:43:33 to 09:34:31 UTC. Cold training times exclude final evaluation.
Reported SD is across the same 64 held-out profiles per final model.

| New run | Horizon | Mean | SD | Cold time (s) |
|---|---:|---:|---:|---:|
| n101-ratio175 | 0.0175 | 2.3515% | 0.8256% | 566.78 |
| n101-ratio225 | 0.0225 | 3.6366% | 0.6056% | 868.24 |
| n151-ratio175 | 1.75/150 | 3.6685% | 0.7429% | 604.06 |
| n151-ratio225 | 0.015 | 3.3554% | 0.7674% | 885.24 |

## Findings

The matrix includes 14 existing and four new settings. The three
off-grid controls in the earlier inventory are outside this design.
The lowest mean among the six tested ratios occurs at 2, 2.5 and 2
on the coarse, intermediate and fine grids. At fixed ratio, reducing
spacing from 1/100 to 1/200 also halves the horizon. In order of ratios
1.5, 1.75, 2, 2.25, 2.5 and 3, this improved 6, 9, 58, 63, 58 and 62
of 64 profiles. At fixed horizon 0.015, means were 4.398%, 3.355% and
2.476%. All 64 improved across the endpoints and 51 at both steps.
This measures single-seed prediction accuracy at 10k updates. Training
variability and a numerical convergence order remain unmeasured.

## Changes and reproduction

The new [runner](../electro_horizon_complete.py) exports and prepares
the historical sources using the export action with a fresh study root.
The run action of the exported launcher executes only the four settings.
The completed root contains manifest.json, journal.jsonl, evaluated.json,
configs, source, logs, raw predictions and checkpoints. To replay the
[CPU audit](../electro_horizon_complete_audit.py) and
[renderer](../../../scripts/render_horizon_complete.py) without training,
run from the repository root.

    root=/root/autodl-tmp/tf-logs/electropolish2d/horizon-complete-cold10k-20261218-01
    .venv/bin/python docs/tasks/electro_horizon_complete_audit.py --root "$root"
    PYTHONPATH=/tmp/pino-pdf-audit .venv/bin/python -m scripts.render_horizon_complete --root "$root" --output reports/horizon-sensitivity/complete

The [four new evaluations](../../../artifacts/electropolish_horizon_complete_results.json)
are a byte copy of audit.json. The [study assets](../../../assets/pino-studies/electropolish-horizon/)
contain the PDF, PNG, LaTeX, 18 means and 1,152 profile scores.
The CSVs omit local paths. The renderer requires the external runs for all
18 settings, Helvetica and the PDF tools in the shared figure helper.
The local render record `reports/horizon-sensitivity/complete/receipt.json`
preserves source paths, sample IDs, paired counts, palette,
font and density settings. The prior preview, manuscript, original
experiments and working training sources were left intact.

## Validation

The six focused horizon unit tests passed. Matched the initial model,
optimizer and all 10,000 sampling draws against each same-grid control.
Recomputed both physical-field errors for 256 new FD101 predictions
and 32 refined-reference comparisons from raw fields. Verified all
18 final models against the ordered 64 FD101 references and 21 times,
reconstructing the error of each channel from its squared norms.
Checked the 18 printed means, nine violin fills and all 27 quartile
positions against the CSV. Inspected the PDF and PNG. The 165.1 × 51 mm
PDF is vector-only with editable embedded TrueType text at 5.5–7 pt.
The ZIP and LaTeX structure and numbers passed checks. No TeX engine was
available to typeset the optional snippet. Updated the progress dashboard
and decision log and archived this record.
