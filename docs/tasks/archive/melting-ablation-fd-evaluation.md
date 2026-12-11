# Ice melting ablation FD reassessment

## Goal and acceptance

Reassess the archived Ice Melting PINO ablations against the same 64 local
FD references as the published rolling-pool checkpoint. Score each available
terminal model against the matched direct and FD fields using the repository's
volume and time metric. Record the exact checkpoint, stop status and test
split. For older cohorts, also retain the paired scores on their original
test inputs. Identify controls that require a different physical reference.

## Status

Complete. Evaluated 23 terminal models and ten published cold-10k
midpoint or late pool snapshots. Every checkpoint has 64 paired results
on the 24³ registered volume points at 0, 1.25, 2.5, 3.75 and 5 s.
The test includes 2,112 model/geometry pairs. The FD bank has 128³ nodes
and time step 0.0125 in nondimensional units. The very same prediction is
scored against both references within each pair. The five-frame score
pools squared errors and reference values per geometry, then gives each
geometry an equal weight. Earlier eight-case endpoints retain original
predictions on their historical sample and are extended with frozen FP32
1024-point GPU inference on the rest. None of the checkpoints were selected
using FD scores.

Reloading the saved fields reproduced both reference scores and
aggregates on all 2,112 pairs. The assessor reproduced stored native
terminal and pooled scores on all original samples within its numerical
tolerance. Restoring the archived XLA autotune level 0 for the earlier
Nonlocal/FEM pair reduced the absolute archived replay gap below 2e-6
over both arms' eight inputs. The corrected 56 added predictions per arm
used that policy. The full 64-case rolling 10k entry and the earlier standalone
assessment differ by under 2.5e-8 percentage points because the catalogue
uses the trainer's original eight predictions where available.

The original Soft-IC FEM trainer successfully completed 10k before the
owner stopped the queue. Its summary, final weights and all 64 predictions
agree with that step. The joint-query arm has no trained checkpoint.
The full-grid control ends with a three-update performance probe.
Standalone sphere studies and interface-thickness or duration changes
require matching physical references. Their models cannot represent the
held-out ellipsoid inputs. The formal comparison uses saved endpoints
and documented cold-10k pool snapshots. Other groups have scalar training
histories without the intermediate fields required for FD rescoring.

## Findings

- The time-derivative five-frame leader changes from BDF2-200 to JVP.
  BDF2-100 gives the lowest 5 s FD score in that group.
- In the matched spatial-method comparison the five-frame leader changes
  from Local AD to FEM PINO. Nonlocal gives the lowest 5 s FD score.
- Joint query leads FiLM on the pooled metric under either reference. FiLM
  leads at 5 s under FD. FiLM is the same Nonlocal checkpoint as in the
  three-way spatial-method run and is stored once.
- At the seed-43 cold 10k endpoint, the five-frame leader changes from
  rolling to fixed. Across the five late endpoints (9k through 10k), FD
  pooled wins are split three rolling and two fixed. The independently
  run seed-42 and seed-43 5k pairs also give different FD winners.
- Earlier SOAP and P1 FEM comparisons favor Adam and Nonlocal, respectively,
  with FD. The changes in the original eight and extended 64 agree in sign
  for these pooled rankings.
- The three soft-IC models still have five-frame FD errors of 16.63–17.38%.
  Their selected hard-IC counterparts score 0.09–0.18%.

## All 64 matched trajectories

| Experiment | Checkpoint | Step | Direct five frames | FD five frames | Direct 5 s | FD 5 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Time derivative | JVP | 10000 | 0.1418% | 0.1066% | 0.0861% | 0.1778% |
| Time derivative | BDF25 | 10000 | 0.3891% | 0.5270% | 0.3757% | 0.5037% |
| Time derivative | BDF50 | 10000 | 0.0905% | 0.1970% | 0.1430% | 0.2664% |
| Time derivative | BDF100 | 10000 | 0.2358% | 0.1455% | 0.1007% | 0.1406% |
| Time derivative | BDF150 | 10000 | 0.1888% | 0.3235% | 0.2418% | 0.3693% |
| Time derivative | BDF200 | 10000 | 0.0766% | 0.1489% | 0.1043% | 0.2201% |
| Spatial operator | Nonlocal / FiLM | 10000 | 0.2860% | 0.1767% | 0.1278% | 0.1154% |
| Spatial operator | Local AD | 10000 | 0.0850% | 0.1302% | 0.0929% | 0.2025% |
| Spatial operator | FEM PINO | 10000 | 0.1093% | 0.0911% | 0.0991% | 0.1411% |
| Time features | Joint query | 10000 | 0.0935% | 0.1391% | 0.1021% | 0.2152% |
| Soft IC | Nonlocal | 10000 | 17.4585% | 17.3830% | 2.6851% | 2.5624% |
| Soft IC | Local AD | 10000 | 16.7108% | 16.6329% | 2.6851% | 2.5624% |
| Soft IC | FEM PINO | 10000 | 17.2928% | 17.2169% | 2.6851% | 2.5624% |
| Original optimizer pair | Adam | 5000 | 0.2242% | 0.1391% | 0.0907% | 0.1595% |
| Original optimizer pair | SOAP | 5000 | 0.0750% | 0.1800% | 0.1183% | 0.2386% |
| Original spatial-operator pair | Nonlocal | 10000 | 0.1743% | 0.1138% | 0.0877% | 0.1655% |
| Original spatial-operator pair | FEM PINO | 10000 | 0.0749% | 0.1932% | 0.1071% | 0.2239% |
| Original pool 5k, seed 42 | Fixed | 5000 | 0.1554% | 0.2896% | 0.2020% | 0.3285% |
| Original pool 5k, seed 42 | Rolling | 5000 | 0.4084% | 0.2817% | 0.2245% | 0.1429% |
| Original pool 5k, seed 43 | Fixed | 5000 | 0.1261% | 0.2528% | 0.1897% | 0.3158% |
| Original pool 5k, seed 43 | Rolling | 5000 | 0.5293% | 0.6676% | 0.4719% | 0.5995% |
| Cold 10k pool, seed 43 | Fixed | 10000 | 0.1154% | 0.1449% | 0.1084% | 0.2253% |
| Cold 10k pool, seed 43 | Rolling | 10000 | 0.0980% | 0.2244% | 0.1588% | 0.2837% |
| Cold 10k pool saved snapshot | Fixed | 5000 | 0.2263% | 0.1391% | 0.1043% | 0.1436% |
| Cold 10k pool saved snapshot | Rolling | 5000 | 0.3991% | 0.2772% | 0.2018% | 0.1333% |
| Cold 10k pool saved snapshot | Fixed | 9000 | 0.1360% | 0.2685% | 0.1778% | 0.3037% |
| Cold 10k pool saved snapshot | Rolling | 9000 | 0.1384% | 0.1114% | 0.0923% | 0.1817% |
| Cold 10k pool saved snapshot | Fixed | 9250 | 0.4465% | 0.5851% | 0.4075% | 0.5355% |
| Cold 10k pool saved snapshot | Rolling | 9250 | 0.4338% | 0.3138% | 0.1830% | 0.1255% |
| Cold 10k pool saved snapshot | Fixed | 9500 | 0.0978% | 0.2125% | 0.1577% | 0.2821% |
| Cold 10k pool saved snapshot | Rolling | 9500 | 0.2451% | 0.1399% | 0.1273% | 0.1192% |
| Cold 10k pool saved snapshot | Fixed | 9750 | 0.0969% | 0.2186% | 0.1584% | 0.2834% |
| Cold 10k pool saved snapshot | Rolling | 9750 | 0.1037% | 0.2276% | 0.1644% | 0.2896% |

## Original eight trajectories for the early experiments

| Experiment | Checkpoint | Step | Direct five frames | FD five frames | Direct 5 s | FD 5 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original optimizer pair | Adam | 5000 | 0.2266% | 0.1415% | 0.0922% | 0.1763% |
| Original optimizer pair | SOAP | 5000 | 0.0785% | 0.1888% | 0.1291% | 0.2676% |
| Original spatial-operator pair | Nonlocal | 10000 | 0.1790% | 0.1173% | 0.0952% | 0.1805% |
| Original spatial-operator pair | FEM PINO | 10000 | 0.0745% | 0.1988% | 0.1125% | 0.2470% |
| Original pool 5k, seed 42 | Fixed | 5000 | 0.1631% | 0.3033% | 0.2218% | 0.3663% |
| Original pool 5k, seed 42 | Rolling | 5000 | 0.4217% | 0.2897% | 0.2514% | 0.1568% |
| Original pool 5k, seed 43 | Fixed | 5000 | 0.1290% | 0.2600% | 0.2062% | 0.3503% |
| Original pool 5k, seed 43 | Rolling | 5000 | 0.5449% | 0.6886% | 0.5199% | 0.6650% |
| Cold 10k pool, seed 43 | Fixed | 10000 | 0.1203% | 0.1488% | 0.1132% | 0.2461% |
| Cold 10k pool, seed 43 | Rolling | 10000 | 0.1002% | 0.2321% | 0.1711% | 0.3141% |
| Cold 10k pool saved snapshot | Fixed | 5000 | 0.2347% | 0.1449% | 0.1154% | 0.1548% |
| Cold 10k pool saved snapshot | Rolling | 5000 | 0.4132% | 0.2863% | 0.2264% | 0.1463% |
| Cold 10k pool saved snapshot | Fixed | 9000 | 0.1384% | 0.2766% | 0.1917% | 0.3356% |
| Cold 10k pool saved snapshot | Rolling | 9000 | 0.1439% | 0.1160% | 0.1001% | 0.1979% |
| Cold 10k pool saved snapshot | Fixed | 9250 | 0.4593% | 0.6033% | 0.4492% | 0.5947% |
| Cold 10k pool saved snapshot | Rolling | 9250 | 0.4500% | 0.3253% | 0.2083% | 0.1423% |
| Cold 10k pool saved snapshot | Fixed | 9500 | 0.1005% | 0.2187% | 0.1687% | 0.3109% |
| Cold 10k pool saved snapshot | Rolling | 9500 | 0.2547% | 0.1444% | 0.1396% | 0.1263% |
| Cold 10k pool saved snapshot | Fixed | 9750 | 0.0996% | 0.2257% | 0.1699% | 0.3128% |
| Cold 10k pool saved snapshot | Rolling | 9750 | 0.1057% | 0.2351% | 0.1780% | 0.3213% |

[Per-checkpoint and per-case scores](../../../artifacts/melting_ablation_fd_evaluation.json) ·
[Current checkpoint reassessment](melting-pino-fd-evaluation.md) ·
[FD reference validation](melting-fd-reference.md).

## Reproduce

```bash
source .venv/bin/activate
melting_ablation_args=(
  --main-evaluation artifacts/melting_pino_fd_evaluation.json
  --catalog docs/tasks/melting_ablation_fd_cases.json
  --runs /root/autodl-tmp/tf-logs/icemelting3d
)
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cuda JAX_ENABLE_X64=0
python -m docs.tasks.melting_ablation_fd_evaluation "${melting_ablation_args[@]}" \
  --exclude-group spatial_operator_legacy --fields reports/melting-ablation-fd-replay \
  --output reports/melting-ablation-fd-replay.json
XLA_FLAGS=--xla_gpu_autotune_level=0 python -m docs.tasks.melting_ablation_fd_evaluation \
  "${melting_ablation_args[@]}" --group spatial_operator_legacy \
  --fields reports/melting-ablation-fd-legacy-replay \
  --output reports/melting-ablation-fd-legacy-replay.json
```

Together the two files reproduce the combined 33-checkpoint catalogue.
