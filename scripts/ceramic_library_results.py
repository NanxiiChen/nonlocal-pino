"""Final-weight inference checks and strict collection of Ceramic library controls.

Inference uses the GPU; figure collection uses only saved fields/receipts on CPU.
Neither mode trains, selects an intermediate checkpoint, nor changes defaults.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from docs.tasks.fixed_library_audit import norms, read


COUNTS = (64, 128, 256, 512)


def check_execution(actual, expected, *, allow_device_change=False):
    """An explicit device change permits device kind only, not numerical settings."""
    a, b = copy.deepcopy(actual), copy.deepcopy(expected)
    changed = a['devices'] != b['devices']
    if allow_device_change:
        for execution in (a, b):
            if len(execution['devices']) != 1 or execution['devices'][0]['platform'] != 'gpu':
                raise ValueError('Require one explicitly recorded GPU')
            del execution['devices'][0]['kind']
    if a != b:
        raise ValueError('Execution settings differ beyond the authorized GPU kind change')
    return dict(device_changed=changed, allowed_device_change=allow_device_change,
                actual=actual, comparison=expected)


def check_metric_reduction(actual, expected):
    """Recomputed FP64 norms may differ by CPU reduction order, unlike saved arrays.

    Use the same tolerance as the independent saved-field/monitor comparison.
    This does not relax checkpoint, input-array or physical-field reload checks.
    """
    if np.shape(actual) != np.shape(expected):
        raise ValueError('Recomputed metric shapes differ')
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14, equal_nan=False)


def library_counts(configs, *, omit512=False):
    counts = tuple(c['operator']['geometry_count'] for c in configs)
    expected = COUNTS[:-1] if omit512 else COUNTS
    if counts not in (expected, (32, *expected)):
        raise ValueError('Fixed-library counts must match the declared arms, optionally preceded by32')
    return counts


def recipe(config):
    """Only library capacity and fixed/rolling selection may differ."""
    result = copy.deepcopy(config)
    del result['operator']['geometry_count']
    if 'geometry_sampling' in result['operator']:
        if result['operator'].pop('geometry_sampling') != 'fixed_library':
            raise ValueError('Unknown geometry sampling scheme')
    return result


def endpoint(run):
    config, runtime, summary = (read(run/name) for name in ('config.json', 'runtime.json', 'summary.json'))
    steps = config['train']['iterations']
    if (summary['steps'] != steps or summary['heldout_count'] != 64
            or not runtime['cold_initialization'] or runtime['training_uses_reference_targets']
            or config['monitor']['expected_conditions'] != 64
            or config['monitor']['metric'] != 'equal_point_space_time'):
        raise ValueError('Require completed cold physics-only training and all64case monitoring')
    if (run/'model_final.eqx').read_bytes() != (run/f'model_{steps:06d}.eqx').read_bytes():
        raise ValueError('Final checkpoint differs from the declared last-update checkpoint')
    pool = read(run/'online_validation.json')
    if (pool['status'] != 'passed' or pool['updates'] != steps or pool['evaluation_overlap'] != 0
            or pool['future_training_fields'] != 0 or pool['installed_spatial_refreshes'] <= 0):
        raise ValueError('Missing completed physical-input/pool audit')
    if 'geometry_sampling' in config['operator']:
        if (pool['installed_new_geometries'] != 0
                or pool['distinct_sampled_geometries'] != config['operator']['geometry_count']):
            raise ValueError('Fixed-library identities or coverage changed')
    elif pool['installed_new_geometries'] <= 0:
        raise ValueError('Rolling control never installed fresh geometry')
    history = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    if ([row['step'] for row in history] != list(range(0, steps+1, config['log']['eval_every']))
            or any(len(row['conditions']) != 64 for row in history)):
        raise ValueError('Missing full-cohort training observations')
    reference = Path(runtime['reference']).resolve(strict=True)
    manifest = read(reference/'manifest.json')
    if len(manifest['cases']) != 64:
        raise ValueError('Expected64ordered references')
    values = []
    for i, case in enumerate(manifest['cases']):
        with np.load(run/f'prediction_{i:03d}.npz') as pred, np.load(reference/case['file']) as ref:
            np.testing.assert_array_equal(pred['points'], ref['points'])
            np.testing.assert_array_equal(pred['times'], ref['times'])
            values.append(norms(pred['prediction'], ref['fields']))
    values = np.array(values)
    logged = [[row['equal_phi'], row['equal_c']] for row in history[-1]['conditions']]
    np.testing.assert_allclose(values, logged, rtol=2e-12, atol=2e-14)
    return dict(run=str(run), configuration=str(run/'config.json'), checkpoint=str(run/'model_final.eqx'),
        reference=str(reference), budget=steps, seed=runtime['seed'], sample_count=64,
        channel_errors=values.tolist(), sample_errors=values.mean(1).tolist(),
        channel_means=values.mean(0).tolist(), mean=float(values.mean()),
        sample_std=float(values.mean(1).std(ddof=1)), pool_audit=str(run/'online_validation.json'))


def reloaded_inference(run, output):
    import equinox as eqx
    import jax
    from ml_collections import ConfigDict
    from nonlocal_pinn.training.runtime import configure_gpu_policy
    from examples.particle_corrosion2d.execution import configure_execution, execution_provenance
    from examples.particle_corrosion2d.network import build_network
    from examples.particle_corrosion2d.evaluate import load_references, make_evaluator
    data = endpoint(run)
    c = ConfigDict(read(run/'config.json'))
    configure_gpu_policy(c.train.gpu_policy); configure_execution(c)
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', c.train.matmul_precision)
    if jax.devices()[0].platform != 'gpu':
        raise ValueError('Final-weight inference must use the requested GPU')
    template = build_network(c, jax.random.PRNGKey(data['seed']))
    model = eqx.tree_deserialise_leaves(run/'model_final.eqx', template)
    refs, _ = load_references(data['reference'], c)
    predictions, _ = make_evaluator(c, refs)(model)
    maximum = 0.; values = []
    for i, (pred, ref) in enumerate(zip(predictions, refs, strict=True)):
        with np.load(run/f'prediction_{i:03d}.npz') as saved:
            error = float(np.max(np.abs(pred-saved['prediction'])))
        maximum = max(maximum, error)
        if error > 2e-6:
            raise ValueError(f'Reloaded prediction differs by{error} in sample{i}; inspect before use')
        values.append(norms(pred, ref['fields']))
    np.testing.assert_allclose(values, data['channel_errors'], rtol=3e-6, atol=2e-8)
    result = dict(status='passed', **data, maximum_field_difference=maximum,
                  allowed_absolute_field_difference=2e-6, execution=execution_provenance())
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    return result


def collect(fixed, rolling, *, omit512=False, allow_device_change=False):
    expected_length = len(COUNTS)-int(omit512)
    if len(fixed) not in (expected_length, expected_length+1):
        raise ValueError('Exactly64/128/256[/512] controls, optionally with32, are required')
    runs = [*fixed, rolling]
    configs = [read(run/'config.json') for run in runs]
    counts = library_counts(configs[:-1], omit512=omit512)
    if (any(c['operator']['geometry_sampling'] != 'fixed_library' for c in configs[:-1])
            or 'geometry_sampling' in configs[-1]['operator']):
        raise ValueError('Expected declared fixed-library arms and one rolling geometry control')
    if configs[-1]['operator']['geometry_count'] != 64:
        raise ValueError('The rolling control must start from the same64geometry bank')
    if any(recipe(c) != recipe(configs[0]) for c in configs[1:]):
        raise ValueError('Numerical recipe differs beyond the declared library control')
    source_files = sorted(p.relative_to(runs[0]/'source') for p in (runs[0]/'source').rglob('*.py'))
    if not source_files:
        raise ValueError('Missing frozen numerical source')
    records = []
    for run in runs:
        data = endpoint(run)
        reload_path = run/'final_inference_validation.json'
        checked = read(reload_path)
        if (checked['status'] != 'passed' or checked['checkpoint'] != data['checkpoint']
                or checked['reference'] != data['reference'] or checked['sample_count'] != 64):
            raise ValueError('Missing final-weight inference qualification')
        check_metric_reduction(checked['channel_errors'], data['channel_errors'])
        data['inference_audit'] = str(reload_path)
        for relative in source_files:
            if (run/'source'/relative).read_bytes() != (runs[0]/'source'/relative).read_bytes():
                raise ValueError('Frozen numerical sources differ: '+str(relative))
        if records:
            if data['seed'] != records[0]['seed'] or data['reference'] != records[0]['reference']:
                raise ValueError('Figure requires one initialization and one shared reference cohort')
            data['execution_comparison'] = check_execution(read(run/'execution.json'),
                read(runs[0]/'execution.json'), allow_device_change=allow_device_change)
            for name in ('model_initial.eqx', 'optimizer_initial.eqx'):
                if (run/name).read_bytes() != (runs[0]/name).read_bytes():
                    raise ValueError('Cold states differ')
            with np.load(run/'sampling.npz') as actual, np.load(runs[0]/'sampling.npz') as first:
                for key in ('times', 'pool_ids'):
                    np.testing.assert_array_equal(actual[key], first[key])
        records.append(data)
    # Original fixed banks are nested; the rolling control starts from the same64.
    fixed64 = fixed[counts.index(64)]
    for left, right in [*zip(fixed[:-1], fixed[1:]), (fixed64, rolling)]:
        a_runtime, b_runtime = read(left/'runtime.json'), read(right/'runtime.json')
        a_manifest = read(Path(a_runtime['inputs'])/'manifest.json')
        b_manifest = read(Path(b_runtime['inputs'])/'manifest.json')
        count = len(a_manifest['geometries'])
        if a_manifest['geometries'] != b_manifest['geometries'][:count]:
            raise ValueError('Geometry library is not a nested prefix')
        with np.load(left/'online_initial_inputs.npz') as a, np.load(right/'online_initial_inputs.npz') as b:
            if set(a.files) != set(b.files):
                raise ValueError('Initial bank keys differ')
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key][:count])
    for data, count in zip(records[:-1], counts, strict=True):
        data['count'] = count
    return dict(status='passed', schema='ceramic_library_study_v1', example='particle_corrosion2d',
        counts=list(counts), fixed=records[:-1], online=records[-1], budget=records[0]['budget'],
        user_cancelled_counts=[512] if omit512 else [],
        seed=records[0]['seed'], test_ids=list(range(64)),
        metric='Equal-point full-space-time per-channel L2, then arithmetic channel/sample mean',
        uncertainty='One sample SD across64channel-mean errors; not cross-seed uncertainty',
        checkpoint_selection='Declared final-update weights; no intermediate selection',
        qualification='Data integrity checks do not by themselves establish training stability')


def rolling_repeat(run, primary):
    """Keep a requested independent repeat separate from the single-seed curve."""
    anchor = Path(primary['run'])
    data = endpoint(run)
    report = read(run/'final_inference_validation.json')
    if (report['status'] != 'passed' or report['checkpoint'] != data['checkpoint']
            or data['reference'] != primary['reference'] or data['budget'] != primary['budget']
            or data['seed'] == primary['seed']):
        raise ValueError('Require a qualified independent-seed repeat with identical cohort/budget')
    check_metric_reduction(report['channel_errors'], data['channel_errors'])
    if read(run/'config.json') != read(anchor/'config.json'):
        raise ValueError('Rolling repeat changed the recipe')
    data['execution_comparison'] = check_execution(read(run/'execution.json'),
        read(anchor/'execution.json'), allow_device_change=True)
    files = sorted((anchor/'source').rglob('*.py'))
    if not files:
        raise ValueError('Missing numerical source for the original rolling run')
    for path in files:
        if path.read_bytes() != (run/'source'/path.relative_to(anchor/'source')).read_bytes():
            raise ValueError('Rolling repeat changed numerical source')
    if (run/'model_initial.eqx').read_bytes() == (anchor/'model_initial.eqx').read_bytes():
        raise ValueError('Rolling repeat did not change initialization')
    with np.load(run/'online_initial_inputs.npz') as a, np.load(anchor/'online_initial_inputs.npz') as b:
        if set(a.files) != set(b.files):
            raise ValueError('Rolling repeat initial bank keys changed')
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    data.update(inference_audit=str(run/'final_inference_validation.json'),
        comparison_scope='Both runtime seed and GPU/driver changed; no isolation of either effect',
        selection='User-requested repeat retained regardless of error; no best-run selection')
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    infer = sub.add_parser('infer'); infer.add_argument('--run', type=Path, required=True)
    infer.add_argument('--output', type=Path, required=True)
    plot = sub.add_parser('figure'); plot.add_argument('--fixed', type=Path, nargs='+', required=True)
    plot.add_argument('--omit-512', action='store_true', help='Explicit user cancellation of the unstarted512arm')
    plot.add_argument('--allow-device-change', action='store_true')
    plot.add_argument('--rolling-repeat', type=Path)
    plot.add_argument('--rolling', type=Path, required=True); plot.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.action == 'infer':
        result = reloaded_inference(args.run.resolve(strict=True), args.output)
    else:
        from scripts.electro_15k_results import library_figure
        data = collect([p.resolve(strict=True) for p in args.fixed], args.rolling.resolve(strict=True),
                       omit512=args.omit_512, allow_device_change=args.allow_device_change)
        if args.rolling_repeat is not None:
            data['rolling_repeat'] = rolling_repeat(args.rolling_repeat.resolve(strict=True), data['online'])
        figure = library_figure(data, args.output)
        result = dict(status='passed', data=data, figure=figure, visual_review='pending')
        (args.output/'provenance.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status=result['status'], output=str(args.output))), flush=True)


if __name__ == '__main__':
    main()
