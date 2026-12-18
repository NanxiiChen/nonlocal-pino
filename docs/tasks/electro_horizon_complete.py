"""Run the four missing Case II horizon settings with the November trainer."""
import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

REPO = Path(__file__).resolve().parents[2]
REV = '0d3dba84f39d8236be86562f1ff2646d6aefbb39'
PARENT = Path('/root/autodl-tmp/tf-logs/electropolish2d/horizon-density-cold10k-20261112-02')
BASES = {101: 'n101-d020', 151: 'n151-ratio2'}
CELLS = [(101, 1.75), (101, 2.25), (151, 1.75), (151, 2.25)]


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def environment(root):
    source = root/'source'
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [source, source/'src'])),
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', JAX_ENABLE_X64='false',
               XLA_PYTHON_CLIENT_MEM_FRACTION='.95', XLA_PYTHON_CLIENT_PREALLOCATE='false',
               PYTHONUNBUFFERED='1')
    env.pop('JAX_PLATFORMS', None)
    return env


def check_source(source, baseline):
    paths = read(baseline/'source/files.json')
    for name in paths:
        if (source/name).read_bytes() != (baseline/'source'/name).read_bytes():
            raise ValueError(f'{name} differs from {baseline}')
    return len(paths)


def export(root):
    root.mkdir(exist_ok=False)
    for folder in ['source', 'configs', 'logs', 'runs']:
        (root/folder).mkdir()
    data = subprocess.check_output(['git', 'archive', REV, 'examples/__init__.py',
        'examples/electropolish2d', 'examples/corrosion2d', 'src/nonlocal_pinn',
        'docs/tasks/electro_horizon_study.py', 'docs/tasks/electro_horizon_ratio_study.py'], cwd=REPO)
    with tarfile.open(fileobj=io.BytesIO(data)) as bundle:
        bundle.extractall(root/'source', filter='data')
    shutil.copyfile(__file__, root/'launcher.py')
    subprocess.run([sys.executable, 'launcher.py', 'prepare', '--root', str(root)], cwd=root,
                   env=dict(environment(root), JAX_PLATFORMS='cpu'), check=True)


def prepare(root):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from ml_collections import ConfigDict
    from examples.electropolish2d import operator_training
    from examples.electropolish2d.horizon_study import load_monitor, operator_audit
    from examples.corrosion2d.residual_experiment import grid
    from nonlocal_pinn.operators import build_D
    from docs.tasks.electro_horizon_ratio_study import fixed_particle_config
    from docs.tasks.electro_horizon_study import evaluate

    if jax.default_backend() != 'cpu' or jax.config.x64_enabled:
        raise ValueError('The operator preparation requires CPU FP32')
    source = root/'source'
    for module in (operator_training, sys.modules[build_D.__module__], sys.modules[evaluate.__module__]):
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise ImportError(module.__file__)
    device = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version',
                                      '--format=csv'], text=True)
    old = read(PARENT/'manifest.json')
    if device != old['device']:
        raise ValueError(f'Check changed device before continuing: {device}')
    meta = {k: old[k] for k in ('steps', 'seed', 'allocator_fraction', 'preallocate', 'phase_thickness',
        'core_count', 'reference', 'inputs', 'count', 'evaluation_times', 'metric', 'checkpoint')}
    meta.update(device=device, created=now(), revision=REV, source=str(source), arms=[])
    for nx, ratio in CELLS:
        base = PARENT/'runs'/BASES[nx]
        count = check_source(source, base)
        original = read(base/'config.json')
        c = ConfigDict(original)
        if (c.sample.Nx, c.sample.Ny, c.train.seed, c.train.iterations, c.sample.K_core) != (
                nx, (nx+1)//2, 42, 10000, 256):
            raise ValueError(f'Unexpected baseline: {base}')
        name = f'n{nx}-ratio{int(100*ratio)}'
        c.nl.delta = ratio/(nx-1)
        c.log.log_dir, c.log.run_name = str(root/'runs'), name
        load_monitor(c)
        _, _, points = grid(c)
        op = build_D(jnp.asarray(points, dtype=jnp.float32), c.nl.delta,
                     method=c.nl.method, kernel=c.nl.kernel)
        audit = operator_audit(op, points.astype(np.float32), c.nl.delta, c.sample.K_core)
        np.testing.assert_allclose(audit['delta_over_h'], ratio, rtol=0, atol=1e-12)
        larger = read(PARENT/'runs'/f'n{nx}-d0{30 if nx == 101 else 20}'/'operator_audit.json')
        if any(audit[k] > larger[k] for k in ('max_nodes','max_edges')):
            raise ValueError(f'Capacity exceeds tested ratio 3 at {nx}')
        c.sample.spatial.max_nodes = audit['max_nodes']
        c.sample.spatial.max_edges = audit['max_edges']
        config = json.loads(c.to_json())
        if fixed_particle_config(config) != fixed_particle_config(original):
            raise ValueError(f'Config mismatch for {name}')
        path = root/'configs'/f'{name}.json'
        write(path, config)
        meta['arms'].append(dict(name=name, ratio=ratio, baseline=str(base), matched_files=count,
            config=str(path), run=str(root/'runs'/name), audit=audit))
        print(name, audit, flush=True)
    write(root/'manifest.json', meta)


def stage(root, label, args):
    def record(event, **kw):
        with (root/'journal.jsonl').open('a') as f:
            print(json.dumps(dict(event=event, at=now(), label=label, **kw)), file=f)
    argv = [sys.executable, *args]
    tick = time.monotonic()
    with (root/'logs'/f'{label}.log').open('x') as log:
        proc = subprocess.Popen(argv, cwd=root/'source', env=environment(root),
                                stdout=log, stderr=subprocess.STDOUT)
        record('start', argv=argv, pid=proc.pid)
        print(now(), label, proc.pid, flush=True)
        status = proc.wait()
    record('end', exit_code=status, seconds=time.monotonic()-tick)
    if status:
        raise RuntimeError(f'{label} exited {status}, check {root}/logs/{label}.log')


def run(root):
    meta = read(root/'manifest.json')
    if [(r['name'], r['ratio']) for r in meta['arms']] != [
            (f'n{n}-ratio{int(100*r)}', r) for n, r in CELLS]:
        raise ValueError('Unexpected study matrix')
    write(root/'owner.json', dict(pid=os.getpid(), started=now(), root=str(root), stages=8))
    for arm in meta['arms']:
        name, base, path = arm['name'], Path(arm['baseline']), Path(arm['run'])
        check_source(root/'source', base)
        if path.exists():
            raise FileExistsError(path)
        stage(root, name+'-train', ['examples/electropolish2d/train.py',
              '--config=examples/electropolish2d/configs/train_operator_horizon.py:'+arm['config'],
              '--seed=42'])
        check_source(path/'source', base)
        for filename in ('model_initial.eqx', 'optimizer_initial.eqx'):
            if (path/filename).read_bytes() != (base/filename).read_bytes():
                raise ValueError(f'{name} cold state mismatch: {filename}')
        stage(root, name+'-eval', ['docs/tasks/electro_horizon_study.py', 'evaluate',
              '--root', str(root), '--run', str(path)])
        print(name, read(path/'evaluation64.json')['statistics'], flush=True)
    write(root/'evaluated.json', dict(finished=now(), stages=8))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['export', 'prepare', 'run'])
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    {'export': export, 'prepare': prepare, 'run': run}[args.action](args.root.resolve())
