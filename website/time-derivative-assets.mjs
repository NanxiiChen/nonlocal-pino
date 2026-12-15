import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

async function publishFullGridComparison(repo, assets) {
  const raw = await readFile(join(repo, 'artifacts', 'ceramic_full_grid_time_figure.json'));
  const study = JSON.parse(raw);
  assert.equal(study.example, 'particle_corrosion2d');
  assert.equal(study.reference_kind, 'local_p1_lumped_fem');
  assert.deepEqual(study.physical_times_seconds, Array.from({ length: 11 }, (_, i) => i * 35));
  assert.equal(study.updates, 20000);
  assert.equal(study.seed, 42);
  assert.equal(study.gpu, 'NVIDIA GeForce RTX 4090');
  assert.deepEqual(study.arms.map(run => run.intervals), [null, 16, 32, 64, 128]);
  const ids = Array.from({ length: 64 }, (_, i) => i);
  for (const run of study.arms) {
    assert.equal(run.arm, run.intervals === null ? 'jvp' : `bdf${run.intervals}`);
    assert.equal(run.time_residuals_per_update, run.intervals === null ? 32 : run.intervals);
    assert.ok(Number.isFinite(run.cold_seconds) && run.cold_seconds > 0);
    assert.deepEqual(run.per_case.map(row => row.case), ids);
    for (const { phi, c, overall } of run.per_case) {
      assert.ok([phi, c, overall].every(value => Number.isFinite(value) && value > 0));
      assert.ok(Math.abs(overall - (phi + c) / 2) < 1e-12, `Invalid ceramic score in ${run.arm}`);
    }
    for (const [field, key] of [['phi', 'mean_phi'], ['c', 'mean_c'], ['overall', 'mean']]) {
      const mean = run.per_case.reduce((sum, row) => sum + row[field], 0) / ids.length;
      assert.ok(Math.abs(mean - run[key]) < 1e-12, `Invalid ceramic ${key} in ${run.arm}`);
    }
  }
  for (const ext of ['png', 'pdf']) {
    const name = `melting_ceramic_full_grid_time_log.${ext}`;
    const file = study.figure[ext];
    assert.equal(file.path, `assets/pino-full-grid/${name}`);
    const data = await readFile(join(repo, file.path));
    assert.ok(data.length > 0 && data.length <= 192 * 1024);
    assert.equal(data.length, file.bytes);
    assert.equal(createHash('sha256').update(data).digest('hex'), file.sha256, `Stale figure: ${name}`);
    await writeFile(join(assets, name), data);
  }
  await writeFile(join(assets, 'ceramic-full-grid-time-figure.json'), raw);
}

export async function publishTimeDerivativeAssets(root, assets) {
  await publishFullGridComparison(join(root, '..'), assets);
  const studies = [
    ['electropolish_time_derivative_results.json', 'electropolish2d', 15000, 2],
  ];
  const arms = ['jvp', 'bdf25', 'bdf50', 'bdf100', 'bdf150', 'bdf200'];
  for (const [manifest, example, steps, channels] of studies) {
    const record = JSON.parse(await readFile(join(root, '..', 'artifacts', manifest), 'utf8'));
    if (record.status !== 'passed' || record.example !== example || record.results.length !== arms.length) {
      throw new Error(`Incomplete time-derivative study: ${manifest}`);
    }
    for (const [i, run] of record.results.entries()) {
      if (run.arm !== arms[i] || run.status !== 'passed' || run.steps !== steps ||
          run.sample_count !== 64 || run.channel_errors.length !== 64 ||
          run.channel_errors.some(row => row.length !== channels || row.some(v => !Number.isFinite(v) || v < 0))) {
        throw new Error(`Invalid time-derivative endpoint: ${example}/${run.arm}`);
      }
      const mean = run.channel_errors.flat().reduce((a, b) => a + b, 0) / (64 * channels);
      if (!Number.isFinite(run.mean) || Math.abs(mean - run.mean) > 1e-10 ||
          !Number.isFinite(run.cold_process_seconds) || run.cold_process_seconds <= 0) {
        throw new Error(`Invalid time-derivative error or timing: ${example}/${run.arm}`);
      }
    }
    for (const ext of ['png', 'pdf']) {
      const name = `${example}_time_derivatives.${ext}`;
      const relative = `assets/pino-time-derivatives/${name}`;
      const figure = record.published_files.find(item => item.path === relative);
      if (!figure) throw new Error(`Missing figure record: ${name}`);
      const data = await readFile(join(root, '..', relative));
      if (data.length !== figure.bytes || data.length > 192 * 1024) throw new Error(`Invalid figure bytes: ${name}`);
      await writeFile(join(assets, name), data);
    }
  }
}
