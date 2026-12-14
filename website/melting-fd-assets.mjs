import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const figureNames = [
  'icemelting3d_three_method_fd_physical_time',
  'icemelting3d_three_method_fd_distribution',
  'icemelting3d_time_fusion_fd_physical_time',
  'icemelting3d_time_fusion_fd_distribution',
  'icemelting3d_time_derivatives_fd',
];

export async function publishMeltingFdAssets(root, assets) {
  const repo = join(root, '..');
  const raw = await readFile(join(repo, 'artifacts', 'melting_fd_ablation_figures.json'));
  const manifest = JSON.parse(raw);
  assert.equal(manifest.schema, 'melting_fd_ablation_figures_v1');
  assert.equal(manifest.status, 'passed');
  assert.equal(manifest.reference_kind, 'local_FD');
  assert.deepEqual(manifest.test_ids, Array.from({ length: 64 }, (_, i) => i + 2));
  assert.deepEqual(manifest.times_seconds, [0, 1.25, 2.5, 3.75, 5]);
  assert.deepEqual(manifest.figures.map(figure => figure.stem).sort(), [...figureNames].sort());

  for (const figure of manifest.figures) {
    const isDerivative = figure.stem === 'icemelting3d_time_derivatives_fd';
    const folder = isDerivative ? 'pino-time-derivatives' : 'pino-studies';
    const budget = (isDerivative ? 192 : 1024) * 1024;
    for (const extension of ['png', 'pdf']) {
      const name = `${figure.stem}.${extension}`;
      assert.equal(figure[extension], `assets/${folder}/${name}`);
      const data = await readFile(join(repo, figure[extension]));
      assert.equal(data.length, figure.bytes[extension], `Stale Melting figure: ${name}`);
      assert.ok(data.length <= budget, `Melting figure size exceeds budget: ${name}`);
      await writeFile(join(assets, name), data);
    }
  }

  const paired = await readFile(join(repo, 'artifacts', 'melting_pino_fd_evaluation.json'));
  const evaluation = JSON.parse(paired);
  assert.equal(evaluation.cohort_case_count, manifest.test_ids.length);
  assert.deepEqual(evaluation.per_case.map(row => row.case), manifest.test_ids);
  assert.deepEqual(evaluation.times_seconds, manifest.times_seconds);
  await writeFile(join(assets, 'melting-pino-fd-evaluation.json'), paired);
  await writeFile(join(assets, 'melting-fd-ablation-figures.json'), raw);

  const fullGrid = await readFile(join(repo, 'artifacts', 'melting_full_grid_time_figure.json'));
  const study = JSON.parse(fullGrid);
  assert.equal(study.steps, 10000);
  assert.deepEqual(study.times_seconds, manifest.times_seconds);
  assert.deepEqual(study.summaries.map(row => row.arm), ['jvp', 'bdf16', 'bdf32', 'bdf64', 'bdf128']);
  for (const row of study.summaries) {
    const cases = study.per_case.filter(item => item.arm === row.arm);
    assert.deepEqual(cases.map(item => item.case), manifest.test_ids);
    const mean = cases.reduce((sum, item) => sum + item.pooled, 0) / cases.length;
    assert.ok(Math.abs(mean - row.mean_pooled) < 1e-12);
    assert.ok(Number.isFinite(row.cold_seconds) && row.cold_seconds > 0);
  }
  for (const extension of ['png', 'pdf']) {
    const name = `icemelting3d_full_grid_time.${extension}`;
    const data = await readFile(join(repo, 'assets', 'pino-time-derivatives', name));
    assert.ok(data.length > 0 && data.length <= 192 * 1024, `Unexpected Melting figure size: ${name}`);
    await writeFile(join(assets, name), data);
  }
  await writeFile(join(assets, 'melting-full-grid-time-figure.json'), fullGrid);
}
