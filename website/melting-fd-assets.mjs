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
}
