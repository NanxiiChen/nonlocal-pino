import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

export async function publishTimeDerivativeAssets(root, assets) {
  const studies = [
    ['electropolish_time_derivative_results.json', 'electropolish2d', 15000, 2],
    ['melting_time_derivative_results.json', 'icemelting3d', 10000, 1],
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
