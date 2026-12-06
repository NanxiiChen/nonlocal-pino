import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { join } from 'node:path';

export async function publishSpinodalAssets(root, assets) {
  const load = async name => JSON.parse(await readFile(join(root, '..', name), 'utf8'));
  const publication = await load('artifacts/spinodal_online_publication.json');
  const primary = await load(publication.primary_result);
  const comparison = await load(publication.comparison_result);
  const ids = Array.from({ length: 64 }, (_, index) => 2000000 + index);
  if (publication.schema !== 'spinodal_online_publication_v1' || publication.status !== 'passed' ||
      primary.status !== 'passed' || comparison.status !== 'passed' || publication.visual_review !== 'passed' ||
      JSON.stringify(publication.test_ids) !== JSON.stringify(ids) ||
      JSON.stringify(primary.rows.map(row => row.index)) !== JSON.stringify(ids) ||
      JSON.stringify(comparison.rows.map(row => row.index)) !== JSON.stringify(ids) ||
      primary.checkpoint_sha256 !== publication.checkpoint_sha256 ||
      comparison.primary_model_sha256 !== publication.checkpoint_sha256 ||
      publication.excluded_geometry_identities !== 11945 ||
      publication.training.width !== 384 || publication.training.cold_start !== true ||
      publication.training.derivative !== 'JAX JVP' || publication.training.fem_training_labels !== false ||
      publication.training.coarse_steps !== 20000 || publication.training.fine_steps !== 14000 ||
      publication.training.pool_capacity !== 1024 || publication.training.refresh_size !== 32 ||
      publication.training.refresh_every !== 100) {
    throw new Error('Expected the frozen online Spinodal34k independent FEM64 publication');
  }
  const bdfName = 'spinodal_calibrated_bdf64';
  const bdfBytes = await readFile(join(root, '..', 'artifacts', `${bdfName}.json`));
  const bdf = JSON.parse(bdfBytes);
  const csv = await readFile(join(root, '..', 'artifacts', `${bdfName}.csv`));
  if (bdf.model_sha256 !== publication.checkpoint_sha256 || bdf.geometry_count !== ids.length ||
      JSON.stringify(bdf.cases.map(row => row.draw_id)) !== JSON.stringify(ids) ||
      bdf.cases.some((row, i) => Math.abs(row.pino_to_fem.pooled - primary.rows[i].phase.pooled) > 2e-9) ||
      createHash('sha256').update(csv).digest('hex') !== bdf.per_geometry_csv_sha256) {
    throw new Error('Calibrated BDF comparison must use the published 64 frozen predictions');
  }
  await writeFile(join(assets, `${bdfName}.json`), bdfBytes);
  await writeFile(join(assets, `${bdfName}.csv`), csv);
  const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
  const quantile = (values, p) => {
    const sorted = [...values].sort((a, b) => a - b);
    const position = (sorted.length - 1) * p;
    const lower = Math.floor(position), upper = Math.ceil(position);
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
  };
  const same = (a, b) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= 1e-12;
  const current = primary.rows.map(row => row.phase.pooled);
  const fixed = comparison.rows.map(row => row.phase.pooled);
  const validate = (values, statistics) => {
    const center = mean(values);
    const sd = Math.sqrt(values.reduce((sum, value) => sum + (value - center) ** 2, 0) / 63);
    if (values.some(value => !Number.isFinite(value) || value <= 0) || statistics.count !== 64 ||
        !same(statistics.mean, center) || !same(statistics.median, quantile(values, .5)) ||
        !same(statistics.p90, quantile(values, .9)) || !same(statistics.p95, quantile(values, .95)) ||
        !same(statistics.worst, Math.max(...values)) || !same(statistics.sample_sd, sd) ||
        statistics.below_five !== values.filter(value => value < .05).length) {
      throw new Error('Spinodal displayed statistics differ from the complete64-case values');
    }
  };
  validate(current, publication.primary_statistics);
  validate(fixed, publication.control_statistics);
  validate(current, primary.statistics);
  validate(fixed, comparison.baseline_fixed40k);
  const differences = fixed.map((value, index) => value - current[index]);
  if (!same(publication.terminal_mean, mean(primary.rows.map(row => row.phase.by_time.at(-1)))) ||
      comparison.rows.some((row, index) => !same(row.current_error, current[index])) ||
      !same(publication.paired_gain.mean, mean(differences)) ||
      publication.paired_gain.improved !== differences.filter(value => value > 0).length ||
      publication.paired_gain.worsened !== differences.filter(value => value < 0).length ||
      publication.primary_statistics.mean_bootstrap95[1] <= .05 ||
      publication.paired_gain.mean_bootstrap95[0] >= 0 || publication.paired_gain.mean_bootstrap95[1] <= 0) {
    throw new Error('Spinodal paired/uncertainty record is inconsistent with the published scope');
  }
  const reference = publication.reference_validation;
  if (reference.status !== 'passed' || reference.cases !== 64 || reference.integrations !== 204 ||
      reference.refined_cases.length !== 6 || Object.values(reference.maxima).some(value => !Number.isFinite(value)) ||
      reference.maxima.space_phase >= .01 ||
      reference.maxima.time_phase >= .01 || reference.maxima.space_chemical_positive >= .05 ||
      reference.maxima.time_chemical_positive >= .05 || reference.maxima.mass_drift >= 1e-8 ||
      reference.maxima.energy_increase >= 1e-8) {
    throw new Error('All64 independently qualified local FEM references are required');
  }
  if (publication.maximum_file_bytes !== 1024 ** 2 || publication.maximum_collection_bytes !== 2 * 1024 ** 2 ||
      publication.figures.length !== 3 ||
      JSON.stringify(publication.figures.map(figure => figure.kind).sort()) !== JSON.stringify(['comparison', 'fields', 'native_convergence'])) {
    throw new Error('Unexpected Spinodal publication asset collection');
  }
  let total = 0;
  for (const figure of publication.figures) {
    for (const kind of ['png', 'pdf']) {
      const name = `confined_ch2d_online_${figure.kind}.${kind}`;
      if (figure[kind] !== `assets/pino-spinodal-online/${name}`) throw new Error('Unexpected Spinodal asset path');
      const bytes = await readFile(join(root, '..', figure[kind]));
      const hash = createHash('sha256').update(bytes).digest('hex');
      if (bytes.length !== figure.bytes[kind] || hash !== figure.sha256[kind] || bytes.length >= publication.maximum_file_bytes) {
        throw new Error(`Spinodal asset differs from its verified source: ${name}`);
      }
      total += bytes.length;
      await writeFile(join(assets, name), bytes);
    }
  }
  if (total !== publication.total_bytes || total >= publication.maximum_collection_bytes) {
    throw new Error('Spinodal asset collection exceeds its separate2MiB budget');
  }
}
