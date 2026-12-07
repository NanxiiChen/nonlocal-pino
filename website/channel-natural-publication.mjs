import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const fields = ['phi', 'velocity', 'pressure', 'chemical'];
const methods = ['nonlocal', 'local_ad', 'fem'];
const digest = data => createHash('sha256').update(data).digest('hex');
const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;

// These publication CSVs contain only identifiers, short labels and scalar measurements.
function csvRows(data) {
  const [header, ...lines] = data.toString().trimEnd().split(/\r?\n/);
  const keys = header.split(',');
  return lines.map(line => {
    const values = line.split(',');
    assert.equal(values.length, keys.length, `Invalid publication CSV row: ${line}`);
    return Object.fromEntries(keys.map((key, i) => [key, values[i]]));
  });
}

function close(actual, expected, label) {
  assert.ok(Number.isFinite(actual) && Number.isFinite(expected) && Math.abs(actual - expected) < 1e-10,
    `${label}: expected ${expected}, found ${actual}`);
}

function indexed(rows, key, count) {
  const entries = new Map(rows.map(row => [key(row), row]));
  assert.equal(rows.length, count, 'Unexpected number of published observations');
  assert.equal(entries.size, count, 'Duplicate ID in published observations');
  return entries;
}

export async function publishChannelNaturalAssets(root, assets) {
  const repo = join(root, '..');
  const source = join(repo, 'assets/channel-natural64');
  const artifact = name => readFile(join(repo, 'artifacts', name));
  const reportName = 'channel_natural_neumann20k.json';
  const [reportData, originalData, oldViolin, fieldManifest, comparisonManifest, pairs] = await Promise.all([
    artifact(reportName), artifact('channel_three_method64.json'),
    readFile(join(repo, 'assets/pino-case-coverage/phase-error-violins.csv')),
    readFile(join(source, 'channel-natural-fields.json')), readFile(join(source, 'comparison-figures.json')),
    readFile(join(source, 'paired-heldout64.csv')),
  ]);
  const study = JSON.parse(reportData);
  const original = JSON.parse(originalData);
  const figures = JSON.parse(fieldManifest);
  const comparison = JSON.parse(comparisonManifest);
  assert.equal(study.iterations, 20000);
  assert.equal(study.heldout_overlap, 0);
  assert.equal(figures.step, study.iterations);
  assert.equal(figures.seed, study.seed);
  assert.equal(figures.checkpoint_sha256, study.checkpoint_sha256);
  assert.equal(comparison.checkpoint_sha256.nonlocal, study.checkpoint_sha256);
  for (const arm of original.arms.filter(arm => arm.method !== 'nonlocal')) {
    assert.equal(comparison.checkpoint_sha256[arm.method], arm.checkpoint_sha256);
  }
  assert.equal(figures.reference_manifest_sha256, digest(originalData));
  assert.equal(digest(pairs), study.evidence_sha256_relative_to_study['final64/paired-heldout64.csv']);

  const publications = new Map([
    [reportName, reportData], ['channel-natural-fields.json', fieldManifest],
    ['comparison-figures.json', comparisonManifest], ['paired-heldout64.csv', pairs],
  ]);
  const fieldFiles = ['channel-natural-ranked64.pdf', 'channel-natural-ranked64.png',
    'channel-natural-ranked64.csv', 'channel-natural-midpass24.pdf', 'channel-natural-midpass24.png'];
  const comparisonFiles = ['channel-natural-convergence', 'channel-natural-distribution64', 'phase-error-violins']
    .flatMap(stem => ['pdf', 'png', 'csv'].map(ext => `${stem}.${ext}`)).concat('phase-error-violins.json');
  assert.deepEqual(Object.keys(figures.outputs).sort(), fieldFiles.sort());
  assert.deepEqual(Object.keys(comparison.outputs).sort(), comparisonFiles.sort());
  await Promise.all([...fieldFiles, ...comparisonFiles].map(async name => {
    const bytes = await readFile(join(source, name));
    const hash = fieldFiles.includes(name) ? figures.outputs[name] : comparison.outputs[name].sha256;
    assert.equal(digest(bytes), hash, `Publication hash mismatch for ${name}`);
    publications.set(name, bytes);
  }));

  const paired = indexed(csvRows(pairs), row => `${row.draw_id}/${row.field}`, 64 * fields.length);
  const scores = indexed(csvRows(publications.get('channel-natural-distribution64.csv')),
    row => `${row.draw_id}/${row.method}`, 64 * methods.length);
  const ranks = indexed(csvRows(publications.get('channel-natural-ranked64.csv')), row => +row.draw_id, 64);
  const sorted = [...ranks.values()].sort((a, b) => a.phase_relative_l2 - b.phase_relative_l2 || a.draw_id - b.draw_id);
  assert.equal(original.sample_count, 64);
  const ids = original.references.map(item => item.draw_id);
  assert.deepEqual(ids, Array.from({ length: 64 }, (_, i) => i + 3));
  assert.deepEqual(comparison.draw_ids, ids);
  assert.deepEqual(comparison.fields, fields);
  const controls = new Map(original.arms.map(arm => [arm.method, indexed(arm.cases, row => row.draw_id, 64)]));
  for (const [i, id] of ids.entries()) {
    const rank = ranks.get(id);
    assert.equal(+rank.sample_number, i + 1);
    assert.equal(+rank.rank, sorted.indexOf(rank) + 1, `Phase rank for draw ${id}`);
    for (const field of fields) {
      const pair = paired.get(`${id}/${field}`);
      assert.equal(+pair.sample_number, i + 1);
      close(+pair.baseline_pct, 100 * controls.get('nonlocal').get(id).errors[field], `Explicit ${id}/${field}`);
      close(+pair.change_pp, pair.candidate_pct - pair.baseline_pct, `Paired change ${id}/${field}`);
      for (const method of methods) {
        const row = scores.get(`${id}/${method}`);
        assert.equal(+row.sample_number, i + 1);
        const expected = method === 'nonlocal' ? +pair.candidate_pct / 100 : controls.get(method).get(id).errors[field];
        close(+row[`${field}_relative_l2`], expected, `Distribution ${id}/${method}/${field}`);
      }
    }
    close(+rank.phase_relative_l2, +paired.get(`${id}/phi`).candidate_pct / 100, `Ranked phase ${id}`);
    close(+rank.terminal_phase_relative_l2, +rank.phase_relative_l2_t6, `Final frame ${id}`);
    close(+rank.t4_phase_relative_l2, +rank.phase_relative_l2_t4, `Mid-passage frame ${id}`);
  }
  for (const field of fields) {
    const rows = ids.map(id => paired.get(`${id}/${field}`));
    const summary = study.heldout_statistics[field];
    close(mean(rows.map(row => +row.candidate_pct)), summary.candidate_mean_pct, `Natural mean ${field}`);
    close(mean(rows.map(row => +row.baseline_pct)), summary.baseline_mean_pct, `Explicit mean ${field}`);
    assert.equal(rows.filter(row => +row.change_pp < 0).length, summary.improved_geometries);
    for (const method of methods) {
      const column = ids.map(id => +scores.get(`${id}/${method}`)[`${field}_relative_l2`]);
      close(mean(column), comparison.heldout_mean[method][field], `Published mean ${method}/${field}`);
    }
  }
  close(mean(sorted.map(row => +row.phase_relative_l2)), figures.ranked.mean_phase_relative_l2, 'Gallery mean phase');
  close(mean(sorted.map(row => +row.terminal_phase_relative_l2)), figures.ranked.mean_terminal_phase_relative_l2,
    'Gallery mean final phase');
  close(mean(sorted.map(row => +row.t4_phase_relative_l2)), figures.ranked.mean_t4_phase_relative_l2,
    'Gallery mean mid-passage phase');
  assert.deepEqual(figures.ranked.selected.map(row => row.rank), [1, 32, 64]);
  for (const panel of figures.ranked.selected) {
    const row = sorted[panel.rank - 1];
    assert.equal(panel.draw_id, +row.draw_id);
    assert.equal(panel.sample_number, +row.sample_number);
    close(panel.phase_relative_l2, +row.phase_relative_l2, `Ranked figure, draw ${row.draw_id}`);
    figures.ranked.times.forEach((t, j) => close(panel.panel_relative_l2[j], +row[`phase_relative_l2_t${t}`],
      `Ranked frame, draw ${row.draw_id} time ${t}`));
  }
  assert.deepEqual(figures.gallery.draw_ids, ids.slice(0, 24));
  assert.equal(figures.gallery.time, 4);
  figures.gallery.draw_ids.forEach((id, i) => close(figures.gallery.t4_phase_relative_l2[i],
    +ranks.get(id).t4_phase_relative_l2, `Gallery at t=4 for draw ${id}`));

  const old = csvRows(oldViolin);
  const violin = indexed(csvRows(publications.get('phase-error-violins.csv')), row => `${row.case}/${row.sample_id}`, 320);
  for (const item of old) {
    const row = violin.get(`${item.case}/${item.sample_id}`);
    const expected = item.case === 'Two-phase channel' ? ranks.get(+item.sample_id).phase_relative_l2 : item.phase_relative_l2;
    close(+row.phase_relative_l2, +expected, `Five-case distribution ${item.case}/${item.sample_id}`);
  }
  const dev = indexed(csvRows(publications.get('channel-natural-convergence.csv')),
    row => `${row.step}/${row.method}`, 41 * methods.length);
  assert.equal(study.development.geometry_count, 1);
  assert.deepEqual(comparison.development_steps, Array.from({ length: 41 }, (_, i) => i * 500));
  for (const entry of study.development.matched_steps) {
    const key = `${entry.field}_relative_l2`;
    close(+dev.get(`${entry.step}/nonlocal`)[key], entry.candidate_pct / 100,
      `Development ${entry.step}/${entry.field}`);
    for (const method of ['local_ad', 'fem']) {
      assert.ok(+dev.get(`${entry.step}/${method}`)[key] > 0, `Development ${entry.step}/${method}/${entry.field}`);
    }
  }

  const target = join(assets, 'channel-natural64');
  await mkdir(target, { recursive: true });
  await Promise.all([...publications].map(([name, data]) => writeFile(join(target, name), data)));
}
