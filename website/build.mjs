import { copyFile, mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import MarkdownIt from 'markdown-it';
import { publishTimeDerivativeAssets } from './time-derivative-assets.mjs';
import { publishMeltingFdAssets } from './melting-fd-assets.mjs';
import { publishSpinodalAssets } from './spinodal-publication.mjs';
import { publishChannelNaturalAssets } from './channel-natural-publication.mjs';
import { katex } from '@mdit/plugin-katex';

const root = import.meta.dirname;
const output = join(root, 'dist');
const repository = 'https://github.com/NanxiiChen/nonlocal-pino';

const pages = [
  { slug: 'index', title: 'Nonlocal physics‑informed neural operators', label: 'Overview', group: 'Report' },
  { slug: 'architecture', title: 'Conditional operator architecture', label: 'Architecture', group: 'Method' },
  { slug: 'spatial-calculus', title: 'Nonlocal spatial calculus', label: 'Spatial calculus', group: 'Method' },
  { slug: 'training', title: 'Training and validation', label: 'Training & validation', group: 'Method' },
  { slug: 'ice-melting', title: 'Ice melting', label: 'Ice melting', group: 'Case studies', number: '01', source: 'icemelting3d', badge: '3D / Random initial field' },
  { slug: 'electropolish', title: 'Electropolish', label: 'Electropolish', group: 'Case studies', number: '02', source: 'electropolish2d', badge: '2D / Random initial field' },
  { slug: 'spinodal', title: 'Confined spinodal decomposition', label: 'Spinodal decomposition', group: 'Case studies', number: '03', source: 'confined_ch2d', badge: '2D / Random geometry' },
  { slug: 'two-phase-flow', title: 'Two-phase channel flow', label: 'Two-phase flow', group: 'Case studies', number: '04', source: 'channel_nsch2d', badge: '2D / Random geometry' },
  { slug: 'particle-corrosion', title: 'Ceramic-particle corrosion', label: 'Ceramic-particle corrosion', group: 'Case studies', number: '05', source: 'particle_corrosion2d', badge: '2D / Random geometry' },
];

const markdown = new MarkdownIt({ html: true }).use(katex, {
  delimiters: 'all',
  throwOnError: true,
  output: 'htmlAndMathml',
});
const escape = markdown.utils.escapeHtml;
markdown.renderer.rules.table_open = () => '<div class="table-scroll" tabindex="0"><table>\n';
markdown.renderer.rules.table_close = () => '</table></div>\n';

markdown.core.ruler.push('chapter_headings', state => {
  const sections = [];
  for (const [index, token] of state.tokens.entries()) {
    if (token.type !== 'heading_open' || token.tag !== 'h2') continue;
    const title = state.tokens[index + 1].content;
    const id = title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
    if (!id || sections.some(section => section.id === id)) {
      throw new Error(`Duplicate or empty chapter anchor for ${title}`);
    }
    token.attrSet('id', id);
    sections.push({ id, title });
  }
  state.env.sections = sections;
});

function navigation(current) {
  return ['Report', 'Method', 'Case studies'].map(group => `
    <div class="nav-group"><p class="eyebrow">${group}</p>
    ${pages.filter(page => page.group === group).map(page => `
      <a href="${page.slug}.html"${page === current ? ' aria-current="page"' : ''}>
        ${page.number ? `<span class="nav-number" aria-hidden="true">${page.number}</span>` : ''}${escape(page.label)}
      </a>`).join('')}</div>`).join('');
}

function renderPage(page, index, body, sections) {
  const title = escape(page.title);
  const nav = navigation(page);
  const previous = pages[index - 1];
  const next = pages[index + 1];
  const category = page.number ? `Case ${page.number} <span class="slash">/</span> ${page.badge}` : `${page.group} <span class="slash">/</span> Technical report`;
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="${title} · Nonlocal PINO technical report">
  <title>${title} · Nonlocal PINO</title>
  <link rel="stylesheet" href="assets/vendor/katex.min.css">
  <link rel="stylesheet" href="assets/report.css">
</head>
<body class="${page.slug === 'index' ? 'overview' : 'chapter'}">
  <a class="skip-link" href="#main">Skip to content</a>
  <header class="mast"><div class="mast-inner">
    <a class="brand" href="index.html"><span class="brand-symbol" aria-hidden="true">∴</span> Nonlocal PINO</a>
    <span class="mast-title">Technical report</span>
    <a class="repo-link" href="${repository}">Repository <span aria-hidden="true">↗</span></a>
  </div></header>
  <div class="layout">
    <aside class="sidebar">
      <nav class="desktop-nav" aria-label="Report chapters">${nav}</nav>
      <details class="mobile-nav"><summary>Report chapters</summary><nav aria-label="Report chapters">${nav}</nav></details>
    </aside>
    <main id="main" tabindex="-1">
      <div class="chapter-head"><p class="eyebrow">${category}</p><h1>${title}</h1></div>
      ${sections.length ? `<nav class="contents" aria-label="On this page"><span class="eyebrow">On this page</span>${sections.map(section => `<a href="#${section.id}">${escape(section.title)}</a>`).join('')}</nav>` : ''}
      <article class="report-body">${body}</article>
      <nav class="pagination" aria-label="Adjacent chapters">
        ${previous ? `<a href="${previous.slug}.html"><span class="eyebrow">← Previous</span>${escape(previous.label)}</a>` : ''}
        ${next ? `<a href="${next.slug}.html"><span class="eyebrow">Next →</span>${escape(next.label)}</a>` : ''}
      </nav>
      <footer class="footer"><span>Nonlocal PINO · Technical report</span><a href="#main">Back to top ↑</a></footer>
    </main>
  </div>
</body>
</html>
`;
}

const rendered = await Promise.all(pages.map(async (page, index) => {
  const source = await readFile(join(root, 'content', `${page.slug}.md`), 'utf8');
  const env = {};
  try {
    return [page.slug, renderPage(page, index, markdown.render(source, env), env.sections)];
  } catch (error) {
    throw new Error(`Could not render content/${page.slug}.md`, { cause: error });
  }
}));

const assets = join(output, 'assets');
const vendor = join(assets, 'vendor');
await mkdir(join(vendor, 'fonts'), { recursive: true });
await copyFile(join(root, 'report.css'), join(assets, 'report.css'));
await copyFile(join(root, 'architecture.svg'), join(assets, 'architecture.svg'));
for (const kind of ['png', 'pdf']) {
  await copyFile(join(root, '..', 'assets', 'pino-architecture', `pino_master_figure.${kind}`),
    join(assets, `architecture.${kind}`));
}
await copyFile(join(root, 'spatial-neighborhood.svg'), join(assets, 'spatial-neighborhood.svg'));
for (const extension of ['png', 'pdf', 'csv']) {
  const name = `thin-baffle-wall-treatment.${extension}`;
  await copyFile(join(root, '..', 'assets', 'pino-studies', name), join(assets, name));
}
const baffleVisibility = 'thin-baffle-visibility';
await mkdir(join(assets, baffleVisibility), { recursive: true });
for (const name of ['thin-baffle-visibility.png', 'thin-baffle-visibility.pdf',
  'mass_exchange.csv', 'endpoints.csv', 'reference.csv']) {
  await copyFile(join(root, '..', 'assets', 'pino-studies', baffleVisibility, name),
    join(assets, baffleVisibility, name));
}

const horizonStudy = 'electropolish-horizon';
const horizonAssets = {
  'case_ii_sensitivity.pdf': '14374d0721e6d6b606ff83b70adb05c8f4d14ad5bdfc6463132ace59e997d131',
  'case_ii_sensitivity.png': '38c67d99e7e7ef295d5dd0fa013831486c4f120926b0ec49f0cde445667ce9d7',
  'sensitivity.csv': '48934e09189781f1dccc0ba5bfa03d5b6ee804e5cf8e0b60cb8dcbe1f22636db',
  'scores.csv': '1378fbdc2b0a78e5da31bddd7d47910b83bdc028092ec387b4f306c9f72b4fe1',
};
await mkdir(join(assets, horizonStudy), { recursive: true });
for (const [name, sha] of Object.entries(horizonAssets)) {
  const data = await readFile(join(root, '..', 'assets', 'pino-studies', horizonStudy, name));
  if (createHash('sha256').update(data).digest('hex') !== sha) {
    throw new Error(`Electropolish horizon study differs from the reviewed version: ${name}`);
  }
  await writeFile(join(assets, horizonStudy, name), data);
}

const spatialPhaseErrors = 'spatial-method-phase-errors';
const spatialPhaseTarget = join(assets, spatialPhaseErrors);
const spatialComparison = 'pino_spatial_phase_error_distributions';
const nonlocalOverview = 'phase-error-violins';
await mkdir(spatialPhaseTarget, { recursive: true });
for (const stem of [spatialComparison, nonlocalOverview]) {
  for (const extension of ['png', 'pdf', 'csv']) {
    const name = `${stem}.${extension}`;
    await copyFile(join(root, '..', 'assets', 'pino-studies', spatialPhaseErrors, name),
      join(spatialPhaseTarget, name));
  }
}
const spatialCases = new Map([
  ['icemelting3d', 'Ice melting'], ['electropolish2d', 'Electropolish'],
  ['confined_ch2d', 'Confined Spinodal'], ['channel_nsch2d', 'Two-phase channel'],
  ['particle_corrosion2d', 'Ceramic corrosion'],
]);
const spatialNonlocal = new Map();
const benchmarkScores = new Map([...spatialCases.keys()].map(example => [example, []]));
const comparisonCsv = await readFile(join(spatialPhaseTarget, `${spatialComparison}.csv`), 'utf8');
for (const row of comparisonCsv.trimEnd().split(/\r?\n/).slice(1)) {
  const [example, id, method, step, , error] = row.split(',');
  if (method !== 'nonlocal') continue;
  const key = `${spatialCases.get(example)}/${id}`;
  if (!spatialCases.has(example) || spatialNonlocal.has(key) || !Number.isFinite(+error) || +error <= 0) {
    throw new Error(`Invalid spatial Nonlocal phase error: ${row}`);
  }
  spatialNonlocal.set(key, error);
  benchmarkScores.get(example).push({ id: Number(id), step: Number(step), error: Number(error) });
}
if (spatialNonlocal.size !== 320) throw new Error('Expected 320 Nonlocal spatial comparison scores');
const selectedOverviewCsv = await readFile(join(spatialPhaseTarget, `${nonlocalOverview}.csv`), 'utf8');
for (const row of selectedOverviewCsv.trimEnd().split(/\r?\n/).slice(1)) {
  const [label, id, error] = row.split(',');
  const key = `${label}/${id}`;
  if (spatialNonlocal.get(key) !== error) throw new Error(`Nonlocal phase figures disagree for ${key}`);
  spatialNonlocal.delete(key);
}
if (spatialNonlocal.size !== 0) throw new Error('The Nonlocal overview omits spatial comparison scores');

const coverage = join(assets, 'case-coverage');
await mkdir(coverage, { recursive: true });
const coverageFiles = [
  ['pino-case-coverage', ['ceramic-evolution', 'spinodal-evolution'], ['png', 'pdf']],
  ['pino-case-coverage', ['icemelting3d-solid-fraction', 'electropolish2d-interface-evolution',
    'spinodal-terminal24', 'channel-midpass', 'channel-midpass24-predictions',
    'channel-ranked24', 'channel-ranked64', 'channel-midpass24-fem-overlay', 'phase-error-violins'], ['png', 'pdf', 'csv']],
  ['pino-case-coverage', ['channel-centroids'], ['csv']],
  ['pino-case-coverage', ['channel-test-extension', 'channel-midpass24-predictions', 'icemelting3d-solid-fraction',
    'electropolish2d-interface-evolution', 'channel-ranked24', 'channel-midpass24-fem-overlay',
    'channel-midpass24-fem-overlay-validation', 'channel-test64', 'channel-ranked64',
    'channel-heldout64-validation', 'phase-error-violins'], ['json']],
  ['pino-case-coverage', ['icemelting3d-phase-errors', 'electropolish2d-phase-errors'], ['png', 'pdf', 'json']],
  ['pino-case-coverage', ['icemelting3d-terminal24', 'electropolish2d-terminal24'], ['png', 'pdf', 'csv', 'json']],
  ['pino-case-coverage', ['icemelting3d-phase-errors', 'electropolish2d-phase-errors',
    'spinodal-errors'], ['csv']],
  ['pino-case-coverage', ['channel_nsch2d_phase_errors'], ['pdf', 'csv']],
  ['ceramic-full64', ['ceramic_fronts24'], ['png', 'pdf']],
  ['ceramic-full64', ['front_figure'], ['json']],
  ['ceramic-full64', ['front_samples', 'front_selection', 'case_errors'], ['csv']],
];
for (const [source, stems, extensions] of coverageFiles) {
  for (const stem of stems) {
    for (const ext of extensions) {
      const name = `${stem}.${ext}`;
      await copyFile(join(root, '..', 'assets', source, name), join(coverage, name));
    }
  }
}

// The held-out channel ranking and the five-case distribution use the same trajectories.
const channelAudit = JSON.parse(await readFile(join(coverage, 'channel-heldout64-validation.json'), 'utf8'));
if (channelAudit.status !== 'passed' || channelAudit.sample_count !== 64 ||
    channelAudit.verified_refinement_triples !== 64 || channelAudit.overlaps_in_float32 !== 0) {
  throw new Error('Expected 64 independent, refinement-checked channel references');
}
for (const [name, digest] of [
  ['channel-ranked64.pdf', channelAudit.ranked_pdf_sha256],
  ['channel-ranked64.csv', channelAudit.ranked_csv_sha256],
  ['channel-test64.json', channelAudit.frozen_plan_sha256],
]) {
  const bytes = await readFile(join(coverage, name));
  if (createHash('sha256').update(bytes).digest('hex') !== digest) {
    throw new Error(`Channel figure source differs from its independent audit: ${name}`);
  }
}
const channelScores = new Map();
const rankedCsv = await readFile(join(coverage, 'channel-ranked64.csv'), 'utf8');
for (const row of rankedCsv.trimEnd().split(/\r?\n/).slice(1)) {
  const [, drawId, error] = row.split(',');
  channelScores.set(drawId, Number(error));
}
const violinStats = JSON.parse(await readFile(join(coverage, 'phase-error-violins.json'), 'utf8')).statistics;
const violinSamples = new Map(violinStats.map(({ case: label }) => [label, new Set()]));
const violinCsv = await readFile(join(coverage, 'phase-error-violins.csv'), 'utf8');
for (const row of violinCsv.trimEnd().split(/\r?\n/).slice(1)) {
  const [label, sampleId, score] = row.split(',');
  const samples = violinSamples.get(label);
  const error = Number(score);
  if (!samples || samples.has(sampleId) || !Number.isFinite(error) || error <= 0 ||
      (label === 'Two-phase channel' && channelScores.get(sampleId) !== error)) {
    throw new Error(`Invalid phase-error observation for ${label}, sample ${sampleId}`);
  }
  samples.add(sampleId);
}
if (channelScores.size !== 64 || violinStats.length !== 5 || violinSamples.size !== 5 ||
    !violinSamples.has('Two-phase channel') ||
    violinStats.some(({case: label, n}) => n !== 64 || violinSamples.get(label).size !== n)) {
  throw new Error('Expected five complete 64-sample distributions');
}

const katexRoot = join(root, 'node_modules', 'katex');
const katexDist = join(katexRoot, 'dist');
await copyFile(join(katexDist, 'katex.min.css'), join(vendor, 'katex.min.css'));
await copyFile(join(katexRoot, 'LICENSE'), join(vendor, 'KaTeX-LICENSE.txt'));
const fonts = await readdir(join(katexDist, 'fonts'));
await Promise.all(fonts.map(font => copyFile(join(katexDist, 'fonts', font), join(vendor, 'fonts', font))));

// Keep the original ranked exports available to current and historical sections.
const manifest = JSON.parse(await readFile(join(root, '..', 'artifacts', 'pino_main_figures.json'), 'utf8'));
const casePages = pages.filter(page => page.source);
if (manifest.schema !== 'pino_main_publication_v2' ||
    manifest.figures.length !== casePages.length ||
    new Set(manifest.figures.map(figure => figure.example)).size !== casePages.length) {
  throw new Error('Expected one approved publication figure per case chapter');
}
let figureBytes = 0;
for (const { source } of casePages) {
  const figure = manifest.figures.find(record => record.example === source);
  if (!figure) throw new Error(`Missing publication figure: ${source}`);
  if (source === 'icemelting3d' &&
      (figure.reference_kind !== 'Independent local finite differences (FD128)' || figure.cohort_count !== 64)) {
    throw new Error('Expected the current Melting FD figure on 64 ellipsoids');
  }
  if (!Number.isInteger(figure.cohort_count) || figure.cohort_count < 3 ||
      figure.samples.length !== 3 || new Set(figure.samples).size !== 3 ||
      figure.phase_errors.length !== 3 ||
      figure.phase_errors.some((value, i) => !Number.isFinite(value) || value < 0 ||
        (i > 0 && value < figure.phase_errors[i - 1]))) {
    throw new Error(`Invalid phase-error-ranked selection for ${source}`);
  }
  for (const kind of ['png', 'pdf']) {
    if (figure[kind] !== `assets/pino-main/${source}.${kind}`) {
      throw new Error(`Unexpected publication asset path for ${source}.${kind}`);
    }
    const data = await readFile(join(root, '..', figure[kind]));
    if (data.length !== figure.bytes[kind] || data.length >= manifest.maximum_file_bytes) {
      throw new Error(`Publication asset size differs from its approval: ${figure[kind]}`);
    }
    figureBytes += data.length;
    await writeFile(join(assets, `${source}.${kind}`), data);
  }
  await copyFile(join(root, '..', 'assets', 'pino-setups', `${source}.svg`), join(assets, `${source}-setup.svg`));
}
if (figureBytes >= manifest.maximum_collection_bytes) {
  throw new Error('Publication figure collection exceeds its approved budget');
}

const setupManifest = JSON.parse(await readFile(join(root, '..', 'artifacts', 'pino_setup_figures.json'), 'utf8'));
if (setupManifest.schema !== 'pino_setup_publication_v1' ||
    setupManifest.figures.length !== casePages.length ||
    new Set(setupManifest.figures.map(figure => figure.example)).size !== casePages.length) {
  throw new Error('Expected one approved setup figure per case chapter');
}
let setupBytes = 0;
for (const { source } of casePages) {
  const figure = setupManifest.figures.find(record => record.example === source);
  if (!figure) throw new Error(`Missing setup figure: ${source}`);
  for (const kind of ['png', 'pdf']) {
    if (figure[kind] !== `assets/pino-setups/${source}.${kind}`) {
      throw new Error(`Unexpected setup asset path for ${source}.${kind}`);
    }
    const data = await readFile(join(root, '..', figure[kind]));
    if (data.length !== figure.bytes[kind] || data.length >= setupManifest.maximum_file_bytes) {
      throw new Error(`Setup asset size differs from its approval: ${figure[kind]}`);
    }
    setupBytes += data.length;
    await writeFile(join(assets, `${source}-setup.${kind}`), data);
  }
}
if (setupBytes >= setupManifest.maximum_collection_bytes) {
  throw new Error('Setup figure collection exceeds its approved budget');
}

const ceramic = JSON.parse(await readFile(join(root, '..', 'artifacts', 'ceramic_fem_comparison_publication.json'), 'utf8'));
if (ceramic.schema !== 'ceramic_fem_comparison_publication_v1' ||
    ceramic.test_samples !== 64 || ceramic.checkpoint_step !== 20000 || ceramic.arms.length !== 3) {
  throw new Error('Expected the approved three-method final64 ceramic comparison');
}
for (const kind of ['png', 'pdf']) {
  const name = `particle_corrosion2d_fem_distribution.${kind}`;
  if (ceramic.figure[kind] !== `assets/pino-studies/${name}`) {
    throw new Error(`Unexpected ceramic comparison asset: ${kind}`);
  }
  const data = await readFile(join(root, '..', ceramic.figure[kind]));
  if (data.length !== ceramic.bytes[kind] || data.length >= ceramic.maximum_file_bytes) {
    throw new Error(`Ceramic comparison asset differs from its approval: ${kind}`);
  }
  await writeFile(join(assets, name), data);
}

const ceramicComponents = JSON.parse(await readFile(join(root, '..', 'artifacts', 'ceramic_component_comparison_figures.json'), 'utf8'));
if (ceramicComponents.schema !== 'ceramic_component_comparison_publication_v1' ||
    ceramicComponents.test_samples !== 64 || ceramicComponents.development_samples !== 4 ||
    ceramicComponents.checkpoint_step !== 20000 || ceramicComponents.figures.length !== 2 ||
    JSON.stringify(ceramicComponents.convergence_steps) !== JSON.stringify(Array.from({length: 21}, (_, i) => i * 1000))) {
  throw new Error('Expected ceramic two-component, three-method final64/development4 figures');
}
let ceramicComponentBytes = 0;
for (const figure of ceramicComponents.figures) {
  if (!['convergence', 'distribution'].includes(figure.kind)) throw new Error('Unknown ceramic component figure');
  for (const kind of ['png', 'pdf']) {
    const name = `particle_corrosion2d_component_${figure.kind}.${kind}`;
    if (figure[kind] !== `assets/pino-studies/${name}`) throw new Error('Unexpected ceramic component path');
    const data = await readFile(join(root, '..', figure[kind]));
    if (data.length !== figure.bytes[kind] || data.length >= ceramicComponents.maximum_file_bytes) {
      throw new Error(`Ceramic component figure differs from its record: ${name}`);
    }
    ceramicComponentBytes += data.length;
    await writeFile(join(assets, name), data);
  }
}
if (ceramicComponentBytes !== ceramicComponents.collection_bytes ||
    ceramicComponentBytes >= ceramicComponents.maximum_collection_bytes) {
  throw new Error('Ceramic component figures exceed their recorded size/budget');
}

const channel = JSON.parse(await readFile(join(root, '..', 'artifacts', 'channel_fem_comparison_publication.json'), 'utf8'));
if (channel.schema !== 'channel_fem_comparison_publication_v3' ||
    channel.test_samples !== 3 || channel.development_samples !== 1 ||
    channel.convergence_interval !== 'approximate_pointwise95_trend_bootstrap' ||
    JSON.stringify(channel.convergence_steps) !== JSON.stringify(Array.from({length: 41}, (_, i) => i * 500)) ||
    channel.checkpoint_step !== 20000 || channel.figures.length !== 2 ||
    new Set(channel.figures.map(figure => figure.kind)).size !== 2) {
  throw new Error('Expected the approved development trend and reserved-three violin comparison');
}
let channelBytes = 0;
for (const figure of channel.figures) {
  if (!['convergence', 'distribution'].includes(figure.kind)) {
    throw new Error(`Unexpected channel figure: ${figure.kind}`);
  }
  for (const kind of ['png', 'pdf']) {
    const name = `channel_nsch2d_fem_${figure.kind}.${kind}`;
    if (figure[kind] !== `assets/pino-studies/${name}`) {
      throw new Error(`Unexpected channel comparison path: ${figure[kind]}`);
    }
    const data = await readFile(join(root, '..', figure[kind]));
    if (data.length !== figure.bytes[kind] || data.length >= channel.maximum_file_bytes) {
      throw new Error(`Channel comparison asset differs from its approval: ${name}`);
    }
    channelBytes += data.length;
    await writeFile(join(assets, name), data);
  }
}
if (channelBytes !== channel.total_bytes || channelBytes >= channel.maximum_collection_bytes) {
  throw new Error('Channel comparison collection exceeds its approved budget');
}

const methodAuditName = 'channel_three_method64_validation.json';
const methodAuditData = await readFile(join(root, '..', 'artifacts', methodAuditName));
const methodAudit = JSON.parse(methodAuditData);
if (methodAudit.status !== 'passed' || methodAudit.geometries !== 64 ||
    methodAudit.checkpoints !== 3 || methodAudit.verified_field_errors !== 768) {
  throw new Error('Expected verified final scores for three methods and four fields on 64 channels');
}
const channelFigure = 'channel_nsch2d_three_method_distribution64';
const channelEvaluation = 'channel_three_method64.json';
for (const [kind, source] of Object.entries({
  evaluation: `artifacts/${channelEvaluation}`,
  csv: `assets/pino-studies/${channelFigure}.csv`,
  pdf: `assets/pino-studies/${channelFigure}.pdf`,
  png: `assets/pino-studies/${channelFigure}.png`,
})) {
  const record = methodAudit.outputs[kind];
  const data = await readFile(join(root, '..', source));
  if (source !== record.path || data.length !== record.bytes ||
      createHash('sha256').update(data).digest('hex') !== record.sha256) {
    throw new Error(`64-channel three-method output differs from its audit: ${source}`);
  }
  await writeFile(join(assets, source.split('/').at(-1)), data);
}
await writeFile(join(assets, methodAuditName), methodAuditData);
await publishChannelNaturalAssets(root, assets);

const tableName = 'table1-phase-benchmarks.csv';
await copyFile(join(root, '..', 'assets', 'pino-studies', spatialPhaseErrors, tableName),
  join(spatialPhaseTarget, tableName));
const tableCsv = await readFile(join(spatialPhaseTarget, tableName), 'utf8');
const tableRows = new Map(tableCsv.trimEnd().split(/\r?\n/).slice(1).map(line => {
  const [id, , , pooled, terminal, , reference, n, step, checkpoint] = line.split(',');
  return [id, { pooled: Number(pooled), terminal: Number(terminal), reference,
    n: Number(n), step: Number(step), checkpoint }];
}));
const benchmark = JSON.parse(await readFile(join(root, '..', 'artifacts', 'pino_best_nonlocal_table_main.json'), 'utf8'));
// The main and companion receipts must describe the same trained model.
// Only use checked-in files here so the build needs no training directory.
const companions = new Map([
  ['icemelting3d', ['icemelting3d-terminal24', 'icemelting3d-solid-fraction', 'icemelting3d-phase-errors']],
  ['electropolish2d', ['electropolish2d-terminal24', 'electropolish2d-interface-evolution', 'electropolish2d-phase-errors']],
  ['particle_corrosion2d', ['front_figure']],
]);
async function checkCompanions(row, scores) {
  const names = companions.get(row.example);
  const ceramic = row.example === 'particle_corrosion2d';
  const receipts = await Promise.all(names.map(async stem =>
    JSON.parse(await readFile(join(coverage, `${stem}.json`), 'utf8'))));
  for (const [i, receipt] of receipts.entries()) {
    if (receipt.checkpoint !== row.checkpoint || receipt.checkpoint_sha256 !== row.checkpoint_sha256 ||
        receipt.checkpoint_step !== row.checkpoint_step) {
      throw new Error(`Companion ${names[i]} differs from the featured weights`);
    }
  }
  const ids = ceramic ? receipts[0].panels.map(panel => panel.test_id) : receipts[0].sample_ids;
  const csv = await readFile(join(coverage, ceramic ? 'front_samples.csv' : `${names[0]}.csv`), 'utf8');
  const [header, ...rows] = csv.trimEnd().split(/\r?\n/);
  const fields = header.split(',');
  const idColumn = fields.indexOf(ceramic ? 'test_id' : 'sample_id');
  const errorColumn = fields.indexOf('phase_relative_l2');
  if (ids.length !== 24 || new Set(ids).size !== 24 || rows.length !== 24 || rows.some((line, i) => {
    const values = line.split(',');
    const error = Number(values[errorColumn]);
    const score = scores.get(ids[i]);
    return Number(values[0]) !== i + 1 || Number(values[idColumn]) !== ids[i] || !score ||
      !Number.isFinite(error) || Math.abs(error - score.terminal) > 1e-13;
  })) {
    throw new Error(`Terminal gallery sample or error mismatch for ${row.example}`);
  }
  if (!ceramic) {
    const errors = await readFile(join(coverage, `${row.example}-phase-errors.csv`), 'utf8');
    const rows = errors.trimEnd().split(/\r?\n/).slice(1);
    if (rows.length !== 64 || rows.some((line, i) => {
      const [id, pooledPercent, terminal] = line.split(',').map(Number);
      const score = row.scores[i];
      return id !== score.id || pooledPercent !== score.pooled * 100 || terminal !== score.terminal;
    })) {
      throw new Error(`Per-sample scores disagree with the featured model for ${row.example}`);
    }
  }
}
const chapterHtml = new Map(rendered);
if (benchmark.schema !== 'pino_best_nonlocal_website_v1' || tableRows.size !== 5 ||
    benchmark.rows.length !== 5 || new Set(benchmark.rows.map(row => row.example)).size !== 5) {
  throw new Error('Expected one Table 1 and gallery record per benchmark');
}
for (const row of benchmark.rows) {
  const scores = benchmarkScores.get(row.example);
  const table = tableRows.get(row.case);
  const recorded = new Map(row.scores.map(score => [score.id, score]));
  if (companions.has(row.example)) await checkCompanions(row, recorded);
  const stamp = `${row.pooled_percent.toFixed(4)}% / ${row.terminal_percent.toFixed(4)}%`;
  if (!scores || scores.length !== 64 || recorded.size !== 64 || row.scores.length !== 64 ||
      !table || row.n !== 64 || table.n !== 64 ||
      table.pooled !== row.pooled_percent || table.terminal !== row.terminal_percent ||
      table.reference !== row.reference || table.checkpoint !== row.checkpoint_sha256 ||
      table.step !== row.checkpoint_step || scores.some(score =>
        score.step !== row.checkpoint_step || recorded.get(score.id)?.pooled !== score.error) ||
      row.scores.some(score => !Number.isFinite(score.terminal) || score.terminal < 0) ||
      Math.abs(100 * scores.reduce((sum, item) => sum + item.error, 0) / 64 - table.pooled) > 1e-12 ||
      Math.abs(100 * row.scores.reduce((sum, item) => sum + item.terminal, 0) / 64 - table.terminal) > 1e-12 ||
      !chapterHtml.get('index').includes(stamp)) {
    throw new Error(`Table 1 does not match the shared Nonlocal scores for ${row.example}`);
  }
  scores.sort((a, b) => a.error - b.error || a.id - b.id);
  if (row.gallery.ranking.length !== 3 || row.gallery.ranking.some((sample, i) => {
    const index = [0, 31, 63][i];
    const expected = scores[index];
    return sample.rank !== index + 1 || sample.id !== expected.id ||
      Math.abs(sample.pooled - expected.error) > 2e-8 + 3e-6 * expected.error ||
      sample.instantaneous.length !== 5 || sample.instantaneous.some(error => !Number.isFinite(error) || error < 0);
  })) {
    throw new Error(`Featured gallery ranking disagrees with the Nonlocal scores for ${row.example}`);
  }
  const page = casePages.find(chapter => chapter.source === row.example);
  for (const kind of ['png', 'pdf']) {
    const gallery = row.gallery.exports[kind];
    const built = await readFile(join(output, gallery.website));
    const chapter = chapterHtml.get(page.slug);
    if (createHash('sha256').update(built).digest('hex') !== gallery.sha256 ||
        !chapter.includes(`"${gallery.website}"`)) {
      throw new Error(`Incorrect featured ${kind.toUpperCase()} export on the ${page.slug} page`);
    }
  }
}

const threeMethod = JSON.parse(await readFile(join(root, '..', 'artifacts', 'pino_three_method_figures.json'), 'utf8'));
const comparisonCases = {
  channel_nsch2d: { budget: 20000, monitor: 1, test: 3, interval: 500 },
  electropolish2d: { budget: 10000, monitor: 64, test: 64, interval: 250 },
  icemelting3d: { budget: 10000, monitor: 64, test: 64, interval: 250 },
  confined_ch2d: { budget: 50000, monitor: 8, test: 8, interval: 500 },
};
if (threeMethod.schema !== 'pino_three_method_publication_v1' ||
    threeMethod.maximum_file_bytes !== 1024 ** 2 ||
    threeMethod.maximum_collection_bytes !== 4 * 1024 ** 2 ||
    !threeMethod.cases.length ||
    new Set(threeMethod.cases.map(record => record.example)).size !== threeMethod.cases.length) {
  throw new Error('Expected unique completed three-method comparison figures');
}
let threeMethodBytes = 0;
for (const record of threeMethod.cases) {
  const expected = comparisonCases[record.example];
  const twoMethod = record.comparison_kind === 'spinodal_nonlocal_fem';
  const methods = twoMethod ? ['nonlocal', 'fem'] : ['nonlocal', 'local_ad', 'fem'];
  const suffix = twoMethod ? 'nonlocal_fem' : 'three_method';
  if ((twoMethod && (record.example !== 'confined_ch2d' ||
      record.omitted_method !== 'local_ad: omitted by user after resource measurement')) ||
      ('comparison_kind' in record && !twoMethod)) {
    throw new Error('Only the declared Spinodal Local AD omission is supported');
  }
  if (!expected || record.budget !== expected.budget ||
      record.monitor_ids.length !== expected.monitor || record.test_ids.length !== expected.test ||
      JSON.stringify(record.steps) !== JSON.stringify(Array.from(
        { length: expected.budget / expected.interval + 1 }, (_, i) => i * expected.interval)) ||
      JSON.stringify(record.arms.map(arm => arm.method)) !== JSON.stringify(methods) ||
      record.figures.length !== 2 || new Set(record.figures.map(figure => figure.kind)).size !== 2) {
    throw new Error(`Incomplete or mismatched comparison: ${record.example}`);
  }
  for (const figure of record.figures) {
    if (!['convergence', 'distribution'].includes(figure.kind)) throw new Error('Unknown three-method figure');
    for (const kind of ['png', 'pdf']) {
      const name = `${record.example}_${suffix}_${figure.kind}.${kind}`;
      if (figure[kind] !== `assets/pino-studies/${name}`) throw new Error(`Unexpected comparison path: ${name}`);
      const data = await readFile(join(root, '..', figure[kind]));
      if (data.length !== figure.bytes[kind] || data.length >= threeMethod.maximum_file_bytes) {
        throw new Error(`Comparison figure differs from its record: ${name}`);
      }
      threeMethodBytes += data.length;
      if (record.example !== 'icemelting3d') await writeFile(join(assets, name), data);
    }
  }
}
if (threeMethodBytes !== threeMethod.collection_bytes || threeMethodBytes >= threeMethod.maximum_collection_bytes) {
  throw new Error('Three-method figures exceed their recorded size/budget');
}

const timeFusion = JSON.parse(await readFile(join(root, '..', 'artifacts', 'pino_time_fusion_figures.json'), 'utf8'));
const fusionClocks = JSON.parse(await readFile(join(root, '..', 'artifacts', 'pino_time_fusion_wall_clock.json'), 'utf8'));
const artifacts = join(root, '..', 'artifacts');
const coreFusion = JSON.parse(await readFile(join(artifacts, 'pino_core_jvp_fusion_figures.json'), 'utf8'));
const optimizedTimeExamples = new Set();
const expected = { electropolish2d: [15000, 61, false], particle_corrosion2d: [20000, 41, true] };
if (coreFusion.status !== 'passed' || coreFusion.schema !== 'pino_core_jvp_fusion_v1' ||
    coreFusion.cases.length !== Object.keys(expected).length) {
  throw new Error('Require both audited optimized temporal-control figures');
}
let bytes = 0;
for (const item of coreFusion.cases) {
  const spec = expected[item.example];
  if (!spec || optimizedTimeExamples.has(item.example) ||
      item.budget !== spec[0] || item.observations !== spec[1] ||
      item.causal !== spec[2] || item.test_count !== 64 ||
      JSON.stringify(item.arms.map(arm => arm.method)) !== JSON.stringify(['decoder_film', 'joint_query']) ||
      item.arms.some(arm => !Number.isFinite(arm.final_mean) || arm.final_mean <= 0 ||
                           !Number.isFinite(arm.cold_seconds) || arm.cold_seconds <= 0)) {
    throw new Error(`Invalid optimized temporal-control record: ${item.example}`);
  }
  optimizedTimeExamples.add(item.example);
  for (const kind of ['png', 'pdf']) {
    const name = `${item.example}_optimized_time_fusion_convergence.${kind}`;
    if (item.figure[kind] !== `assets/pino-studies/${name}`) {
      throw new Error(`Unexpected optimized temporal asset path: ${name}`);
    }
    const data = await readFile(join(root, '..', item.figure[kind]));
    if (data.length !== item.figure.bytes[kind] || data.length >= 1024 ** 2) {
      throw new Error(`Optimized temporal figure differs from its record: ${name}`);
    }
    bytes += data.length;
    await writeFile(join(assets, name), data);
  }
}
for (const kind of ['png', 'pdf']) {
  const name = `film_joint_query_convergence.${kind}`;
  const data = await readFile(join(root, '..', 'assets', 'pino-studies', name));
  if (data.length === 0 || data.length >= 1024 ** 2) {
    throw new Error(`Invalid combined temporal figure size: ${name}`);
  }
  bytes += data.length;
  await writeFile(join(assets, name), data);
}
if (bytes >= 2 * 1024 ** 2) throw new Error('Optimized temporal figures exceed their size budget');
if (fusionClocks.schema !== 'pino_time_fusion_clock_v1' || fusionClocks.status !== 'passed') {
  throw new Error('Qualified cold wall-clock evidence is required for temporal figures');
}
if (timeFusion.schema !== 'pino_time_fusion_publication_v1' ||
    timeFusion.maximum_file_bytes !== 1024 ** 2 ||
    timeFusion.maximum_collection_bytes !== 2 * 1024 ** 2 ||
    new Set(timeFusion.cases.map(record => record.example)).size !== timeFusion.cases.length) {
  throw new Error('Expected unique, reviewed temporal-control figures');
}
let timeFusionBytes = 0;
for (const record of timeFusion.cases) {
  const temporalBudgets = { electropolish2d: [[10000, 15000], 250], icemelting3d: [[10000], 250], particle_corrosion2d: [[20000], 500] };
  const expected = temporalBudgets[record.example];
  if (!expected ||
      record.comparison_kind !== 'time_fusion' || !expected[0].includes(record.budget) ||
      record.monitor_ids.length !== 64 || new Set(record.test_ids).size !== 64 ||
      JSON.stringify(record.monitor_ids) !== JSON.stringify(record.test_ids) ||
      JSON.stringify(record.steps) !== JSON.stringify(Array.from({ length: record.budget / expected[1] + 1 }, (_, i) => i * expected[1])) ||
      JSON.stringify(record.arms.map(arm => arm.method)) !== JSON.stringify(['decoder_film', 'joint_query']) ||
      record.pairing.shared_initial_backbone_equal !== true ||
      record.pairing.all_actual_sampling_arrays_equal !== true ||
      record.pairing.source_bytes_verified !== true || record.figures.length !== 2 ||
      new Set(record.figures.map(figure => figure.kind)).size !== 2) {
    throw new Error(`Incomplete or mismatched temporal control: ${record.example}`);
  }
  if (record.example === 'electropolish2d' && record.budget === 15000 &&
      record.supersedes?.reason !== 'User-requested paired cold15k controls supersede10k study') {
    throw new Error('Electropolish15k requires the explicitly audited replacement of its10k study');
  }
  const clocks = fusionClocks.cases.filter(clock => clock.example === record.example);
  if (record.convergence_axis.kind !== 'cold_wall_time' || clocks.length !== 1 ||
      JSON.stringify(clocks[0].steps) !== JSON.stringify(record.steps)) {
    throw new Error(`Missing cold elapsed axis: ${record.example}`);
  }
  for (const arm of record.arms) {
    const matched = clocks[0].arms.filter(clock => clock.method === arm.method);
    if (matched.length !== 1 || matched[0].run !== arm.run ||
        JSON.stringify(matched[0].elapsed_seconds) !== JSON.stringify(arm.elapsed_seconds) ||
        arm.elapsed_seconds.length !== record.steps.length ||
        arm.elapsed_seconds.some((value, i, all) => !Number.isFinite(value) || value <= 0 || (i && value <= all[i - 1])) ||
        arm.elapsed_seconds.at(-1) !== arm.timing.cold_process_seconds) {
      throw new Error(`Cold elapsed observations differ: ${record.example}/${arm.method}`);
    }
  }
  for (const figure of record.figures) {
    if (!['convergence', 'distribution'].includes(figure.kind)) throw new Error('Unknown temporal figure');
    for (const kind of ['png', 'pdf']) {
      const name = `${record.example}_time_fusion_${figure.kind}.${kind}`;
      if (figure[kind] !== `assets/pino-studies/${name}`) throw new Error(`Unexpected temporal path: ${name}`);
      const data = await readFile(join(root, '..', figure[kind]));
      if (data.length !== figure.bytes[kind] || data.length >= timeFusion.maximum_file_bytes) {
        throw new Error(`Temporal figure differs from its record: ${name}`);
      }
      timeFusionBytes += data.length;
      if (record.example !== 'icemelting3d') await writeFile(join(assets, name), data);
    }
  }
}
if (timeFusionBytes !== timeFusion.collection_bytes || timeFusionBytes >= timeFusion.maximum_collection_bytes) {
  throw new Error('Temporal figures exceed their recorded size/budget');
}

const libraryStudy = JSON.parse(await readFile(join(root, '..', 'artifacts', 'electropolish_library15k_results.json'), 'utf8'));
const libraryCounts = [32, 64, 128, 256, 512];
if (libraryStudy.status !== 'passed' || libraryStudy.schema !== 'electropolish_library15k_v1' ||
    libraryStudy.example !== 'electropolish2d' || libraryStudy.budget !== 15000 ||
    JSON.stringify(libraryStudy.test_ids) !== JSON.stringify(Array.from({ length: 64 }, (_, i) => i)) ||
    JSON.stringify(libraryStudy.counts) !== JSON.stringify(libraryCounts) ||
    JSON.stringify(libraryStudy.fixed.map(record => record.count)) !== JSON.stringify(libraryCounts) ||
    JSON.stringify(libraryStudy.publication.selected_examples) !== JSON.stringify(['electropolish2d']) ||
    libraryStudy.publication.maximum_file_bytes !== 192 * 1024 ||
    libraryStudy.publication.maximum_collection_bytes !== 256 * 1024) {
  throw new Error('The complete reviewed Electropolish-only15k library study is required');
}
for (const record of [...libraryStudy.fixed, libraryStudy.online]) {
  if (record.budget !== 15000 || record.sample_count !== 64 ||
      record.channel_errors.length !== 64 ||
      record.channel_errors.some(row => row.length !== 2 || row.some(v => !Number.isFinite(v) || v <= 0)) ||
      !Number.isFinite(record.mean) || !Number.isFinite(record.sample_std) ||
      !Number.isFinite(record.cold_process_seconds) || record.cold_process_seconds <= 0) {
    throw new Error('Incomplete final15k library endpoint');
  }
}
let libraryBytes = 0;
for (const kind of ['png', 'pdf']) {
  const name = `electropolish2d_library_size_error.${kind}`;
  if (libraryStudy.publication[kind] !== `assets/pino-library-size/${name}`) throw new Error('Unexpected library figure path');
  const data = await readFile(join(root, '..', libraryStudy.publication[kind]));
  if (data.length !== libraryStudy.publication.bytes[kind] || data.length >= libraryStudy.publication.maximum_file_bytes) {
    throw new Error(`Library figure differs from its approval: ${name}`);
  }
  libraryBytes += data.length;
  await writeFile(join(assets, name), data);
}
if (libraryBytes >= libraryStudy.publication.maximum_collection_bytes) throw new Error('Library figure budget exceeded');

// The two-case plot uses the running minimum. Its CSV retains every exact-size score.
const pairedLibraryAssets = {
  'electro_ice_budget.png': '4a819f66edcb5352a781d22af644c791f280f8a80e280453c41cb3f94c38e64e',
  'electro_ice_budget.pdf': '64d8787520afbbc32bf9a718dd210b8116573cba591eb3a70a5df2552cb5f7c2',
  'electro_ice_library_scores.csv': 'ce39730fe0e86cadf6868ec2d45e6cfe62aed402b2a37646ddb9facc64a3a059',
};
for (const [name, sha] of Object.entries(pairedLibraryAssets)) {
  const data = await readFile(join(root, '..', 'assets', 'pino-library-size', name));
  if (createHash('sha256').update(data).digest('hex') !== sha) {
    throw new Error(`Training library comparison differs from the reviewed version: ${name}`);
  }
  await writeFile(join(assets, name), data);
}

const ceramicLibrary = JSON.parse(await readFile(join(root, '..', 'artifacts', 'ceramic_library20k_results.json'), 'utf8'));
if (ceramicLibrary.status !== 'passed' || ceramicLibrary.example !== 'particle_corrosion2d' ||
    ceramicLibrary.budget !== 20000 || ceramicLibrary.seed !== 42 ||
    JSON.stringify(ceramicLibrary.counts) !== JSON.stringify([32, 64, 128, 256]) ||
    JSON.stringify(ceramicLibrary.fixed.map(record => record.count)) !== JSON.stringify([32, 64, 128, 256]) ||
    JSON.stringify(ceramicLibrary.test_ids) !== JSON.stringify(Array.from({ length: 64 }, (_, i) => i)) ||
    ceramicLibrary.publication.visual_review !== 'passed' || ceramicLibrary.rolling_repeat.seed !== 44 ||
    ceramicLibrary.publication.maximum_file_bytes !== 192 * 1024 ||
    ceramicLibrary.publication.maximum_collection_bytes !== 256 * 1024) {
  throw new Error('Require the complete reviewed Ceramic20k library and independent rolling repeat');
}
for (const record of [...ceramicLibrary.fixed, ceramicLibrary.online, ceramicLibrary.rolling_repeat]) {
  if (record.budget !== 20000 || record.sample_count !== 64 || record.channel_errors.length !== 64 ||
      record.channel_errors.some(row => row.length !== 2 || row.some(v => !Number.isFinite(v) || v <= 0)) ||
      !Number.isFinite(record.mean) || !Number.isFinite(record.sample_std) || record.sample_std < 0) {
    throw new Error('Incomplete Ceramic final20k endpoint');
  }
  const samples = record.channel_errors.map(row => (row[0] + row[1]) / 2);
  const mean = samples.reduce((a, b) => a + b, 0) / 64;
  const sd = Math.sqrt(samples.reduce((a, b) => a + (b - mean) ** 2, 0) / 63);
  if (Math.abs(mean - record.mean) > 1e-12 || Math.abs(sd - record.sample_std) > 1e-12) {
    throw new Error('Ceramic displayed mean/SD differs from its per-case data');
  }
}
let ceramicLibraryBytes = 0;
for (const kind of ['png', 'pdf']) {
  const name = `particle_corrosion2d_library_size_error.${kind}`;
  if (ceramicLibrary.publication[kind] !== `assets/pino-library-size/${name}`) throw new Error('Unexpected Ceramic library path');
  const data = await readFile(join(root, '..', ceramicLibrary.publication[kind]));
  if (data.length !== ceramicLibrary.publication.bytes[kind] || data.length >= ceramicLibrary.publication.maximum_file_bytes) {
    throw new Error(`Ceramic library figure differs from its record: ${name}`);
  }
  ceramicLibraryBytes += data.length;
  await writeFile(join(assets, name), data);
}
if (ceramicLibraryBytes >= ceramicLibrary.publication.maximum_collection_bytes) throw new Error('Ceramic library figure budget exceeded');

const timeAccuracy = JSON.parse(await readFile(join(root, '..', 'artifacts', 'ceramic_time_derivative_accuracy.json'), 'utf8'));
const accuracyIntervals = [null, 25, 50, 100, 150, 200];
if (timeAccuracy.schema !== 'ceramic_time_derivative_accuracy_v1' ||
    timeAccuracy.example !== 'particle_corrosion2d' || timeAccuracy.final_updates !== 20000 ||
    timeAccuracy.test_ids.length !== 64 || timeAccuracy.test_ids.some((id, index) => id !== index) ||
    timeAccuracy.plot.yscale !== 'log' || timeAccuracy.cases.length !== accuracyIntervals.length ||
    timeAccuracy.cases.some((entry, index) =>
      entry.intervals !== accuracyIntervals[index] || entry.method !== (index === 0 ? 'jvp' : 'bdf2') ||
      entry.relative_l2_by_channel.length !== 64 ||
      entry.relative_l2_by_channel.some(row => row.length !== 2 || row.some(v => !Number.isFinite(v) || v <= 0)))) {
  throw new Error('Expected six complete, paired Ceramic time-derivative accuracy distributions');
}
for (const kind of ['png', 'pdf']) {
  const name = `particle_corrosion2d_time_derivatives.${kind}`;
  const figure = timeAccuracy.assets[kind];
  if (figure.path !== `assets/pino-time-derivatives/${name}`) throw new Error(`Unexpected accuracy path: ${name}`);
  const data = await readFile(join(root, '..', figure.path));
  if (data.length !== figure.bytes || data.length >= 192 * 1024) {
    throw new Error(`Accuracy figure differs from its approval: ${name}`);
  }
  await writeFile(join(assets, name), data);
}

await publishTimeDerivativeAssets(root, assets);
await publishMeltingFdAssets(root, assets);
await publishSpinodalAssets(root, assets);

await Promise.all(rendered.map(([slug, html]) => writeFile(join(output, `${slug}.html`), html)));
console.log(`Built ${rendered.length} technical report pages in website/dist/`);
