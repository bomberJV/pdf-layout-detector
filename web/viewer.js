// Browser viewer for the table detector's recorded predictions (data/demo.json, written by
// export_demo.py). Nothing runs a model here: every box is the checkpoint's real output on a
// page it never saw, kept down to a score of 0.05 so the threshold can be moved.

const PRED = '#ffad70';
const TRUTH = '#7fe3b5';
const SVG = 'http://www.w3.org/2000/svg';
const LABELS = {
  'Sample page': 'Sample page',
  grid: 'Full grid',
  rules: 'Ruled rows',
  booktabs: 'Three rules',
  zebra: 'Shaded rows',
  'header-fill': 'Shaded header',
  'two-tables': 'Two tables',
  'no-table': 'No table',
  missed: 'A miss',
  'false-alarm': 'A false alarm',
};
const STYLE_NAMES = {
  grid: 'Full grid', rules: 'Ruled rows', booktabs: 'Three rules', zebra: 'Shaded rows', 'header-fill': 'Shaded header',
};

const $ = id => document.getElementById(id);

export function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  const area = r => Math.max(0, r[2] - r[0]) * Math.max(0, r[3] - r[1]);
  const union = area(a) + area(b) - inter;
  return union > 0 ? inter / union : 0;
}

// Same greedy, highest-score-first matching as evaluate.py.
export function match(predictions, truths, threshold = 0.5) {
  const order = predictions.map((_, i) => i).sort((i, j) => predictions[j].score - predictions[i].score);
  const taken = new Set();
  const matched = new Array(predictions.length).fill(null);
  for (const i of order) {
    let best = 0, bestJ = -1;
    truths.forEach((t, j) => {
      if (taken.has(j)) return;
      const v = iou(predictions[i].box, t);
      if (v > best) { best = v; bestJ = j; }
    });
    if (bestJ >= 0 && best >= threshold) { taken.add(bestJ); matched[i] = best; }
  }
  const bestPerTruth = truths.map(t => predictions.reduce((m, p) => Math.max(m, iou(p.box, t)), 0));
  return { tp: taken.size, fp: predictions.length - taken.size, fn: truths.length - taken.size, matched, bestPerTruth };
}

function pageLabel(page, pages = []) {
  if (page.kind === 'sample') return page.truth.length ? 'Sample: one table' : 'Sample: no table';
  const label = LABELS[page.label] || page.label;
  const same = pages.filter(p => p.label === page.label);
  return same.length > 1 ? `${label} · ${same.indexOf(page) + 1}` : label;
}

function rect(box, color, dashed) {
  const r = document.createElementNS(SVG, 'rect');
  r.setAttribute('x', box[0]); r.setAttribute('y', box[1]);
  r.setAttribute('width', box[2] - box[0]); r.setAttribute('height', box[3] - box[1]);
  r.setAttribute('fill', 'none'); r.setAttribute('stroke', color);
  r.setAttribute('stroke-width', dashed ? 2.5 : 3);
  r.setAttribute('vector-effect', 'non-scaling-stroke');
  if (dashed) r.setAttribute('stroke-dasharray', '9 6');
  return r;
}

function tag(x, y, text, color, below) {
  const g = document.createElementNS(SVG, 'g');
  const t = document.createElementNS(SVG, 'text');
  t.setAttribute('font-family', 'ui-monospace, monospace');
  t.setAttribute('font-size', '15');
  t.setAttribute('fill', '#101710');
  t.textContent = text;
  const w = 9.2 * text.length + 12;
  const top = below ? y + 3 : Math.max(0, y - 24);
  const bg = document.createElementNS(SVG, 'rect');
  bg.setAttribute('x', x); bg.setAttribute('y', top); bg.setAttribute('width', w); bg.setAttribute('height', 21);
  bg.setAttribute('fill', color);
  t.setAttribute('x', x + 6); t.setAttribute('y', top + 15.5);
  g.append(bg, t);
  return g;
}

function render(state) {
  const page = state.pages[state.index];
  const [w, h] = page.size;
  const img = $('page-img');
  if (img.dataset.src !== page.image) {
    img.dataset.src = page.image;
    img.src = state.base + page.image;
    img.alt = `${pageLabel(page, state.pages)}: a synthetic page with ${page.truth.length || 'no'} table${page.truth.length === 1 ? '' : 's'}.`;
  }
  const svg = $('page-boxes');
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svg.replaceChildren();
  const shown = page.detections.filter(d => d.score >= state.threshold);
  const result = match(shown, page.truth);
  if (state.truth) {
    for (const t of page.truth) { svg.append(rect(t, TRUTH, true)); svg.append(tag(t[0], t[3], 'true table', TRUTH, true)); }
  }
  shown.forEach(d => {
    svg.append(rect(d.box, PRED, false));
    svg.append(tag(d.box[0], d.box[1], `table ${d.score.toFixed(2)}`, PRED, false));
  });

  document.querySelectorAll('#page-list button').forEach((b, i) => b.setAttribute('aria-pressed', String(i === state.index)));
  $('threshold-out').value = state.threshold.toFixed(2);

  const n = page.truth.length;
  const found = result.tp;
  $('stat').innerHTML = `${shown.length}<small> box${shown.length === 1 ? '' : 'es'} at ${state.threshold.toFixed(2)} or higher</small>`;
  const parts = [];
  parts.push(n ? `This page has ${n} table${n === 1 ? '' : 's'}.` : 'This page has no table.');
  if (n) {
    parts.push(found === n ? (n === 1 ? 'The model found it.' : 'The model found both.')
      : found ? `The model found ${found} of ${n}.` : (n === 1 ? 'The model missed it.' : 'The model missed them.'));
    const ious = result.matched.filter(v => v !== null).map(v => v.toFixed(3));
    if (ious.length) parts.push(`Overlap with the true box (IoU): ${ious.join(', ')}.`);
  }
  if (result.fp) parts.push(`${result.fp} box${result.fp === 1 ? ' marks' : 'es mark'} something that is not a table.`);
  else if (!n) parts.push('No box was drawn.');
  const below = page.detections.filter(d => d.score < state.threshold).length;
  if (below) parts.push(`${below} weaker box${below === 1 ? ' is' : 'es are'} hidden below the threshold.`);
  $('reading').textContent = parts.join(' ');
  $('page-meta').textContent = `${page.kind === 'sample' ? 'SAMPLE' : 'TEST'} PAGE · SEED ${page.seed}` +
    (page.styles.length ? ` · ${page.styles.map(s => (STYLE_NAMES[s] || s).toUpperCase()).join(' + ')}` : '');
}

function renderResults(data) {
  const e = data.evaluation;
  const pct = v => `${(v * 100).toFixed(1)}%`;
  $('result-stats').innerHTML = [
    [pct(e.precision), 'of the boxes it drew were real tables'],
    [pct(e.recall), `of ${e.tables} tables were found`],
    [e.mean_best_iou.toFixed(3), 'average overlap with the true box (IoU)'],
  ].map(([v, t]) => `<div class="result"><strong>${v}</strong><span>${t}</span></div>`).join('');
  $('result-note').textContent = `${e.pages} held-out pages (seeds ${e.seeds[0]}–${e.seeds[1]}), ` +
    `${e.table_free_pages} of them without a table, scored at a minimum score of ${e.score_threshold} and ` +
    `IoU ${e.iou_threshold}: ${e.true_positives} tables found, ${e.false_negatives} missed, ` +
    `${e.false_positives} false alarm${e.false_positives === 1 ? '' : 's'}.`;
  const rows = Object.entries(e.by_style).map(([k, s]) =>
    `<tr><th scope="row">${STYLE_NAMES[k] || k}</th><td>${s.tables}</td><td>${s.found}</td></tr>`).join('');
  $('style-rows').innerHTML = rows;
  $('model-sha').textContent = data.model.sha256;
}

export async function start(base = './data/') {
  const response = await fetch(base + 'demo.json');
  if (!response.ok) throw new Error(`demo.json: HTTP ${response.status}`);
  const data = await response.json();
  const state = { base, pages: data.pages, index: 0, threshold: data.default_threshold, truth: false };

  const list = $('page-list');
  data.pages.forEach((page, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.setAttribute('aria-pressed', 'false');
    b.innerHTML = `<img src="${base}${page.image}" alt="" loading="lazy" width="48" height="62"><span>${pageLabel(page, data.pages)}</span>`;
    b.addEventListener('click', () => { state.index = i; render(state); });
    list.append(b);
  });
  const slider = $('threshold');
  slider.value = String(state.threshold);
  slider.addEventListener('input', () => { state.threshold = Number(slider.value); render(state); });
  $('show-truth').addEventListener('change', e => { state.truth = e.target.checked; render(state); });
  renderResults(data);
  render(state);
}

if (typeof document !== 'undefined' && document.currentScript === null && document.getElementById('page-list')) {
  start(document.getElementById('page-list').dataset.base || './data/').catch(err => {
    const reading = document.getElementById('reading');
    if (reading) reading.textContent = 'The recorded results could not be loaded.';
    console.error(err);
  });
}
