// The index contains positions and magnitudes only. Fetch one group of curves on demand.
const ARCHIVE = '/static/roman-field/';
const LIST_SIZE = 64;
const PRODUCTS = 'https://stpubdata.s3.us-east-1.amazonaws.com/roman/public/1054/L4/';
const BANDS = ['F146', 'F087', 'F213'];
const views = new WeakMap();

function midpoint(mjd) {
  // The catalog times have no timezone. The exporter assumes UTC.
  return new Date(Math.round((mjd - 40587) * 86400000)).toISOString();
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function readIndex({ program, detector, field, eligible, exposures, index, page_size }) {
  function check(valid) {
    if (!valid) throw new Error('Unexpected commissioning data');
  }
  check(program === 1054 && field === 1 && detector === 'WFI01');
  check(Array.isArray(index) && index.length === eligible && eligible === 9839 && page_size === 128);
  check(Array.isArray(exposures) && exposures.length === 45);
  exposures.forEach(({ file, filter, mjd }, i) => {
    check(BANDS.includes(filter) && typeof file === 'string' &&
      /^r0105402002\d{9}_\d{4}_wfi01_f(146|087|213)_cat\.parquet$/.test(file) &&
      file.endsWith(`_${filter.toLowerCase()}_cat.parquet`));
    check(Number.isFinite(mjd) && mjd >= 61312 && mjd < 61314 && (!i || mjd > exposures[i - 1].mjd));
  });

  return index.map(([label, ra, dec, mag], i) => {
    check(Number.isSafeInteger(label) && label > 0 && (!i || label > index[i - 1][0]));
    check(Number.isFinite(ra) && ra >= 0 && ra < 360 && Number.isFinite(dec) && Math.abs(dec) <= 90);
    check(Number.isFinite(mag));
    return { label, ra, dec, median: mag, page: Math.floor(i / page_size) };
  });
}

function readPage(data, sources, page, payload) {
  function check(valid) {
    if (!valid) throw new Error('Unexpected Roman page');
  }
  const { exposures, page_size } = data;
  const start = page * page_size;
  check(Array.isArray(payload) && payload.length === Math.min(page_size, sources.length - start));
  return payload.map(([label, points], j) => {
    const entry = sources[start + j];
    check(label === entry.label);
    check(Array.isArray(points) && points.length <= exposures.length);
    const bands = { F146: [], F087: [], F213: [] };
    const rows = points.map(([index, id, flux, error, flags], i) => {
      check(Number.isInteger(index) && exposures[index] && (i ? index > points[i - 1][0] : index === 0 && id === label));
      check(Number.isSafeInteger(id) && id >= 0 && Number.isFinite(flux) && flux > 0 && Number.isFinite(error) && error > 0);
      const { filter, mjd, file } = exposures[index];
      // nJy to AB magnitude, with the formal PSF error propagated to first order.
      const mag = 31.4 - 2.5 * Math.log10(flux);
      const sigma = (2.5 / Math.LN10) * (error / flux);
      check(Number.isFinite(sigma));
      check(Number.isSafeInteger(flags) && flags >= 0);
      const row = { index, id, filter, mjd, file, flux, error, mag, sigma, flags };
      bands[filter].push(row);
      return row;
    });
    check(BANDS.every(key => bands[key].length >= 2));
    check(bands.F146.length >= 28 && Math.abs(median(bands.F146.map(p => p.mag)) - entry.median) <= 0.000501);
    return { ...entry, rows, bands };
  });
}

function downloadCsv(source) {
  const lines = ['reference_label,ra_deg,dec_deg,filter,mjd,midpoint_utc_assumed,psf_flux_njy,psf_flux_err_njy,ab_mag,ab_mag_err,catalog_label,catalog_url,image_flags'];
  for (const p of source.rows) {
    lines.push([source.label, source.ra, source.dec, p.filter, p.mjd, midpoint(p.mjd),
      p.flux, p.error, p.mag.toFixed(6), p.sigma.toFixed(6), p.id, PRODUCTS + p.file, p.flags].join(','));
  }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([lines.join('\r\n') + '\r\n'], { type: 'text/csv;charset=utf-8' }));
  link.download = `roman-1054-wfi01-${source.label}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function chart(svg, points, selected) {
  const w = Math.max(220, svg.clientWidth);
  const h = svg.clientHeight || 290;
  const left = 58, right = w - 12, top = 15, bottom = h - 32;
  const first = points[0].mjd, last = points[points.length - 1].mjd;
  const x = mjd => left + 9 + (right - left - 18) * (mjd - first) / (last - first);
  const bright = Math.min(...points.map(p => p.mag - p.sigma));
  const faint = Math.max(...points.map(p => p.mag + p.sigma));
  const pad = Math.max((faint - bright) * 0.12, 0.002);
  const low = bright - pad, high = faint + pad;
  const y = mag => top + (bottom - top) * (mag - low) / (high - low);
  const units = 10 ** Math.floor(Math.log10((high - low) / 5));
  const step = [1, 2, 2.5, 5, 10].find(n => n * units * 6 >= high - low) * units;

  const decimals = Math.max(2, -Math.floor(Math.log10(units)) + (step === 2.5 * units ? 1 : 0));
  let axes = '';
  for (let n = Math.ceil(low / step); n <= Math.floor(high / step); n++) {
    const v = n * step;
    axes += `<path d="M${left} ${y(v)}H${right}"/><text x="${left - 8}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(decimals)}</text>`;
  }
  // Whole-minute labels stay evenly spaced across midnight and sub-hour runs.
  const minStep = (last - first) * 1440 * 62 / (right - left - 18);
  const minutes = [1, 2, 3, 5, 10, 15, 30, 60, 120, 180, 360].find(n => n >= minStep) || 720;
  for (let minute = Math.ceil(first * 1440 / minutes) * minutes; minute <= last * 1440; minute += minutes) {
    const t = minute / 1440;
    axes += `<path d="M${x(t)} ${top}V${bottom}"/><text x="${x(t)}" y="${bottom + 21}" text-anchor="middle">${midpoint(t).slice(11, 16)}</text>`;
  }
  const xy = points.map(p => [x(p.mjd), y(p.mag)]);
  const marks = points.map((p, i) => {
    const [cx, cy] = xy[i];
    const err = y(p.mag + p.sigma) - cy;
    return `<path d="M${cx - 2} ${cy - err}h4m-2 0v${2 * err}m-2 0h4"/><circle cx="${cx}" cy="${cy}" r="3.4"/>`;
  });
  const [sx, sy] = xy[selected];
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svg.innerHTML = `<g class="ra-axes">${axes}</g><g class="ra-marks">${marks.join('')}</g>
    <circle class="ra-ring" cx="${sx}" cy="${sy}" r="7.5"/>`;
  return xy;
}

function searchField(sources, query) {
  if (!query) return sources;
  if (/^\d+$/.test(query)) {
    const hits = sources.filter(s => String(s.label).includes(query));
    const exact = hits.findIndex(s => String(s.label) === query);
    if (exact > 0) hits.unshift(...hits.splice(exact, 1));
    return hits;
  }
  const parts = query.split(',').map(x => x.trim());
  if (parts.length !== 2 || !parts.every(x => /^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(x))) return [];
  const [ra, dec] = parts.map(Number);
  if (!(ra >= 0 && ra < 360 && Math.abs(dec) <= 90)) return [];
  const rad = Math.PI / 180;
  const limit = Math.sin(5 / 3600 * rad / 2) ** 2;
  const pairs = [];
  for (const s of sources) {
    if (Math.abs(s.dec - dec) > 5 / 3600) continue;
    const d = Math.sin((s.dec - dec) * rad / 2) ** 2 +
      Math.cos(dec * rad) * Math.cos(s.dec * rad) * Math.sin((s.ra - ra) * rad / 2) ** 2;
    if (d <= limit) pairs.push({ s, d });
  }
  return pairs.sort((a, b) => a.d - b.d).map(pair => pair.s);
}

function mount(root, data) {
  const sources = readIndex(data);
  const byLabel = new Map(sources.map(s => [String(s.label), s]));
  const pages = new Map();
  let fetching, intent = 0;
  async function load(entry) {
    const n = entry.page;
    if (fetching && fetching.page !== n) fetching.ctrl.abort();
    if (!pages.has(n)) {
      if (fetching?.page !== n || fetching.ctrl.signal.aborted) {
        const ctrl = new AbortController();
        const response = fetch(ARCHIVE + n + '.json', { signal: ctrl.signal }).then(r => {
          if (!r.ok) throw new Error('Missing Roman measurements');
          return r.json();
        }).then(payload => readPage(data, sources, n, payload));
        fetching = { page: n, response, ctrl };
      }
      const job = fetching;
      try {
        const curves = await job.response;
        if (job.ctrl.signal.aborted) return;
        pages.set(n, curves);
        if (pages.size > 4) pages.delete(pages.keys().next().value);
      } finally {
        if (fetching === job) fetching = null;
      }
    }
    return pages.get(n).find(s => s.label === entry.label);
  }
  const part = key => root.querySelector(`[data-roman="${key}"]`);
  const text = (key, value) => { part(key).textContent = value; };
  root.innerHTML = `
    <header class="ra-top">
      <div>
        <h1>Roman commissioning <span>Archive</span></h1>
        <p>29–30 Sep 2026 · Program 1054 · Field 1 · WFI01</p>
      </div>
      <a href="https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets/high-cadence-time-series-datasets" target="_blank" rel="noopener noreferrer">STScI observing notes ↗</a>
    </header>
    <div class="ra-layout">
      <aside aria-label="Source selection">
        <div class="ra-search">
          <input type="search" placeholder="Source # or RA, Dec" aria-label="Source number or RA, Dec in degrees within 5 arcseconds" data-roman="search" maxlength="48">
          <select class="mono" data-roman="picker" aria-label="Source number and median F146 AB magnitude"></select>
        </div>
        <div class="ra-pages">
          <button class="btn" type="button" data-roman="back" aria-label="Previous source list page">‹</button>
          <span data-roman="range" role="status"></span>
          <button class="btn" type="button" data-roman="forward" aria-label="Next source list page">›</button>
        </div>
        <div class="ra-columns"><span data-roman="count"></span><span>Median F146 · AB</span></div>
        <div class="ra-list" data-roman="list"></div>
      </aside>
      <article>
        <div class="ra-load" data-roman="load" role="status"></div>
        <div data-roman="detail" hidden>
        <div class="ra-title">
          <div class="ra-row">
            <button class="btn ra-arrow" type="button" data-roman="prev" aria-label="Previous source">‹</button>
            <h2 class="mono" data-roman="source"><span class="ra-prefix">Source </span><span data-roman="number"></span></h2>
            <button class="btn ra-arrow" type="button" data-roman="next" aria-label="Next source">›</button>
          </div>
          <div class="ra-row">
            <button class="btn" type="button" data-roman="share">Share</button>
            <button class="btn" type="button" data-roman="csv" title="Download all filters as CSV">CSV ↓</button>
          </div>
        </div>
        <p class="ra-coords mono" data-roman="coords"></p>
        <p class="ra-message" data-roman="message" role="status"></p>
        <div class="ra-title ra-plot-title">
          <div class="ra-row" role="group" aria-label="Light curve filter">
            ${BANDS.map(b => `<button class="btn" type="button" data-filter="${b}">${b} <span></span></button>`).join('')}
          </div>
          <span>AB mag · Brighter ↑</span>
        </div>
        <svg class="ra-chart" data-roman="chart" role="slider" aria-label="Select exposure on light curve" tabindex="0" aria-valuemin="1"></svg>
        <div class="ra-axis" data-roman="axis"></div>
        <div class="ra-point">
          <div class="ra-row">
            <button type="button" class="btn ra-arrow" data-roman="earlier" aria-label="Earlier exposure">‹</button>
            <span class="mono" data-roman="index"></span>
            <button type="button" class="btn ra-arrow" data-roman="later" aria-label="Later exposure">›</button>
          </div>
          <div class="ra-readout mono" aria-live="polite" aria-atomic="true">
            <strong data-roman="mag"></strong><span data-roman="utc"></span>
            <span data-roman="flux"></span><span data-roman="mjd"></span>
          </div>
          <a data-roman="catalog" target="_blank" rel="noopener noreferrer">Catalog ↗</a>
        </div>
        <p class="ra-caution" data-roman="quality"></p>
        <p class="ra-caution">The first F146 exposure is typically 0.103 mag fainter than later visits. Fluxes are unadjusted.</p>
        <details>
          <summary>Field selection and measurements</summary>
          <p>All ${data.eligible.toLocaleString('en-US')} selected sources have at least 28 F146 measurements and two each in F087 and F213. Source numbers and coordinates refer to the first F146 catalog. Each exposure has its own catalog labels.</p>
          <p>Points show PSF fluxes converted from nJy to AB magnitudes. Bars show the catalog uncertainties propagated to magnitudes. Exposure midpoints assume UTC. Filters were observed in sequence. The CSV includes catalog labels, links and the raw image flag mask. The mask is shown for context and was not used for selection. Formal errors can be smaller than the observed scatter.</p>
          <p>Search by source number or enter RA and Dec in decimal degrees, separated by a comma. Results within 5 arcseconds are ordered by separation.</p>
        </details>
        </div>
      </article>
    </div>`;

  let current, cursor, offset = 0, filtered = sources, band = 'F146', selected = 0;
  let xy = [];
  const svg = part('chart');
  const buttons = root.querySelectorAll('[data-filter]');
  const points = () => current.bands[band];
  const visible = () => !root.hidden && !root.classList.contains('hidden') && root.getClientRects().length > 0;
  const address = () => {
    const url = new URL(location.pathname, location.origin);
    url.searchParams.set('view', 'roman');
    url.searchParams.set('star', current.label);
    if (points()[selected].index) url.searchParams.set('exp', points()[selected].index + 1);
    return url.href;
  };
  function draw() {
    if (current && visible() && !part('detail').hidden) xy = chart(svg, points(), selected);
  }
  function pick(index) {
    const rows = points();
    if (index < 0 || index >= rows.length) return;
    selected = index;
    const p = rows[selected];
    text('quality', `Image flags ${p.flags} · Exposure ${p.index + 1} of 45`);
    if (visible() && location.href !== address()) history.replaceState(history.state, '', address());
    const iso = midpoint(p.mjd);
    const date = `${iso.slice(8, 10)} Sep ${iso.slice(11, 19)} UTC`;
    text('index', `${index + 1} / ${rows.length}`);
    text('utc', date);
    text('mjd', `MJD ${p.mjd.toFixed(7)}`);
    text('mag', `${p.mag.toFixed(4)} ± ${p.sigma.toFixed(4)} AB`);
    text('flux', `${p.flux.toFixed(1)} ± ${p.error.toFixed(1)} nJy`);
    text('catalog', `Catalog #${p.id} ↗`);
    part('catalog').href = PRODUCTS + p.file;
    part('catalog').title = `Download Parquet catalog for label ${p.id}`;
    part('earlier').disabled = selected === 0;
    part('later').disabled = selected === rows.length - 1;
    svg.setAttribute('aria-valuemax', rows.length);
    svg.setAttribute('aria-valuenow', index + 1);
    svg.setAttribute('aria-valuetext', `${band}, ${date}, ${part('mag').textContent}`);
    draw();
  }
  function chooseBand(key, index = 0) {
    band = key;
    root.dataset.band = band;
    for (const button of buttons) {
      button.setAttribute('aria-pressed', button.dataset.filter === band);
      button.querySelector('span').textContent = current.bands[button.dataset.filter].length;
    }
    const days = [...new Set(points().map(p => midpoint(p.mjd).slice(8, 10)))];
    text('axis', `${days.join('–')} Sep 2026 · UTC assumed`);
    pick(index);
  }
  function syncList() {
    const n = filtered.indexOf(cursor);
    part('prev').disabled = n <= 0;
    part('next').disabled = n < 0 || n === filtered.length - 1;
    part('picker').value = cursor ? String(cursor.label) : '';
    for (const row of part('list').querySelectorAll('[data-label]')) {
      const active = row.dataset.label === String(cursor?.label);
      if (active) row.setAttribute('aria-current', 'true');
      else row.removeAttribute('aria-current');
      row.tabIndex = active ? 0 : -1;
    }
    const row = part('list').querySelector('[aria-current]');
    if (row) {
      const list = part('list');
      const delta = row.offsetTop - list.scrollTop;
      if (delta < 0 || delta + row.offsetHeight > list.clientHeight) {
        list.scrollTop = row.offsetTop - (list.clientHeight - row.offsetHeight) / 2;
      }
    } else {
      const first = part('list').querySelector('button');
      if (first) first.tabIndex = 0;
      part('picker').value = '';
    }
  }
  function showList(start) {
    offset = start;
    const slice = filtered.slice(start, start + LIST_SIZE);
    const total = filtered.length;
    text('range', total ? `${(start + 1).toLocaleString('en-US')}–${(start + slice.length).toLocaleString('en-US')} of ${total.toLocaleString('en-US')}` : 'No matches');
    text('count', 'Source');
    part('back').disabled = start === 0;
    part('forward').disabled = start + LIST_SIZE >= total;
    part('list').innerHTML = slice.map(s => `
      <button class="mono" type="button" tabindex="-1" data-label="${s.label}">
        <span>#${s.label}</span><span>${s.median.toFixed(3)}</span>
      </button>`).join('') || '<p>Use a source number or RA, Dec in degrees within 5″.</p>';
    part('list').scrollTop = 0;
    part('picker').innerHTML = '<option value="" disabled>' + (total ? 'Select source' : 'No matches') + '</option>' +
      slice.map(s => `<option value="${s.label}">#${s.label} · ${s.median.toFixed(3)} AB</option>`).join('');
    syncList();
  }
  async function choose(entry, exposure = null, message = '') {
    if (!entry) return;
    const id = ++intent;
    cursor = entry;
    const n = filtered.indexOf(cursor);
    if (n >= 0 && (n < offset || n >= offset + LIST_SIZE)) showList(n - n % LIST_SIZE);
    else syncList();
    const loading = part('load');
    text('load', `Loading source #${entry.label}…`);
    if (!pages.has(entry.page)) part('detail').hidden = true;
    try {
      const next = await load(entry);
      if (id !== intent || !next || !visible()) return;
      current = next;
      text('load', '');
      part('detail').hidden = false;
      text('number', `#${current.label}`);
      text('coords', `RA ${current.ra.toFixed(6)}°  ·  Dec ${current.dec.toFixed(6)}°`);
      const row = current.rows.find(p => p.index + 1 === exposure);
      text('message', exposure != null && !row ? 'No measurement for this exposure. Showing the first F146 point.' : message);
      chooseBand(row?.filter || (exposure == null ? band : 'F146'), row ? current.bands[row.filter].indexOf(row) : 0);
    } catch (error) {
      if (id !== intent || !visible() || error.name === 'AbortError') return;
      part('detail').hidden = true;
      text('load', `Source #${entry.label} could not be loaded. `);
      const retry = document.createElement('button');
      retry.className = 'btn';
      retry.textContent = 'Retry';
      retry.onclick = () => choose(entry, exposure, message);
      loading.append(retry);
    }
  }
  function filterList() {
    const query = part('search').value.trim().replace(/^#/, '');
    filtered = searchField(sources, query);
    showList(0);
  }
  part('back').onclick = () => showList(offset - LIST_SIZE);
  part('forward').onclick = () => showList(offset + LIST_SIZE);
  part('search').oninput = filterList;
  part('search').onkeydown = event => {
    if (event.key === 'Enter') choose(filtered[0]);
  };
  part('picker').onchange = event => choose(byLabel.get(event.target.value));
  part('list').onclick = event => choose(byLabel.get(event.target.closest('[data-label]')?.dataset.label));
  part('list').onkeydown = event => {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    event.preventDefault();
    const row = event.key === 'ArrowDown' ? event.target.nextElementSibling : event.target.previousElementSibling;
    row?.focus();
  };
  part('prev').onclick = () => choose(filtered[filtered.indexOf(cursor) - 1]);
  part('next').onclick = () => choose(filtered[filtered.indexOf(cursor) + 1]);
  part('earlier').onclick = () => pick(selected - 1);
  part('later').onclick = () => pick(selected + 1);
  part('csv').onclick = () => downloadCsv(current);
  part('share').onclick = async () => {
    const link = address();
    try {
      await navigator.clipboard.writeText(link);
      if (link === address()) text('message', 'Source link copied.');
    } catch {
      if (link === address()) text('message', link);
    }
  };
  for (const button of buttons) button.onclick = () => chooseBand(button.dataset.filter);
  svg.onclick = event => {
    const rect = svg.getBoundingClientRect();
    const distances = xy.map(([x, y]) => Math.hypot(event.clientX - rect.left - x, event.clientY - rect.top - y));
    if (distances.length) pick(distances.indexOf(Math.min(...distances)));
  };
  svg.onkeydown = event => {
    const keys = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: 1, ArrowDown: -1, Home: -selected, End: points().length - selected - 1 };
    if (Object.hasOwn(keys, event.key)) {
      event.preventDefault();
      pick(selected + keys[event.key]);
    }
  };
  new ResizeObserver(draw).observe(svg);
  return () => {
    if (!visible()) return;
    const params = new URLSearchParams(location.search);
    const label = params.get('star');
    const target = byLabel.get(label);
    part('search').value = '';
    filterList();
    const exp = target && params.has('exp') ? Number(params.get('exp')) : null;
    return choose(target || (label ? sources[0] : cursor || sources[0]), exp,
      label && !target ? 'Source outside this selection. Showing the first available source.' : '');
  };
}

export async function openArchive(root) {
  if (!views.has(root)) {
    root.innerHTML = '<p role="status">Loading Roman commissioning observations…</p>';
    const loaded = fetch(ARCHIVE + 'index.json').then(response => {
      if (!response.ok) throw new Error('Archive unavailable');
      return response.json();
    }).then(data => mount(root, data));
    views.set(root, loaded);
  }
  try {
    const show = await views.get(root);
    await show();
  } catch {
    views.delete(root);
    root.innerHTML = '<p role="alert">Roman observations could not be loaded. <button type="button" class="btn">Retry</button></p>';
    root.querySelector('button').onclick = () => openArchive(root);
  }
}
