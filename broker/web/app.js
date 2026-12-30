/* Bramhaand dashboard for Rubin observations and Roman light curves. */
const CLASS_COLORS = {
  NonPSPL: '#FF6B4A',
  PSPL: '#38BDF8',
  Eruptive: '#34D399',
  PeriodicVar: '#818CF8',
  LongPeriodVar: '#C084FC',
  Flat: '#4B5263',
};

const TIER_COLORS = {
  ANOMALY_CONFIRMED: '#FF6B4A',
  ANOMALY_CANDIDATE: '#F59E0B',
  OOD_NOVELTY: '#F472B6',
  ERUPTIVE_OUTBURST: '#34D399',
  MICROLENSING: '#38BDF8',
  VARIABLE_ACTIVE: '#C084FC',
  WATCH: '#818CF8',
  NONE: '#4B5263',
};

const BAND_COLORS = {
  F146: '#38BDF8',
  F087: '#F59E0B',
  F213: '#F43F5E',
};

const LSST_BAND_COLORS = {
  u: '#A78BFA',
  g: '#10B981',
  r: '#F43F5E',
  i: '#F59E0B',
  z: '#38BDF8',
  y: '#CBD5E1',
};

const LSST_CLASS_COLORS = {
  SNIa: '#38BDF8',
  'SNIa-91bg': '#60A5FA',
  SNIax: '#818CF8',
  SNIbc: '#06B6D4',
  SNII: '#34D399',
  'SLSN-I': '#A78BFA',
  TDE: '#F472B6',
  KN: '#FB7185',
  ILOT: '#F43F5E',
  CART: '#F97316',
  PISN: '#EC4899',
  AGN: '#F59E0B',
  'uLens-Single': '#FF6B4A',
  'uLens-Binary': '#EF4444',
  'muLens-Single': '#FF6B4A',
  'M-dwarf': '#FB923C',
  'Dwarf-Nova': '#2DD4BF',
  Cepheid: '#EAB308',
  EB: '#9AA1AE',
  RRL: '#C084FC',
  'Delta-Scuti': '#A855F7',
  Mira: '#E879F9',
  Flat: '#64748B',
  Active: '#38BDF8',
};

const LSST_CLASS_LEGEND_GROUPS = [
  {
    family: 'Supernovae',
    domain: 'Extragalactic',
    domainClass: 'exgal',
    items: [
      { code: 'SNIa', name: 'Type Ia SN', desc: 'Thermonuclear white-dwarf explosion; standardizable cosmological candle.' },
      { code: 'SNIa-91bg', name: 'SN Ia-91bg', desc: 'Sub-luminous, fast-declining, redder Type Ia supernova subtype.' },
      { code: 'SNIax', name: 'SN Iax', desc: 'Peculiar low-energy, partially disrupted thermonuclear supernova.' },
      { code: 'SNIbc', name: 'Type Ib/Ic SN', desc: 'Stripped-envelope core-collapse explosion of a massive star.' },
      { code: 'SNII', name: 'Type II SN', desc: 'Hydrogen-rich core-collapse supernova with plateau or linear decline.' },
    ],
  },
  {
    family: 'Fast & Exotic',
    domain: 'Extragalactic',
    domainClass: 'exgal',
    items: [
      { code: 'SLSN-I', name: 'Superluminous SN', desc: 'Hydrogen-poor, ultra-bright, slow-evolving massive-star explosion.' },
      { code: 'TDE', name: 'Tidal Disruption', desc: 'Persistent blue nuclear flare as a star is shredded by a supermassive BH.' },
      { code: 'KN', name: 'Kilonova', desc: 'Fast, rapidly reddening r-process glow from a binary neutron-star merger.' },
      { code: 'ILOT', name: 'Interm. Lum. Transient', desc: 'Gap transient between novae and supernovae (e.g., luminous red nova).' },
      { code: 'CART', name: 'Ca-Rich Transient', desc: 'Fast, faint, red explosion frequently located in galaxy outskirts.' },
      { code: 'PISN', name: 'Pair-Instability SN', desc: 'Ultra-long thermonuclear disruption of a very massive, metal-poor star.' },
    ],
  },
  {
    family: 'Galactic Transients',
    domain: 'Galactic',
    domainClass: 'gal',
    items: [
      { code: 'uLens-Single', name: 'Single Microlens', desc: 'Smooth, symmetric, achromatic Paczyński gravitational lensing brightening.' },
      { code: 'uLens-Binary', name: 'Binary / Planet Lens', desc: 'Microlensing with sharp caustic spikes or planetary deviations.' },
      { code: 'Dwarf-Nova', name: 'Dwarf Nova (CV)', desc: 'Recurrent accretion-disk outburst in a close white-dwarf binary.' },
      { code: 'M-dwarf', name: 'M-Dwarf Flare', desc: 'Rapid, blue magnetic-reconnection flare on a red dwarf star.' },
    ],
  },
  {
    family: 'Periodic Variables',
    domain: 'Galactic',
    domainClass: 'gal',
    items: [
      { code: 'RRL', name: 'RR Lyrae', desc: 'Old, short-period (~0.2–1d) pulsating horizontal-branch star.' },
      { code: 'Cepheid', name: 'Classical Cepheid', desc: 'Luminous (~1–100d) pulsating supergiant; distance-ladder anchor.' },
      { code: 'Delta-Scuti', name: 'Delta Scuti', desc: 'Rapid (~0.02–0.3d) pulsating A/F-type main-sequence star.' },
      { code: 'EB', name: 'Eclipsing Binary', desc: 'Periodic dips from two mutually eclipsing stars (and deep transit-like dips).' },
    ],
  },
  {
    family: 'Active Galaxies & Stage-0 / OOD',
    domain: 'Extragalactic / Gates',
    domainClass: 'exgal',
    items: [
      { code: 'AGN', name: 'Active Galactic Nucleus', desc: 'Persistent stochastic multi-season variability from an accreting SMBH.' },
      { code: 'Flat', name: 'Flat · awaiting data', desc: 'Three or fewer model inputs, or the model withheld a class. A variable source can still receive this status.' },
      { code: '__OOD__', name: 'Unusual (OOD)', desc: 'The base model flags distance above the 99th percentile, above the 95th with high disagreement, or an empty sky prediction set. Short histories can also trigger review.' },
    ],
  },
];

/* Rubin Observatory / LSST Operations Start Epoch (October 25, 2025 UTC = MJD 60973.0) */
const LSST_START_DATE = '2025-10-25';
const LSST_START_MJD = 60973.0;
const DAY_MS = 86400000;

function mjdToIso(mjd) {
  return new Date((Number(mjd) - 40587.0) * DAY_MS).toISOString();
}

function dayToDateIso(dayOffset, originMjd = LSST_START_MJD) {
  return mjdToIso(Math.max(LSST_START_MJD, Number(originMjd || LSST_START_MJD)) + Number(dayOffset));
}

function formatUtcDate(mjd) {
  return mjdToIso(mjd).slice(0, 10);
}

/* Uniform 1.5px Stroke Inline SVG Controls */
const ICON_PLAY = '<svg class="ico ico-xs" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="5 3.5 12.5 8 5 12.5 5 3.5"/></svg>';
const ICON_PAUSE = '<svg class="ico ico-xs" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="5.5" y1="3.5" x2="5.5" y2="12.5"/><line x1="10.5" y1="3.5" x2="10.5" y2="12.5"/></svg>';
const ICON_ZAP = '<svg class="ico ico-xs" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 1.75L3.75 9H8l-1 5.25L12.25 7H8l1-5.25z"/></svg>';
const ICON_REFRESH = '<svg class="ico ico-xs" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13 8a5 5 0 1 1-1.35-3.42"/><path d="M13 2.75v2.8h-2.8"/></svg>';

/* Shared Obsidian Precision Plotly Theme Tokens (WCAG-AA tick contrast) */
const PLOTLY_FONT = { color: '#9CA3B2', size: 11.5, family: 'Plus Jakarta Sans, sans-serif' };
const PLOTLY_TICK_FONT = { color: '#8D96A6', size: 10.5, family: 'JetBrains Mono, monospace' };
const PLOTLY_TITLE_FONT = { color: '#9CA3B2', size: 11, family: 'Plus Jakarta Sans, sans-serif' };
const PLOTLY_GRID = 'rgba(255, 255, 255, 0.05)';
const PLOTLY_AXIS_LINE = 'rgba(255, 255, 255, 0.1)';
const PLOTLY_HOVERLABEL = {
  bgcolor: 'rgba(13, 15, 19, 0.96)',
  bordercolor: 'rgba(255, 255, 255, 0.18)',
  font: { family: 'JetBrains Mono, monospace', size: 11, color: '#F4F5F7' },
  align: 'left',
};

function makeObsidianAxis(titleText, extra = {}) {
  return {
    title: { text: titleText, font: PLOTLY_TITLE_FONT, standoff: 8 },
    tickfont: PLOTLY_TICK_FONT,
    gridcolor: PLOTLY_GRID,
    linecolor: PLOTLY_AXIS_LINE,
    zerolinecolor: 'rgba(255, 255, 255, 0.07)',
    zeroline: false,
    tickcolor: 'rgba(255, 255, 255, 0.12)',
    ...extra,
  };
}

// Plotly date ranges can omit the zone or time. Read them in UTC even when
// the viewer and the observatory are on different calendar days.
function probabilityCoordinate(x) {
  if (typeof x !== 'string') return x;
  const iso = x.replace(' ', 'T');
  return Date.parse(iso.length === 10 || /(Z|[+-]\d\d:\d\d)$/i.test(iso) ? iso : iso + 'Z');
}

function probabilityTicks(xs, mjds, width, range, dates, numbered) {
  // Use paired samples, never an inferred UTC offset or a fictitious visit
  // in a seasonal gap. The plot retains all points, even when labels thin out.
  const points = xs.map((x, i) => ({ x, t: probabilityCoordinate(x), date: dates?.[i] ?? x, mjd: mjds[i] }))
    .filter(p => Number.isFinite(p.t) && Number.isFinite(p.mjd));
  const [lo, hi] = (range || [points[0]?.t, points.at(-1)?.t]).map(probabilityCoordinate);
  const visible = points.filter(p => p.t >= lo && p.t <= hi);
  const last = visible.at(-1);
  const spacing = (hi - lo) * 100 / Math.max(100, width - 90);
  const labels = [];
  for (const p of visible) {
    if (labels.length && (p.t === labels.at(-1).t || p.t - labels.at(-1).t < spacing)) continue;
    if (labels.length && p !== last && last.t - p.t < spacing) continue;
    labels.push(p);
  }
  const short = labels.length > 1 && last.mjd - visible[0].mjd < 2;
  const ticktext = labels.map(p => {
    const date = typeof p.date === 'string' ? new Date(probabilityCoordinate(p.date)) : new Date(mjdToIso(p.mjd));
    const day = date.toLocaleDateString('en-GB', {
      day: 'numeric', month: 'short', year: short ? undefined : 'numeric', timeZone: 'UTC',
    });
    const time = short ? ' ' + date.toISOString().slice(11, 16) : '';
    if (numbered) return `#${p.x.toLocaleString()}<br>${day}${time}<br>${p.mjd.toFixed(2)}`;
    return `${day}${time}<br>${p.mjd.toFixed(short || dates ? 5 : 2)}`;
  });
  return { tickvals: labels.map(p => p.x), ticktext };
}

function renderProbabilityChart(el, traces, layout, mjds, timeHover, syncLc, dates, numbered = false) {
  const xs = traces[0]?.x || [];
  const ticks = range => probabilityTicks(xs, mjds, el.clientWidth || 640, range, dates, numbered);
  Object.assign(layout.xaxis, { tickmode: 'array', tickangle: 0, automargin: true, ...ticks(layout.xaxis.range) });
  layout.margin.b = numbered ? 74 : 58;
  if (rubinPhone() && layout.legend?.orientation === 'h') {
    // Anchor the bottom edge so additional legend rows grow above the plot.
    Object.assign(layout.legend, { y: 1.02, yanchor: 'bottom' });
    layout.margin.t = 48;
    layout.dragmode = false;
  }
  // Show the shared time once, even after hiding the first class in the legend.
  const scores = traces.map(t => t.hovertemplate);
  const templates = data => {
    const first = data.findIndex(t => t.yaxis !== 'y2' && t.visible !== false && t.visible !== 'legendonly');
    return scores.map((score, i) => i === first && timeHover ? timeHover + '<br>' + score : score);
  };
  templates(traces).forEach((text, i) => { traces[i].hovertemplate = text; });
  el._detachProbability?.();
  Plotly.react(el, traces, layout, { displayModeBar: false, responsive: true });
  const unlink = syncLc && bindSyncZoom(syncLc, el);
  const zoom = changes => {
    if (!el.data?.length || !Object.keys(changes).some(k => k.startsWith('xaxis.range') ||
        k === 'xaxis.autorange' || k === 'autosize' || k === 'width')) return;
    const { tickvals, ticktext } = ticks(el.layout.xaxis.range);
    Plotly.relayout(el, { 'xaxis.tickvals': tickvals, 'xaxis.ticktext': ticktext });
  };
  const legend = ([changes]) => {
    if (changes.visible !== undefined && el.data?.length) Plotly.restyle(el, { hovertemplate: templates(el.data) });
  };
  el.on?.('plotly_relayout', zoom);
  el.on?.('plotly_restyle', legend);
  el._detachProbability = () => {
    unlink?.();
    el.removeListener?.('plotly_relayout', zoom);
    el.removeListener?.('plotly_restyle', legend);
    delete el._detachProbability;
  };
}

function presetAccentFor(key, category) {
  const s = `${key || ''} ${category || ''}`.toLowerCase();
  if (s.includes('multi-season') || s.includes('agn') || s.includes('slsn') || s.includes('pisn') || s.includes('tde')) return '#C084FC';
  if (s.includes('ood') || s.includes('novel') || s.includes('exotic') || s.includes('supernova') || s.includes('kilonova')) return '#F472B6';
  if (s.includes('nonpspl') || s.includes('binary') || s.includes('planet') || s.includes('caustic') || s.includes('anom')) return '#FF6B4A';
  if (s.includes('pspl') || s.includes('single') || s.includes('paczy') || s.includes('micro')) return '#38BDF8';
  if (s.includes('erupt') || s.includes('flare') || s.includes('nova') || s.includes('cv') || s.includes('outburst')) return '#34D399';
  if (s.includes('lpv') || s.includes('long') || s.includes('mira') || s.includes('semi')) return '#C084FC';
  if (s.includes('period') || s.includes('transit') || s.includes('eclips') || s.includes('rr') || s.includes('cepheid') || s.includes('puls')) return '#818CF8';
  return '#9AA1AE';
}

const state = {
  activeView: 'lsst',
  status: null,
  alerts: [],
  selectedOid: null,
  tier: 'ALERTS',
  vettingFilter: 'ALL',
  sort: 'priority',
  minPNonpspl: 0,
  search: '',
  includeTruth: false,
  autoPlayActive: false,
  autoPlayTimer: null,
  stepping: false,
  selectAbort: null,
  aladinInstance: null,
  aladinInitializing: false,
  aladinTarget: null,
  aladinFov: 0.025,
  currentDetail: null,
  currentLc: null,
  inspLcMode: 'time',
  inspMagScale: 'delta',
  inspShowErr: false,
  inspBands: { F146: true, F087: true, F213: true },
  inspPeriod: 1.0,
  inspPeriodogram: null,
  selectedDisp: 'FOLLOW_UP',
  simMode: 'upload',
  simSurvey: 'lsst',
  simSeasonFilter: 'all',
  simPresets: null,
  simLsstPresets: null,
  simType: 'transit',
  simLsstType: 'agn',
  simSeed: 20261210,
  lastSimResult: null,
  lastSimSurvey: 'roman',
  simLcMode: 'time',
  simMagScale: 'delta',
  simShowErr: false,
  simBands: { F146: true, F087: true, F213: true },
  simPeriod: 2.4,
  simPeriodogram: null,
  simOriginMjd: LSST_START_MJD,
  uploadFilename: 'uploaded.csv',
  lsst: {
    loaded: false,
    status: null,
    alerts: [],
    selectedOid: null,
    selectAbort: null,
    pendingOid: null,
    liveChoice: null,
    antaresAbort: null,
    currentItem: null,
    currentPhot: null,
    priorMode: 'sky',
    classFilter: '',
    domain: '',
    oodOnly: false,
    tnsOnly: false,
    sort: 'n_alerts',
    freshSnOnly: false,
    search: '',
    showErr: false,
    rangeMode: 'full',
    graphSource: 'antares',
    antaresShowErr: true,
    graphUnit: 'mag',
    antaresCache: {},
    cutoutMode: 'sky',
    previewVisit: null,
    epochPoints: [],
    selectedEpochIdx: -1,
    selectedEpoch: null,
    showAllProbs: false,
    limit: 200,
    total: 0,
    heartbeatTimer: null,
  },
};

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtProb(v) { return Number(v ?? 0).toFixed(3); }

function raToHms(raDeg) {
  const hrs = (((Number(raDeg) % 360) + 360) % 360) / 15;
  const h = Math.floor(hrs);
  const m = Math.floor((hrs - h) * 60);
  const s = ((hrs - h) * 60 - m) * 60;
  return `${String(h).padStart(2, '0')}h ${String(m).padStart(2, '0')}m ${s.toFixed(1).padStart(4, '0')}s`;
}

function decToDms(decDeg) {
  const sign = decDeg < 0 ? '−' : '+';
  const a = Math.abs(Number(decDeg));
  const d = Math.floor(a);
  const m = Math.floor((a - d) * 60);
  const s = ((a - d) * 60 - m) * 60;
  return `${sign}${String(d).padStart(2, '0')}° ${String(m).padStart(2, '0')}′ ${s.toFixed(0).padStart(2, '0')}″`;
}

function medianOf(arr) {
  const clean = arr.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (!clean.length) return 0;
  const mid = Math.floor(clean.length / 2);
  return clean.length % 2 ? clean[mid] : 0.5 * (clean[mid - 1] + clean[mid]);
}

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add('hidden'), 3200);
}

function getAuthHeaders(extra = {}) {
  const h = { ...extra };
  const tok = sessionStorage.getItem('roman_binml_admin_token');
  if (tok) h.Authorization = `Bearer ${tok}`;
  return h;
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, opts);
  if ((resp.status === 401 || resp.status === 403) && state.status?.admin_protected && opts.method === 'POST') {
    const tok = window.prompt('Admin Bearer token required for this action (stored for this browser tab only):');
    if (tok && tok.trim()) {
      sessionStorage.setItem('roman_binml_admin_token', tok.trim());
      const retryOpts = { ...opts, headers: getAuthHeaders(opts.headers || {}) };
      const resp2 = await fetch(url, retryOpts);
      if (!resp2.ok) throw new Error(`HTTP ${resp2.status}: ${await resp2.text()}`);
      return resp2.json();
    }
  }
  if (!resp.ok) {
    const txt = await resp.text();
    const error = new Error(`HTTP ${resp.status}: ${txt}`);
    error.status = resp.status;
    if (resp.status === 429) error.retryAfter = Number(resp.headers.get('Retry-After'));
    throw error;
  }
  return resp.json();
}

function parseConeSearch(text) {
  const s = String(text || '').trim();
  if (!s) return null;
  const toDeg = (val, unit) => {
    if (!val) return 0.5;
    let r = parseFloat(val);
    const u = String(unit || 'deg').toLowerCase();
    if (u === 'arcmin' || u === 'm' || u === "'") r /= 60;
    else if (u === 'arcsec' || u === 's' || u === '"') r /= 3600;
    return Math.max(0.0001, Math.min(45, r));
  };
  const mSex = s.match(/^(\d{1,2})\s*[:h\s]\s*(\d{1,2})\s*[:m\s]\s*(\d{1,2}(?:\.\d+)?)s?\s*[,;\s]+\s*([+-]?\d{1,2})\s*[:d°\s]\s*(\d{1,2})\s*[:m′'\s]\s*(\d{1,2}(?:\.\d+)?)[s″"]?(?:\s*[,;\s]+\s*(\d+(?:\.\d+)?)\s*(deg|d|arcmin|m|'|arcsec|s|")?)?$/i);
  if (mSex) {
    const rh = parseFloat(mSex[1]), rm = parseFloat(mSex[2]), rs = parseFloat(mSex[3]);
    const sign = mSex[4].startsWith('-') ? -1 : 1;
    const dd = Math.abs(parseFloat(mSex[4])), dm = parseFloat(mSex[5]), ds = parseFloat(mSex[6]);
    if (rh <= 24 && rm < 60 && rs < 60 && dd <= 90 && dm < 60 && ds < 60) {
      const ra = ((rh + rm / 60 + rs / 3600) * 15) % 360;
      const dec = sign * (dd + dm / 60 + ds / 3600);
      return { ra, dec, radius: toDeg(mSex[7], mSex[8]) };
    }
  }
  const m = s.match(/^([+-]?\d+(?:\.\d+)?)\s*(?:[,\s]+)\s*([+-]?\d+(?:\.\d+)?)(?:\s*(?:[,\s]+)\s*(\d+(?:\.\d+)?)\s*(deg|d|arcmin|m|'|arcsec|s|")?)?$/i);
  if (!m) return null;
  const ra = parseFloat(m[1]), dec = parseFloat(m[2]);
  if (ra < -360 || ra > 360 || dec < -90 || dec > 90) return null;
  return { ra: ((ra % 360) + 360) % 360, dec, radius: toDeg(m[3], m[4]) };
}

function buildFilterQueryParams({ includeLimit = false, includeTruth = false } = {}) {
  const params = new URLSearchParams({
    tier: state.tier,
    sort: state.sort,
    min_p_nonpspl: String(state.minPNonpspl),
  });
  if (state.vettingFilter !== 'ALL') params.set('vetting', state.vettingFilter);
  if (includeLimit) params.set('limit', '300');
  if (includeTruth && state.includeTruth) params.set('include_truth', 'true');
  const cone = parseConeSearch(state.search);
  if (cone) {
    params.set('ra', String(cone.ra));
    params.set('dec', String(cone.dec));
    params.set('radius', String(cone.radius));
  } else if (state.search.trim()) {
    params.set('search', state.search.trim());
  }
  return params;
}

const ROMAN_CLASS_TIERS = new Set(['MICROLENSING', 'ERUPTIVE', 'PERIODIC', 'LPV']);

function setActiveTier(tier) {
  state.tier = tier;
  document.querySelectorAll('#tierPills .queue-pill').forEach((p) => {
    p.classList.toggle('active', p.dataset.tier === tier);
  });
  const sel = document.getElementById('romanClassSelect');
  if (sel) {
    const isCls = ROMAN_CLASS_TIERS.has(tier);
    sel.value = isCls ? tier : '';
    sel.classList.toggle('active', isCls);
  }
}

/* Detect Roman F146 observing pauses (dt > 0.12 days ~= 2.9 hours) */
function detectPauseShapes(f146Days, originMjd = LSST_START_MJD) {
  if (!f146Days || f146Days.length < 3) return [];
  const sorted = [...f146Days].filter((d) => Number.isFinite(d) && d >= 0).sort((a, b) => a - b);
  const shapes = [];
  for (let i = 1; i < sorted.length; i++) {
    const dt = sorted[i] - sorted[i - 1];
    if (dt > 0.12 && dt < 15.0) {
      shapes.push({
        type: 'rect',
        xref: 'x',
        yref: 'paper',
        x0: dayToDateIso(sorted[i - 1], originMjd),
        x1: dayToDateIso(sorted[i], originMjd),
        y0: 0,
        y1: 1,
        fillcolor: 'rgba(255, 255, 255, 0.028)',
        line: { width: 0 },
        layer: 'below',
      });
    }
  }
  return shapes.slice(0, 60);
}

/* Bidirectional X-axis zoom/pan synchronization between Light Curve & Evolution plots */
function bindSyncZoom(lcEl, evoEl) {
  if (!lcEl || !evoEl) return;
  let syncing = false;
  const link = (src, dst) => {
    const sync = ev => {
      if (syncing || !ev) return;
      if (ev['xaxis.range[0]'] !== undefined && ev['xaxis.range[1]'] !== undefined) {
        syncing = true;
        Plotly.relayout(dst, { 'xaxis.range': [ev['xaxis.range[0]'], ev['xaxis.range[1]']] })
          .finally(() => { syncing = false; });
      } else if (ev['xaxis.autorange'] === true) {
        syncing = true;
        Plotly.relayout(dst, { 'xaxis.autorange': true })
          .finally(() => { syncing = false; });
      }
    };
    src.on('plotly_relayout', sync);
    return () => src.removeListener?.('plotly_relayout', sync);
  };
  const fromLightCurve = link(lcEl, evoEl), fromScores = link(evoEl, lcEl);
  return () => { fromLightCurve(); fromScores(); };
}

function formatRomanField(raw) {
  const s = String(raw || '').trim();
  if (!s) return 'Roman';
  if (/^GBTDS-/i.test(s)) return `Field ${s.replace(/^GBTDS-/i, '')}`;
  if (/^GBTDS$/i.test(s)) return 'Roman';
  return s;
}

function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function formatShortDate(mjd) {
  if (mjd == null || !Number.isFinite(Number(mjd))) return '—';
  const d = new Date((Number(mjd) - 40587.0) * DAY_MS);
  const mon = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][d.getUTCMonth()];
  return `${mon} ${d.getUTCDate()}`;
}

function percentile(sortedArr, p) {
  if (!sortedArr.length) return 0;
  const idx = (sortedArr.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  return lo === hi ? sortedArr[lo] : sortedArr[lo] + (sortedArr[hi] - sortedArr[lo]) * (idx - lo);
}

/* ---------------------------------------------------------------------- Status & Feed */
async function refreshStatus() {
  const s = await apiJson('/api/v1/status');
  state.status = s;
  const prov = s.provenance || {};

  const badge = document.getElementById('modeBadge');
  if (badge) {
    const label = s.mode === 'live' ? 'LIVE' : 'REPLAY';
    badge.innerHTML = `<span class="pulse-dot"></span> ${esc(label)}`;
    badge.className = `status-pill ${s.mode === 'live' ? 'is-live' : ''}`;
  }

  const lsstDot = document.getElementById('lsstOnlineDot');
  if (lsstDot) lsstDot.classList.toggle('hidden', !(state.lsst.status?.online ?? s.lsst_online));

  const replayCluster = document.getElementById('replayControls');
  if (replayCluster) replayCluster.classList.toggle('hidden', true);
  document.getElementById('truthToggleWrap')?.classList.toggle('hidden', !s.replay_enabled);
  document.getElementById('btnSimInject')?.classList.toggle('hidden', !s.replay_enabled);

  if (s.season_id) setText('seasonLabel', `ROMAN ${s.season_id.toUpperCase()}`);
  const day = Number(s.current_day || 0);
  setText('seasonDayLabel', `Day ${day.toFixed(1)} / 72.0`);
  const prog = document.getElementById('seasonProgress');
  if (prog) prog.style.width = `${Math.min(100, (day / 72) * 100)}%`;
  const stepBtn = document.getElementById('btnStep');
  if (stepBtn) stepBtn.disabled = day >= 72.0;

  const c = s.counts || {};
  const total = Number(c.total || 0);
  const nConf = Number(c.anomaly_confirmed || 0);
  const nCand = Number(c.anomaly_candidate || 0);
  const nOod = Number(c.ood_novelty || 0);
  const nPspl = Number(c.microlensing || 0);
  const nErupt = Number(c.eruptive_outburst ?? c.eruptive ?? 0);
  const nPer = Number(c.periodic_var || 0);
  const nLpv = Number(c.long_period_var || 0);

  setText('kpiTotal', total);
  setText('kpiConfirmed', nConf);
  setText('kpiOodSub', nOod);
  setText('optRomanPspl', `Single-Lens (${nPspl})`);
  setText('optRomanEruptive', `Eruptive (${nErupt})`);
  setText('optRomanPeriodic', `Periodic (${nPer})`);
  setText('optRomanLpv', `Long-Period (${nLpv})`);

  const anomThresh = Number(prov.anomaly_threshold || 0.9563);
  setText('evoThreshLabel', anomThresh.toFixed(4));

  const msPerEv = prov.last_ms_per_event != null ? `${Number(prov.last_ms_per_event).toFixed(2)} ms/star` : 'ready';
  const ensTag = prov.n_ensemble > 1 ? ` · ${prov.n_ensemble}×Ens` : '';
  setText('kpiLatencyInline', `${msPerEv} (${(prov.backend || 'cpu').toUpperCase()}${ensTag})`);

  const denom = Math.max(total, 1);
  const segs = [
    ['NonPSPL', Number(c.label_nonpspl ?? (nConf + nCand))],
    ['PSPL', Number(c.label_pspl ?? nPspl)],
    ['Eruptive', Number(c.eruptive ?? nErupt)],
    ['PeriodicVar', nPer],
    ['LongPeriodVar', nLpv],
    ['Flat', Number(c.label_flat ?? 0)],
  ].filter(([, v]) => v > 0);
  const specEl = document.getElementById('populationSpectrum');
  if (specEl) {
    specEl.innerHTML = segs
      .map(([k, v]) => `<div class="spectrum-seg" style="width:${(v / denom * 100).toFixed(2)}%;background:${CLASS_COLORS[k]}" title="${k}: ${v} stars (${(v / denom * 100).toFixed(1)}%)"></div>`)
      .join('');
  }

  renderProvenanceAndApi(s);
}

async function refreshAlerts({ forceSelectFirst = false } = {}) {
  const params = buildFilterQueryParams({ includeLimit: true, includeTruth: true });
  const data = await apiJson(`/api/v1/alerts?${params.toString()}`);
  state.alerts = data.alerts || [];
  document.getElementById('tableCount').textContent = `${data.count} / ${data.total} stars`;

  const csvParams = buildFilterQueryParams({ includeLimit: false, includeTruth: false });
  document.getElementById('btnExportCsv').href = `/api/v1/alerts.csv?${csvParams.toString()}`;

  renderAlertTable();

  if (state.activeView === 'stream') {
    if (forceSelectFirst && state.alerts.length > 0) {
      await selectStar(state.alerts[0].oid, { silentMissing: true });
    } else if (state.selectedOid && state.alerts.some((a) => a.oid === state.selectedOid)) {
      await selectStar(state.selectedOid, { silentMissing: true });
    } else if (state.alerts.length > 0) {
      const urlOid = new URLSearchParams(window.location.search).get('oid');
      const initial = (urlOid && state.alerts.some((a) => a.oid === urlOid)) ? urlOid : state.alerts[0].oid;
      await selectStar(initial, { silentMissing: true });
    }
  }
}

function renderAlertTable() {
  const listEl = document.getElementById('alertTableBody');
  if (!listEl) return;

  if (!state.alerts.length) {
    listEl.innerHTML = `
      <div class="empty-state">
        <div>No Roman stars match the current filters.</div>
        <button class="btn btn-ghost btn-sm" id="btnResetRomanFilters">Show all stars</button>
      </div>`;
    document.getElementById('btnResetRomanFilters')?.addEventListener('click', () => {
      state.search = '';
      state.minPNonpspl = 0;
      state.vettingFilter = 'ALL';
      const sInp = document.getElementById('searchInput');
      if (sInp) sInp.value = '';
      const sl = document.getElementById('minPSlider');
      if (sl) sl.value = '0';
      setText('minPVal', '0.00');
      document.getElementById('btnUnvettedOnly')?.classList.remove('active');
      setActiveTier('ALL');
      refreshAlerts();
    });
    return;
  }

  const anomThresh = Number(state.status?.provenance?.anomaly_threshold || 0.9563);

  listEl.innerHTML = state.alerts.map((ev) => {
    const sel = ev.oid === state.selectedOid ? 'selected' : '';
    const dP = Number(ev.delta_p_nonpspl || 0);
    const dStr = `${dP >= 0 ? '+' : ''}${dP.toFixed(2)}`;
    const col = CLASS_COLORS[ev.latest_label] || '#9CA3B2';
    const tierCol = TIER_COLORS[ev.alert_tier] || '#7B8394';
    const tierLabel = String(ev.alert_tier || 'NONE')
      .replace('ANOMALY_', '')
      .replace('OOD_NOVELTY', 'OOD')
      .replace('ERUPTIVE_OUTBURST', 'Eruptive')
      .replace('VARIABLE_ACTIVE', ev.latest_label === 'PeriodicVar' ? 'Periodic' : 'Long-Per')
      .replace('MICROLENSING', 'Single-Lens')
      .replace('NONE', 'Quiet');

    const pAnomCol = ev.p_nonpspl >= anomThresh ? 'var(--c-nonpspl)' : (ev.p_nonpspl >= 0.5 ? 'var(--text-bright)' : 'var(--text-dim)');
    const extras = [];
    if (ev.human_disposition) extras.push(`<span class="q-tns">${esc(ev.human_disposition)}</span>`);
    if (state.includeTruth && ev.sim_truth) extras.push(`<span class="q-tns">Truth: ${esc(ev.sim_truth)}</span>`);

    return `
      <button type="button" class="queue-row ${sel}" data-oid="${esc(ev.oid)}" role="option" aria-selected="${sel ? 'true' : 'false'}">
        <div class="q-line-1">
          <span class="q-id mono">${esc(ev.oid)}</span>
          <span class="q-class mono" style="color:${pAnomCol}"><span class="q-dot" style="background:${col}"></span>${esc(ev.latest_label)} · ${fmtProb(ev.p_nonpspl)}</span>
        </div>
        <div class="q-line-2">
          <span class="q-sub-left">
            <span style="color:${tierCol}">${esc(tierLabel)}</span>
            <span>· ${esc(formatRomanField(ev.field))}</span>
            ${extras.join(' ')}
          </span>
          <span class="q-sub-right mono">ΔP ${dStr}</span>
        </div>
      </button>
    `;
  }).join('');

  listEl.querySelectorAll('.queue-row[data-oid]').forEach((row) => {
    row.addEventListener('click', () => selectStar(row.dataset.oid));
  });
}

/* ---------------------------------------------------------------------- Star Inspector */
async function selectStar(oid, { silentMissing = false } = {}) {
  if (state.selectAbort) state.selectAbort.abort();
  const ctrl = new AbortController();
  state.selectAbort = ctrl;
  try {
    const truthQ = state.includeTruth ? '?include_truth=true' : '';
    const [detail, lc] = await Promise.all([
      apiJson(`/api/v1/alerts/${encodeURIComponent(oid)}${truthQ}`, { signal: ctrl.signal }),
      apiJson(`/api/v1/alerts/${encodeURIComponent(oid)}/lightcurve`, { signal: ctrl.signal }),
    ]);
    if (ctrl.signal.aborted) return;

    state.selectedOid = oid;
    state.currentDetail = detail;
    state.currentLc = lc;
    state.inspPeriodogram = null;
    const peakEl = document.getElementById('inspPeakChips');
    if (peakEl) peakEl.innerHTML = '';

    if (state.activeView === 'stream') {
      const u = new URL(window.location.href);
      u.searchParams.set('view', 'stream');
      u.searchParams.set('oid', oid);
      window.history.replaceState({}, '', u.toString());
    }

    document.querySelectorAll('#alertTableBody [data-oid]').forEach((row) => {
      const isSel = row.dataset.oid === oid;
      row.classList.toggle('selected', isSel);
      row.setAttribute('aria-selected', isSel ? 'true' : 'false');
    });

    renderInspector(detail, lc);
  } catch (err) {
    if (err.name === 'AbortError') return;
    if (!silentMissing) showToast(`Failed to load ${oid}: ${err.message}`);
  }
}

function renderInspector(detail, lc) {
  const ev = detail.event;
  document.getElementById('inspectorEmpty').classList.add('hidden');
  document.getElementById('inspectorContent').classList.remove('hidden');

  document.getElementById('inspOid').textContent = ev.oid;
  const tierEl = document.getElementById('inspTier');
  const safeTier = String(ev.alert_tier || 'NONE').replace(/[^A-Z0-9_-]/gi, '');
  tierEl.textContent = ev.alert_tier;
  tierEl.className = `tier-badge tier-${safeTier}`;
  const lblEl = document.getElementById('inspLabel');
  lblEl.textContent = ev.latest_label;
  lblEl.style.color = CLASS_COLORS[ev.latest_label] || '#f8fafc';

  const oodEl = document.getElementById('inspOodBadge');
  oodEl.classList.toggle('hidden', !ev.ood_flag);

  document.getElementById('inspCoords').textContent =
    `${raToHms(ev.ra_deg)}  ${decToDms(ev.dec_deg)}  ·  (${Number(ev.ra_deg).toFixed(4)}°, ${Number(ev.dec_deg).toFixed(4)}°)  ·  l=${Number(ev.galactic_l).toFixed(2)}° b=${Number(ev.galactic_b).toFixed(2)}°`;

  const baseEl = document.getElementById('inspBaseline');
  if (baseEl) {
    baseEl.textContent = `F146 ${Number(ev.m_base_ref).toFixed(2)} mag`;
    baseEl.title = `Baseline source: ${ev.baseline_source || 'auto'}`;
  }

  // Signed max-excursion Peak ΔF146 (captures BOTH brightening spikes ↑ AND transit/eclipse dips ↓!)
  const f146Pts = (lc.bands && lc.bands.F146) || [];
  let peakDeltaStr = 'ΔF146 —';
  if (f146Pts.length) {
    const base = Number(ev.m_base_ref);
    const mags = f146Pts.map((p) => Number(p.mag));
    const brightDm = Math.min(...mags) - base; // negative = brighter
    const dimDm = Math.max(...mags) - base;    // positive = dimmer
    const dm = Math.abs(dimDm) > Math.abs(brightDm) ? dimDm : brightDm;
    const arrow = dm <= 0 ? '↑' : '↓';
    peakDeltaStr = `Peak ΔF146: ${arrow} ${dm >= 0 ? '+' : ''}${dm.toFixed(3)} mag`;
  }
  document.getElementById('inspPeakDelta').textContent = peakDeltaStr;
  document.getElementById('inspNdet').textContent = `F146:${ev.n_f146} · F087:${ev.n_f087} · F213:${ev.n_f213}`;

  const eEl = document.getElementById('inspEnergy');
  if (ev.energy_score != null) {
    const ensPart = ev.epistemic_std != null ? ` · σ_ens=${Number(ev.epistemic_std).toFixed(3)}` : '';
    eEl.textContent = `E=${Number(ev.energy_score).toFixed(2)}${ensPart}`;
    eEl.className = ev.ood_flag ? 'meta-chip meta-chip-ood mono' : 'meta-chip mono';
  } else {
    eEl.textContent = 'E —';
    eEl.className = 'meta-chip mono';
  }

  document.getElementById('btnEventCsv').href = `/api/v1/alerts/${encodeURIComponent(ev.oid)}/export.csv`;

  const truthBadge = document.getElementById('inspTruthBadge');
  if (ev.sim_truth) {
    truthBadge.textContent = `Truth: ${ev.sim_truth}`;
    truthBadge.classList.remove('hidden');
  } else {
    truthBadge.classList.add('hidden');
  }

  const probs = detail.probabilities || [];
  document.getElementById('inspTopConf').textContent = probs.length
    ? `${probs[0].cls} ${(Number(probs[0].prob) * 100).toFixed(1)}%`
    : '—';

  renderProbBars(probs);
  renderVettingHistory(detail.vetting || [], ev.human_disposition || '');
  renderRomanCutout(ev);
  renderInspectorLightcurveView();
  renderXmatchCards(detail.catalogs || []);
  if (document.getElementById('romanSkyDrawer')?.open) {
    renderAladinCutout(ev.ra_deg, ev.dec_deg);
  }
}

function renderRomanCutout(ev) {
  const img = document.getElementById('romanCutoutImg');
  const fb = document.getElementById('romanCutoutFallback');
  const link = document.getElementById('romanCutoutLink');
  const cap = document.getElementById('romanCutoutCaption');
  if (!img) return;
  const ra = Number(ev?.ra_deg);
  const dec = Number(ev?.dec_deg);
  if (!Number.isFinite(ra) || !Number.isFinite(dec)) {
    img.classList.add('hidden');
    fb?.classList.remove('hidden');
    return;
  }
  const raS = ra.toFixed(6);
  const decS = dec.toFixed(6);
  const urls = [
    { label: 'DECaPS2 · 1.5′', url: `https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS/P/DECaPS/DR2/color&width=220&height=220&fov=0.025&projection=TAN&coordsys=icrs&ra=${raS}&dec=${decS}&format=jpg` },
    { label: '2MASS IR · 1.5′', url: `https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS/P/2MASS/color&width=220&height=220&fov=0.025&projection=TAN&coordsys=icrs&ra=${raS}&dec=${decS}&format=jpg` },
    { label: 'DSS2 · 1.8′', url: `https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS/P/DSS2/color&width=220&height=220&fov=0.03&projection=TAN&coordsys=icrs&ra=${raS}&dec=${decS}&format=jpg` },
  ];
  if (link) link.href = `https://aladin.cds.unistra.fr/AladinLite/?target=${raS}%20${decS}&fov=0.04&survey=P%2FDECaPS%2FDR2%2Fcolor`;
  let idx = 0;
  img.classList.remove('hidden', 'pixelated-stamp');
  fb?.classList.add('hidden');
  img.onerror = () => {
    idx += 1;
    if (idx < urls.length) {
      if (cap) cap.textContent = urls[idx].label;
      img.src = urls[idx].url;
    } else {
      img.classList.add('hidden');
      fb?.classList.remove('hidden');
    }
  };
  if (cap) cap.textContent = urls[0].label;
  img.src = urls[0].url;
}

function renderProbBars(classes) {
  const el = document.getElementById('inspProbBars');
  el.innerHTML = classes.map((c) => {
    const pct = (Number(c.prob) * 100).toFixed(1);
    const col = CLASS_COLORS[c.cls] || '#9AA1AE';
    return `
      <div class="pbar-row">
        <div class="pbar-top">
          <span style="color:${Number(c.prob) > 0.2 ? '#F3F4F6' : '#7C8494'}">${esc(c.cls)}</span>
          <strong class="mono">${pct}%</strong>
        </div>
        <div class="pbar-track"><div class="pbar-fill" style="width:${pct}%;background:${col}"></div></div>
      </div>`;
  }).join('');
}

/* ---------------------------------------------------------------------- Shared Scientific Plotters */
function normalizeLcBands(lcObj, t0Mjd) {
  const out = {};
  for (const band of ['F146', 'F087', 'F213']) {
    const raw = (lcObj.bands && lcObj.bands[band]) || [];
    out[band] = raw.map((p) => ({
      day: p.day !== undefined ? Number(p.day) : +(Number(p.mjd) - t0Mjd).toFixed(5),
      mag: Number(p.mag),
      err: p.mag_err != null ? Number(p.mag_err) : (p.magErr != null ? Number(p.magErr) : null),
    }));
  }
  return out;
}

function renderLightcurveShared({
  lcPlotId, evoPlotId, bandsObj, mBaseRef, xEnd, evolution, threshold,
  mode, magScale, showErr, visibleBands, period, periodogram, onPickPeriod,
  originMjd = LSST_START_MJD,
}) {
  const lcEl = document.getElementById(lcPlotId);
  const evoEl = document.getElementById(evoPlotId);
  if (!window.Plotly || !lcEl) return;

  const safeOriginMjd = Math.max(LSST_START_MJD, Number(originMjd || LSST_START_MJD));
  const xStartIso = dayToDateIso(0, safeOriginMjd);
  const xEndIso = dayToDateIso(xEnd, safeOriginMjd);
  const startLabel = formatUtcDate(safeOriginMjd);

  const f146Days = (bandsObj.F146 || []).map((p) => p.day).filter((d) => d >= 0);
  const pauseShapes = detectPauseShapes(f146Days, safeOriginMjd);

  if (mode === 'periodogram') {
    if (!periodogram || !periodogram.periods || !periodogram.periods.length) {
      lcEl.innerHTML = '<div class="muted" style="padding:24px;text-align:center">Computing Generalized Lomb–Scargle periodogram…</div>';
    } else {
      const trace = {
        x: periodogram.periods,
        y: periodogram.powers,
        mode: 'lines',
        type: 'scatter',
        name: 'GLS Power',
        line: { color: '#818CF8', width: 1.6 },
        fill: 'tozeroy',
        fillcolor: 'rgba(129, 140, 248, 0.10)',
        hovertemplate: 'Period <b>%{x:.4f} d</b> · Power <b>%{y:.3f}</b><extra></extra>',
      };
      const peakTrace = {
        x: (periodogram.peaks || []).map((pk) => pk.period_d),
        y: (periodogram.peaks || []).map((pk) => pk.power),
        mode: 'markers+text',
        type: 'scatter',
        text: (periodogram.peaks || []).slice(0, 3).map((pk) => `${pk.period_d.toFixed(3)}d`),
        textposition: 'top center',
        textfont: { size: 9.5, color: '#F3F4F6', family: 'JetBrains Mono, monospace' },
        marker: { color: '#FF6B4A', size: 7.5, symbol: 'diamond', line: { color: '#050608', width: 1 } },
        hovertemplate: 'Peak <b>%{x:.4f} d</b> · Power %{y:.3f} (click to phase-fold)<extra></extra>',
      };
      const shapes = [];
      if (periodogram.fap_1pct_power > 0) {
        shapes.push({
          type: 'line', xref: 'paper', x0: 0, x1: 1,
          y0: periodogram.fap_1pct_power, y1: periodogram.fap_1pct_power,
          line: { color: 'rgba(245, 158, 11, 0.55)', width: 1.0, dash: 'dash' },
        });
      }
      if (periodogram.fap_01pct_power > 0) {
        shapes.push({
          type: 'line', xref: 'paper', x0: 0, x1: 1,
          y0: periodogram.fap_01pct_power, y1: periodogram.fap_01pct_power,
          line: { color: 'rgba(255, 107, 74, 0.68)', width: 1.0, dash: 'dot' },
        });
      }
      const maxPw = Math.max(0.25, ...periodogram.powers, periodogram.fap_01pct_power || 0);
      Plotly.react(lcEl, [trace, peakTrace], {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: PLOTLY_FONT,
        hoverlabel: PLOTLY_HOVERLABEL,
        margin: { l: 54, r: 14, t: 10, b: 38 },
        hovermode: 'closest',
        showlegend: false,
        xaxis: makeObsidianAxis('Trial Period (days, log scale)', { type: 'log' }),
        yaxis: makeObsidianAxis('GLS Power', { range: [0, Math.min(1.08, maxPw * 1.16)] }),
        shapes,
        annotations: periodogram.fap_01pct_power > 0 ? [{
          xref: 'paper', x: 0.99, y: periodogram.fap_01pct_power, xanchor: 'right', yanchor: 'bottom',
          text: '0.1% / 1% FAP', showarrow: false, font: { size: 9, color: '#F59E0B', family: 'JetBrains Mono, monospace' },
        }] : [],
      }, { displayModeBar: false, responsive: true });

      lcEl.removeAllListeners?.('plotly_click');
      lcEl.on('plotly_click', (evt) => {
        const px = evt.points?.[0]?.x;
        if (px && Number.isFinite(px) && onPickPeriod) onPickPeriod(Number(px));
      });
    }
  } else if (mode === 'phase') {
    const P = Math.max(0.04, Number(period || 1.0));
    const t0Ref = periodogram?.peaks?.[0]?.t0_ref || 0;
    const traces = [];
    let f146Folded = [];
    for (const band of ['F146', 'F087', 'F213']) {
      if (!visibleBands[band]) continue;
      const pts = bandsObj[band] || [];
      if (!pts.length) continue;
      const refMag = magScale === 'delta' ? (band === 'F146' ? mBaseRef : medianOf(pts.map((p) => p.mag))) : 0;
      const xs = [], ys = [], errs = [];
      for (const p of pts) {
        const ph = ((((p.day - t0Ref) / P) % 1) + 1) % 1;
        const yv = magScale === 'delta' ? (p.mag - refMag) : p.mag;
        xs.push(ph); ys.push(yv); errs.push(p.err ?? 0);
        if (ph > 0.75) { xs.push(ph - 1); ys.push(yv); errs.push(p.err ?? 0); }
        if (ph < 0.25) { xs.push(ph + 1); ys.push(yv); errs.push(p.err ?? 0); }
        if (band === 'F146') f146Folded.push([ph, yv]);
      }
      const tr = {
        x: xs, y: ys, mode: 'markers', type: 'scatter', name: band,
        marker: { color: BAND_COLORS[band], size: band === 'F146' ? 3.8 : 5.5, opacity: band === 'F146' ? 0.6 : 0.9 },
        customdata: errs,
        hovertemplate: `<b>${band}</b> φ=%{x:.3f} · <b>%{y:.4f}</b> (±%{customdata:.4f})<extra></extra>`,
      };
      if (showErr) tr.error_y = { type: 'data', array: errs, visible: true, thickness: 1, width: 0, color: 'rgba(255, 255, 255, 0.24)' };
      traces.push(tr);
    }
    // 30-bin phase average curve on F146 (makes 0.015-mag transits & eclipses crystal clear!)
    if (f146Folded.length >= 20) {
      const nBins = 30;
      const sums = new Array(nBins).fill(0), cnts = new Array(nBins).fill(0);
      for (const [ph, yv] of f146Folded) {
        const bi = Math.min(nBins - 1, Math.floor(ph * nBins));
        sums[bi] += yv; cnts[bi] += 1;
      }
      const bx = [], by = [];
      for (let cycle = -1; cycle <= 1; cycle++) {
        for (let bi = 0; bi < nBins; bi++) {
          if (!cnts[bi]) continue;
          const phi = cycle + (bi + 0.5) / nBins;
          if (phi >= -0.25 && phi <= 1.25) {
            bx.push(phi); by.push(sums[bi] / cnts[bi]);
          }
        }
      }
      traces.push({
        x: bx, y: by, mode: 'lines', type: 'scatter', name: 'F146 Binned',
        line: { color: '#F3F4F6', width: 2.0 },
        hovertemplate: 'Binned φ=%{x:.3f} · <b>%{y:.4f}</b><extra></extra>',
      });
    }
    Plotly.react(lcEl, traces, {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: PLOTLY_FONT,
      hoverlabel: PLOTLY_HOVERLABEL,
      margin: { l: 54, r: 14, t: 10, b: 38 },
      hovermode: 'closest',
      showlegend: false,
      xaxis: makeObsidianAxis(`Orbital / Pulsation Phase (P = ${P.toFixed(4)} d)`, { range: [-0.25, 1.25] }),
      yaxis: makeObsidianAxis(magScale === 'delta' ? 'Δmag (bright ↑)' : 'AB Mag (bright ↑)', { autorange: 'reversed' }),
      shapes: [
        { type: 'line', x0: 0, x1: 0, yref: 'paper', y0: 0, y1: 1, line: { color: 'rgba(255, 255, 255, 0.14)', width: 1, dash: 'dot' } },
        { type: 'line', x0: 1, x1: 1, yref: 'paper', y0: 0, y1: 1, line: { color: 'rgba(255, 255, 255, 0.14)', width: 1, dash: 'dot' } },
        ...(magScale === 'delta' ? [{ type: 'line', x0: -0.25, x1: 1.25, y0: 0, y1: 0, line: { color: 'rgba(255, 255, 255, 0.22)', width: 1, dash: 'dash' } }] : []),
      ],
    }, { displayModeBar: false, responsive: true });
  } else {
    // Time Series Mode (Δmag Aligned OR Raw AB Mag, ±1σ error bars, shaded F146 pauses, anchored at LSST start date)
    const traces = [];
    for (const band of ['F146', 'F087', 'F213']) {
      if (!visibleBands[band]) continue;
      const pts = (bandsObj[band] || []).filter((p) => Number.isFinite(p.day) && p.day >= 0);
      if (!pts.length) continue;
      const refMag = magScale === 'delta' ? (band === 'F146' ? mBaseRef : medianOf(pts.map((p) => p.mag))) : 0;
      const xs = pts.map((p) => dayToDateIso(p.day, safeOriginMjd));
      const ys = pts.map((p) => magScale === 'delta' ? +(p.mag - refMag).toFixed(5) : p.mag);
      const errs = pts.map((p) => p.err ?? 0);
      const tr = {
        x: xs, y: ys, mode: 'markers', type: 'scatter', name: band,
        marker: { color: BAND_COLORS[band], size: band === 'F146' ? 4.0 : 5.8, opacity: band === 'F146' ? 0.88 : 0.96 },
        customdata: pts.map((p) => [p.err ?? 0, p.day.toFixed(2), (safeOriginMjd + p.day).toFixed(2)]),
        hovertemplate: magScale === 'delta'
          ? `<b>${band}</b> %{x|%Y-%m-%d %H:%M} UTC (MJD %{customdata[2]}) · <b>Δ%{y:+.4f}</b> (±%{customdata[0]:.4f})<extra></extra>`
          : `<b>${band}</b> %{x|%Y-%m-%d %H:%M} UTC (MJD %{customdata[2]}) · <b>%{y:.4f} mag</b> (±%{customdata[0]:.4f})<extra></extra>`,
      };
      if (showErr) tr.error_y = { type: 'data', array: errs, visible: true, thickness: 1, width: 0, color: 'rgba(255, 255, 255, 0.26)' };
      traces.push(tr);
    }
    const baseY = magScale === 'delta' ? 0 : mBaseRef;
    Plotly.react(lcEl, traces, {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: PLOTLY_FONT,
      hoverlabel: PLOTLY_HOVERLABEL,
      margin: { l: 54, r: 14, t: 8, b: 38 },
      hovermode: 'closest',
      showlegend: false,
      xaxis: makeObsidianAxis(`Observation Date — UTC (from ${startLabel} · LSST Start)`, { type: 'date', range: [xStartIso, xEndIso] }),
      yaxis: makeObsidianAxis(magScale === 'delta' ? 'Δmag Aligned (bright ↑)' : 'AB Mag (bright ↑)', { autorange: 'reversed' }),
      shapes: [
        ...pauseShapes,
        { type: 'line', xref: 'paper', x0: 0, x1: 1, y0: baseY, y1: baseY, line: { color: 'rgba(255, 255, 255, 0.22)', width: 1, dash: 'dash' } },
      ],
      annotations: [{
        xref: 'paper', x: 0.99, y: baseY, xanchor: 'right', yanchor: 'bottom',
        text: magScale === 'delta' ? `baseline Δm=0 (F146 ${Number(mBaseRef).toFixed(2)})` : `m_base ${Number(mBaseRef).toFixed(2)}`,
        showarrow: false, font: { size: 9.5, color: '#6E7685', family: 'JetBrains Mono, monospace' },
      }],
    }, { displayModeBar: false, responsive: true });
  }

  // Always render Evolution plot with aligned margins, linear curves (no spline overshoot!), and pause shading
  if (evoEl && evolution) {
    const validEvo = evolution.filter((r) => Number.isFinite(Number(r.day)) && Number(r.day) >= 0);
    const dates = validEvo.map((r) => dayToDateIso(r.day, safeOriginMjd));
    const mjds = validEvo.map(r => safeOriginMjd + Number(r.day));
    const series = [
      ['NonPSPL', 'p_nonpspl', 2.2],
      ['PSPL', 'p_pspl', 1.9],
      ['Eruptive', 'p_eruptive', 1.7],
      ['PeriodicVar', 'p_periodic', 1.5],
      ['LongPeriodVar', 'p_lpv', 1.5],
      ['Flat', 'p_flat', 1.1],
    ];
    const evoTraces = series.map(([name, key, width]) => ({
      x: dates,
      y: validEvo.map((r) => r[key]),
      mode: 'lines+markers',
      name,
      line: { color: CLASS_COLORS[name], width, shape: 'linear' },
      marker: { size: 3.5, line: { width: 0 } },
      customdata: mjds,
      hovertemplate: `${name} · %{y:.3f}<extra></extra>`,
    }));
    renderProbabilityChart(evoEl, evoTraces, {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: PLOTLY_FONT,
      hoverlabel: PLOTLY_HOVERLABEL,
      margin: { l: 54, r: 14, t: 22, b: 36 },
      hovermode: 'x unified',
      xaxis: makeObsidianAxis('Date (UTC) · MJD', { type: 'date', range: [xStartIso, xEndIso], hoverformat: '%d %b %Y %H:%M:%S UTC' }),
      yaxis: makeObsidianAxis('Prob', { range: [-0.02, 1.05], dtick: 0.25 }),
      legend: {
        orientation: 'h',
        y: 1.24,
        x: 0,
        bgcolor: 'rgba(0,0,0,0)',
        font: { size: 10, color: '#9AA1AE', family: 'JetBrains Mono, monospace' },
        itemsizing: 'constant',
      },
      shapes: [
        ...pauseShapes,
        { type: 'line', xref: 'paper', x0: 0, x1: 1, y0: threshold, y1: threshold, line: { color: 'rgba(255, 107, 74, 0.68)', width: 1.15, dash: 'dot' } },
      ],
    }, mjds, '%{x|%Y-%m-%d %H:%M:%S} UTC<br>MJD %{customdata:.5f}', mode === 'time' ? lcEl : null);
  }
}

async function ensureInspectorPeriodogram() {
  if (!state.selectedOid || state.inspPeriodogram) return;
  try {
    const pg = await apiJson(`/api/v1/alerts/${encodeURIComponent(state.selectedOid)}/periodogram`);
    state.inspPeriodogram = pg;
    if (pg.best_period) {
      state.inspPeriod = pg.best_period;
      document.getElementById('inspPeriodInput').value = pg.best_period.toFixed(4);
    }
    renderPeakChips('inspPeakChips', pg.peaks || [], (p) => {
      state.inspPeriod = p;
      document.getElementById('inspPeriodInput').value = p.toFixed(4);
      setInspLcMode('phase');
    });
  } catch (err) {
    showToast(`Periodogram error: ${err.message}`);
  }
}

function renderPeakChips(containerId, peaks, onClick) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = (peaks || []).slice(0, 4).map((pk) =>
    `<button class="peak-chip" data-p="${pk.period_d}" title="Power ${pk.power} · FAP ${pk.fap}">P=${pk.period_d.toFixed(3)}d</button>`
  ).join('');
  el.querySelectorAll('.peak-chip').forEach((b) => {
    b.addEventListener('click', () => onClick(parseFloat(b.dataset.p)));
  });
}

function setInspLcMode(mode) {
  state.inspLcMode = mode;
  document.querySelectorAll('#inspLcModeTabs .seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.lcMode === mode));
  document.getElementById('inspPhaseBar').classList.toggle('hidden', mode === 'time');
  renderInspectorLightcurveView();
}

async function renderInspectorLightcurveView() {
  if (!state.currentDetail || !state.currentLc) return;
  const ev = state.currentDetail.event;
  const t0 = Number(state.currentLc.t_start_mjd || 0);
  const bandsObj = normalizeLcBands(state.currentLc, t0);
  const maxDay = Math.max(Number(state.status?.current_day || 4), 4);
  const xEnd = Math.min(72, maxDay + 1.5);
  const thresh = Number(state.status?.provenance?.anomaly_threshold || 0.9563);

  if ((state.inspLcMode === 'periodogram' || state.inspLcMode === 'phase') && !state.inspPeriodogram) {
    await ensureInspectorPeriodogram();
  }
  renderLightcurveShared({
    lcPlotId: 'lcPlot',
    evoPlotId: 'evoPlot',
    bandsObj,
    mBaseRef: Number(ev.m_base_ref),
    xEnd,
    originMjd: LSST_START_MJD,
    evolution: state.currentDetail.evolution || [],
    threshold: thresh,
    mode: state.inspLcMode,
    magScale: state.inspMagScale,
    showErr: state.inspShowErr,
    visibleBands: state.inspBands,
    period: state.inspPeriod,
    periodogram: state.inspPeriodogram,
    onPickPeriod: (p) => {
      state.inspPeriod = p;
      document.getElementById('inspPeriodInput').value = p.toFixed(4);
      setInspLcMode('phase');
    },
  });
}

/* ---------------------------------------------------------------------- Collaborator Vetting */
function renderVettingHistory(records, currentDisp) {
  if (currentDisp) {
    state.selectedDisp = currentDisp;
  }
  document.querySelectorAll('#vetDispPills .vet-pill').forEach((p) => {
    p.classList.toggle('active', p.dataset.disp === state.selectedDisp);
  });
  const list = document.getElementById('vetHistoryList');
  if (!records || !records.length) {
    list.innerHTML = `<div class="muted" style="font-size:10.5px">No dispositions yet — select a classification above and click Save.</div>`;
    return;
  }
  list.innerHTML = records.slice(0, 6).map((r) => `
    <div class="vet-entry">
      <span><strong class="vet-tag">${esc(r.disposition)}</strong> <span class="mono" style="color:#D2D6DF">${esc(r.reviewer)}</span> ${r.note ? `— ${esc(r.note)}` : ''}</span>
      <span class="muted mono">${esc((r.created_utc || '').slice(5, 16))}</span>
    </div>`).join('');
}

async function submitVetting() {
  if (!state.selectedOid) return;
  const reviewer = (document.getElementById('vetReviewerInput').value || 'observer').trim();
  localStorage.setItem('roman_binml_reviewer', reviewer);
  const note = document.getElementById('vetNoteInput').value.trim();
  const btn = document.getElementById('btnSubmitVet');
  btn.disabled = true;
  try {
    const res = await apiJson(`/api/v1/alerts/${encodeURIComponent(state.selectedOid)}/vetting`, {
      method: 'POST',
      headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ reviewer, disposition: state.selectedDisp, note }),
    });
    document.getElementById('vetNoteInput').value = '';
    renderVettingHistory(res.records || [], state.selectedDisp);
    showToast(`Saved ${state.selectedDisp} for ${state.selectedOid}`);
    await refreshStatus();
    await refreshAlerts();
  } catch (err) {
    showToast(`Vetting failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

/* ---------------------------------------------------------------------- Cross-Match & Aladin */
function renderXmatchCards(matches) {
  const el = document.getElementById('inspXmatchGrid');
  if (!matches || !matches.length) {
    el.innerHTML = `<div class="muted xmatch-placeholder">Not cross-matched yet. Click <strong>Run Cross-Match</strong> to query SIMBAD TAP, AAVSO VSX, and ESA Gaia DR3 (cached in SQLite).</div>`;
    return;
  }
  el.innerHTML = matches.map((m) => {
    const isHit = Boolean(m.matched);
    const isVar = isHit && (m.catalog === 'VSX' || String(m.otype || '').includes('V'));
    const cardCls = isVar ? 'xm-card xm-var' : (isHit ? 'xm-card xm-hit' : 'xm-card');
    let main = 'No match within cone';
    let sub = m.status === 'error' ? `Error: ${m.raw?.error || 'timeout'}` : 'Uncatalogued position';
    if (isHit) {
      main = m.match_name || 'Matched source';
      const parts = [];
      if (m.otype) parts.push(m.otype);
      if (m.sep_arcsec != null) parts.push(`${Number(m.sep_arcsec).toFixed(2)}″`);
      if (m.period_days != null) parts.push(`P=${Number(m.period_days).toFixed(2)}d`);
      if (m.mag_g != null) parts.push(`G=${Number(m.mag_g).toFixed(2)}`);
      if (m.bp_rp != null) parts.push(`BP−RP=${Number(m.bp_rp).toFixed(2)}`);
      if (m.parallax_mas != null) parts.push(`ϖ=${Number(m.parallax_mas).toFixed(2)}`);
      sub = parts.join(' · ');
    }
    return `
      <div class="${cardCls}">
        <div class="xm-cat">${esc(m.catalog)}</div>
        <div class="xm-main">${esc(main)}</div>
        <div class="xm-sub mono">${esc(sub)}</div>
      </div>`;
  }).join('');
}

async function renderAladinCutout(raDeg, decDeg) {
  const box = document.getElementById('aladinContainer');
  const survey = document.getElementById('aladinSurvey').value;
  state.aladinTarget = { raDeg, decDeg, survey, fov: state.aladinFov };
  if (state.aladinInstance) {
    state.aladinInstance.setImageSurvey(survey);
    state.aladinInstance.setFoV(state.aladinFov);
    state.aladinInstance.gotoRaDec(raDeg, decDeg);
    return;
  }
  if (state.aladinInitializing) return;
  state.aladinInitializing = true;
  try {
    // Only the expanded Roman sky drawer needs this viewer.
    if (!window.A) {
      await new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = 'https://aladin.cds.unistra.fr/AladinLite/api/v3/latest/aladin.js';
        script.onload = resolve;
        script.onerror = reject;
        document.head.appendChild(script);
      });
    }
    await window.A.init;
    const tgt = state.aladinTarget;
    box.textContent = '';
    state.aladinInstance = window.A.aladin('#aladinContainer', {
      survey: tgt.survey,
      fov: tgt.fov,
      target: `${tgt.raDeg} ${tgt.decDeg}`,
      showReticle: true,
      showZoomControl: true,
      showFullscreenControl: false,
      showLayersControl: false,
      showGotoControl: false,
    });
  } catch {
    const tgt = state.aladinTarget;
    box.textContent = `Aladin Lite unavailable. ${Number(tgt.raDeg).toFixed(5)}°, ${Number(tgt.decDeg).toFixed(5)}°`;
  } finally {
    state.aladinInitializing = false;
  }
}

/* ---------------------------------------------------------------------- Rubin queue pagination */
async function fetchLsstAlertsPaginated(qpBase, maxWanted = 5000, signal) {
  const pageSize = 500;
  const qp0 = new URLSearchParams(qpBase);
  qp0.set('limit', String(Math.min(pageSize, maxWanted)));
  qp0.set('offset', '0');
  const first = await apiJson(`/api/v1/lsst/alerts?${qp0.toString()}`, { signal });
  const total = Number(first.total ?? (first.alerts || []).length);
  let all = [...(first.alerts || [])];
  const target = Math.min(total, maxWanted);
  if (all.length >= target || all.length === 0) return { alerts: all, total };

  const offsets = [];
  for (let off = all.length; off < target; off += pageSize) offsets.push(off);
  // Fetch pages in polite batches of 4 so Lightsail never gets burst-throttled
  const seen = new Set(all.map((a) => a.dia_object_id));
  for (let i = 0; i < offsets.length; i += 4) {
    if (signal?.aborted) break;
    const chunk = offsets.slice(i, i + 4);
    const pages = await Promise.all(chunk.map((off) => {
      const qp = new URLSearchParams(qpBase);
      qp.set('limit', String(Math.min(pageSize, target - off)));
      qp.set('offset', String(off));
      return apiJson(`/api/v1/lsst/alerts?${qp.toString()}`, { signal });
    }));
    for (const p of pages) {
      for (const a of (p.alerts || [])) {
        if (!seen.has(a.dia_object_id)) { seen.add(a.dia_object_id); all.push(a); }
      }
    }
  }
  return { alerts: all, total };
}

/* Rubin map. The viewport uses linear RA and declination axes, east left.
   Keep original coordinates and string IDs for inspection and navigation. */
const skyMap = {
  points: [], visible: [], hits: [], prior: null, expires: 0, request: null,
  filter: '*', mode: 'class', frame: null, focus: null, view: null,
};

function skyValid(p) {
  return typeof p?.id === 'string' && /^\d+$/.test(p.id) && typeof p.label === 'string'
    && Number.isFinite(p.ra) && p.ra >= 0 && p.ra < 360
    && Number.isFinite(p.dec) && Math.abs(p.dec) <= 90;
}

function skyScored(p) {
  return p.label !== 'Flat' && p.label !== 'Earlier score'
    && Number.isFinite(p.score) && p.score >= 0 && p.score <= 1;
}

function skyColor(p) {
  if (!skyScored(p)) return '#8c9fb9';
  if (skyMap.mode === 'class') return LSST_CLASS_COLORS[p.label] || '#38bdf8';
  return `hsl(${260 - 95 * p.score} 85% 66%)`;
}

function skyFit(points) {
  if (!points.length) return { ra: 180, dec: 0, width: 360, height: 180 };
  // Put the RA seam in the largest empty interval, including across zero.
  const ra = points.map(p => p.ra).sort((a, b) => a - b);
  let gap = 0, start = 0;
  for (let i = 0; i < ra.length; i++) {
    const next = ra[i + 1] ?? (ra[0] + 360);
    if (next - ra[i] > gap) { gap = next - ra[i]; start = next; }
  }
  const dec = points.map(p => p.dec);
  const low = Math.min(...dec), high = Math.max(...dec);
  return {
    ra: (start + (360 - gap) / 2) % 360, dec: (low + high) / 2,
    width: Math.min(360, Math.max(0.1, (360 - gap) * 1.12)),
    height: Math.min(190, Math.max(0.1, (high - low) * 1.14)),
  };
}

function skyTicks(center, span, count) {
  const step = span / count, unit = 10 ** Math.floor(Math.log10(step));
  const size = unit * [1, 2, 5, 10].find(x => x * unit >= step);
  const marks = [];
  for (let i = Math.ceil((center - span / 2) / size); i <= (center + span / 2) / size; i++) {
    marks.push(Number((i * size).toFixed(6)));
  }
  return marks;
}

function skyDraw() {
  const canvas = document.getElementById('skymapPlot');
  if (!canvas?.clientWidth || !skyMap.view || state.activeView !== 'skymap') return;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const ctx = canvas.getContext('2d');
  if (canvas.width !== Math.round(w * ratio)) canvas.width = Math.round(w * ratio);
  if (canvas.height !== Math.round(h * ratio)) canvas.height = Math.round(h * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const { ra, dec, width, height } = skyMap.view;
  const left = height < 1 ? 72 : 52, top = 18, pw = w - left - 22, ph = h - top - 36;
  if (pw < 1 || ph < 1) return;
  skyMap.box = { left, top, pw, ph };
  canvas.style.touchAction = rubinPhone() && !skyMap.moved ? 'pan-y' : 'none';
  const x = a => left + pw * (.5 - (a - ra) / width);
  const y = d => top + ph * (.5 - (d - dec) / height);
  ctx.lineWidth = 1;
  ctx.font = '12px "JetBrains Mono", monospace';
  ctx.fillStyle = '#9aa9bd';
  ctx.strokeStyle = 'rgba(157,187,226,.12)';
  ctx.beginPath();
  ctx.textAlign = 'center';
  for (const a of skyTicks(ra, width, Math.max(2, pw / 68))) {
    const px = Math.round(x(a)) + .5;
    ctx.moveTo(px, top); ctx.lineTo(px, top + ph);
    ctx.fillText(Number(((a + 360) % 360).toFixed(6)) + '°', px, top + ph + 21);
  }
  ctx.textAlign = 'right';
  for (const d of skyTicks(dec, height, Math.max(2, ph / 48))) {
    if (Math.abs(d) > 90) continue;
    const py = Math.round(y(d)) + .5;
    ctx.moveTo(left, py); ctx.lineTo(left + pw, py);
    ctx.fillText(d + '°', left - 9, py + 4);
  }
  ctx.stroke();
  ctx.strokeRect(left + .5, top + .5, pw, ph);
  const hits = [];
  // Paint dense unscored fields underneath the larger class markers.
  ctx.save();
  ctx.beginPath();
  ctx.rect(left - 4, top - 4, pw + 8, ph + 8);
  ctx.clip();
  for (const p of skyMap.visible) {
    const px = x(ra + ((p.ra - ra + 540) % 360) - 180), py = y(p.dec);
    if (px < left || px > left + pw || py < top || py > top + ph) continue;
    hits.push({ p, x: px, y: py });
    const scored = skyScored(p);
    ctx.fillStyle = skyColor(p);
    if (scored) {
      ctx.beginPath(); ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.globalAlpha = .14; ctx.fill();
    }
    ctx.beginPath(); ctx.arc(px, py, scored ? 3.5 : 1.65, 0, Math.PI * 2);
    ctx.globalAlpha = scored ? 1 : .56;
    ctx.fill();
    if (scored) { ctx.strokeStyle = '#0a101a'; ctx.stroke(); }
  }
  ctx.restore();
  skyMap.hits = hits;
  setText('skyInView', `${hits.length.toLocaleString()} in view`);
  skyFocus(null);
}

function skySchedule() {
  if (skyMap.frame !== null) return;
  skyMap.frame = requestAnimationFrame(() => { skyMap.frame = null; skyDraw(); });
}

function skyFocus(hit) {
  if (skyMap.focus === hit) return;
  skyMap.focus = hit;
  const card = document.getElementById('skyHover');
  const ring = document.getElementById('skyRing');
  const canvas = document.getElementById('skymapPlot');
  card.hidden = ring.hidden = !hit;
  canvas.style.cursor = hit ? 'pointer' : 'grab';
  if (!hit) return;
  const { p, x, y } = hit;
  ring.style.left = x + 'px'; ring.style.top = y + 'px';
  const pct = skyScored(p) ? ' · ' + rubinScoreLabel(p.score) : '';
  setText('skyHoverName', (p.tns || p.id) + (p.tns ? ' · ' + p.id : ''));
  setText('skyHoverClass', p.label + pct);
  setText('skyHoverCoord', `RA ${p.ra.toFixed(5)}°  Dec ${p.dec.toFixed(5)}°`);
  card.style.left = Math.max(4, Math.min(x + 14, canvas.clientWidth - card.offsetWidth - 4)) + 'px';
  card.style.top = (y < card.offsetHeight + 18 ? y + 14 : y - card.offsetHeight - 14) + 'px';
}

function skyNearest(x, y, radius = 9) {
  let best = null, dist = radius ** 2;
  for (const hit of skyMap.hits) {
    const d = (hit.x - x) ** 2 + (hit.y - y) ** 2;
    if (d <= dist) { best = hit; dist = d; }
  }
  return best;
}

function skySelect(filter, fit = true) {
  skyMap.filter = filter;
  const select = document.getElementById('skyClassSelect');
  if (select) select.value = filter;
  skyMap.visible = skyMap.points.filter(p => filter === '*' || (filter === '+' ? skyScored(p) : p.label === filter));
  if (fit || !skyMap.view) { skyMap.view = skyFit(skyMap.visible); skyMap.moved = false; }
  document.querySelectorAll('[data-sky-filter]').forEach(btn =>
    btn.setAttribute('aria-pressed', String(btn.dataset.skyFilter === filter)));
  skyDraw();
}

function skyLegend() {
  const counts = new Map();
  let scored = 0;
  for (const p of skyMap.points) {
    counts.set(p.label, (counts.get(p.label) || 0) + 1);
    if (skyScored(p)) scored++;
  }
  const names = new Map(LSST_CLASS_LEGEND_GROUPS.flatMap(g => g.items).map(it => [it.code, it.name]));
  const ordered = [...counts].sort((a, b) => b[1] - a[1]);
  const button = (filter, text, n, color) => `<button type="button" data-sky-filter="${esc(filter)}"
    title="${esc(names.get(filter) || text)}" ${n ? '' : 'disabled'}>
    ${color ? `<i style="background:${color}"></i>` : ''}${esc(text)}<span>${n.toLocaleString()}</span></button>`;
  document.getElementById('skymapClassLegend').innerHTML =
    button('*', 'All objects', skyMap.points.length) + button('+', 'Scored only', scored)
    + ordered.map(([label, n]) => button(label, label, n, label === 'Flat' ? '#8c9fb9' : LSST_CLASS_COLORS[label] || '#8c9fb9')).join('');
  const select = document.getElementById('skyClassSelect');
  if (select) {
    const options = [['*', 'All objects', skyMap.points.length], ['+', 'Scored only', scored],
      ...ordered.map(([label, n]) => [label, label, n])];
    select.innerHTML = options.map(([key, text, n]) =>
      `<option value="${esc(key)}" ${n ? '' : 'disabled'}>${esc(text)} (${n.toLocaleString()})</option>`).join('');
  }
  if (skyMap.filter === '+' ? !scored : !counts.has(skyMap.filter)) skyMap.filter = '*';
}

async function renderSkymap({ forceReload = false } = {}) {
  const prior = state.lsst.priorMode || 'sky';
  if (skyMap.request?.prior === prior) return skyMap.request.promise;
  if (!forceReload && prior === skyMap.prior && Date.now() < skyMap.expires) {
    skyDraw();
    return;
  }
  const different = skyMap.prior !== prior;
  if (different && skyMap.prior) {
    skyMap.prior = null; skyMap.points = []; skyMap.filter = '*'; skyMap.view = null;
    skyLegend(); skySelect('*');
  }
  setText('skymapSummary', different ? 'Loading Rubin positions…' : 'Updating positions…');
  const request = { prior };
  skyMap.request = request;
  request.promise = apiJson('/api/v1/lsst/skymap?prior_mode=' + encodeURIComponent(prior),
    { cache: forceReload ? 'reload' : 'default' }).then(data => {
    if (skyMap.request !== request) return;
    const points = data.points.filter(skyValid);
    const previousFilter = skyMap.filter;
    skyMap.points = [...points.filter(p => !skyScored(p)), ...points.filter(skyScored)];
    skyMap.prior = prior;
    skyMap.expires = Date.now() + 20000;
    skyLegend();
    skySelect(skyMap.filter, different || previousFilter !== skyMap.filter || !skyMap.moved);
    setText('skymapSummary', points.length
      ? `Latest ${points.length.toLocaleString()} objects with coordinates` : 'No Rubin positions available');
  }).catch(() => {
    if (skyMap.request === request) setText('skymapSummary', skyMap.points.length
      ? 'Update failed · Showing previous positions' : 'Map unavailable · Try refresh');
  }).finally(() => { if (skyMap.request === request) skyMap.request = null; });
  return request.promise;
}

function skyZoom(factor, x, y) {
  const v = skyMap.view, b = skyMap.box;
  if (!v || !b) return;
  const width = Math.min(360, Math.max(.002, v.width * factor));
  const height = Math.min(190, Math.max(.002, v.height * factor));
  const dx = x == null ? 0 : .5 - (x - b.left) / b.pw;
  const dy = y == null ? 0 : .5 - (y - b.top) / b.ph;
  skyMap.moved = true;
  skyMap.view = { width, height, ra: (v.ra + dx * (v.width - width) + 360) % 360,
    dec: Math.max(-90, Math.min(90, v.dec + dy * (v.height - height))) };
  skySchedule();
}

function skyOpen(hit) {
  if (!hit) return;
  skyFocus(null);
  switchView('lsst', { skipLsstAutoSelect: true });
  selectLsstObject(hit.p.id, { openDetail: true });
}

// A tap covers more than one marker on a phone. Separate a dense patch first,
// then let the observer choose among IDs that still occupy the same pixels.
function skyPick(x, y, touch) {
  const hit = skyNearest(x, y, touch ? 16 : 9);
  if (!hit) return;
  const radius = touch ? 8 : 1.5;
  const near = skyMap.hits.filter(h => (hit.x - h.x) ** 2 + (hit.y - h.y) ** 2 <= radius ** 2);
  if (near.length === 1) return skyOpen(hit);
  const { width, height } = skyMap.view;
  if (near.length > 3 && Math.max(width, height) > .002 &&
      near.some(h => h.p.ra !== hit.p.ra || h.p.dec !== hit.p.dec)) {
    skyMap.view = { ra: hit.p.ra, dec: hit.p.dec, width: Math.max(.002, width / 6), height: Math.max(.002, height / 6) };
    skyMap.moved = true;
    skyDraw();
    return;
  }
  const dialog = document.getElementById('skyOverlap');
  const choices = document.getElementById('skyChoices');
  if (!dialog?.showModal || !choices) return skyOpen(hit);
  setText('skyChoiceTitle', `${near.length.toLocaleString()} nearby objects`);
  choices.innerHTML = near.map(({ p }) =>
    `<button type="button" data-oid="${esc(p.id)}"><span class="mono">${esc(p.id)}</span><span>${esc(p.label)}</span></button>`
  ).join('');
  choices.onclick = e => {
    const id = e.target.closest('button')?.dataset.oid;
    const selected = near.find(h => h.p.id === id);
    if (selected) { dialog.close(); skyOpen(selected); }
  };
  dialog.onclose = () => { choices.onclick = null; choices.innerHTML = ''; };
  dialog.showModal();
}

function wireSkyMap() {
  const canvas = document.getElementById('skymapPlot');
  if (!canvas?.getContext) return;
  document.getElementById('skyClassSelect')?.addEventListener('change', e => skySelect(e.target.value));
  document.getElementById('skymapClassLegend').addEventListener('click', e => {
    const btn = e.target.closest('[data-sky-filter]');
    if (btn) skySelect(btn.dataset.skyFilter);
  });
  document.querySelectorAll('[data-sky-mode]').forEach(btn => btn.addEventListener('click', () => {
    skyMap.mode = btn.dataset.skyMode;
    document.querySelectorAll('[data-sky-mode]').forEach(b => {
      b.classList.toggle('active', b === btn);
      b.setAttribute('aria-pressed', String(b === btn));
    });
    document.getElementById('skyScale').hidden = skyMap.mode !== 'score';
    document.getElementById('skymapClassLegend').classList.toggle('sky-score', skyMap.mode === 'score');
    skyDraw();
  }));
  document.getElementById('skyReload').onclick = () => renderSkymap({ forceReload: true });
  document.getElementById('skyFit').onclick = () => skySelect(skyMap.filter);
  document.getElementById('skyPlus').onclick = () => skyZoom(.6);
  document.getElementById('skyMinus').onclick = () => skyZoom(1/.6);
  if (window.ResizeObserver) new ResizeObserver(skySchedule).observe(canvas);
  else window.addEventListener('resize', skySchedule);
  canvas.addEventListener('wheel', e => {
    if (!skyMap.box || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    skyZoom(Math.exp(Math.max(-.5, Math.min(.5, e.deltaY * .003))), e.offsetX, e.offsetY);
  }, { passive: false });
  let drag;
  canvas.addEventListener('pointerdown', e => {
    if (!e.isPrimary || e.button || !skyMap.box) return;
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.offsetX, y: e.offsetY, view: skyMap.view };
  });
  canvas.addEventListener('pointermove', e => {
    if (!e.isPrimary) return;
    if (!drag) { skyFocus(skyNearest(e.offsetX, e.offsetY)); return; }
    const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    drag.moved = skyMap.moved = true;
    const v = drag.view;
    skyMap.view = { ...v, ra: ((v.ra + dx * v.width / skyMap.box.pw) % 360 + 360) % 360,
      dec: Math.max(-90, Math.min(90, v.dec + dy * v.height / skyMap.box.ph)) };
    skySchedule();
  });
  canvas.addEventListener('pointerup', e => {
    if (!e.isPrimary || !drag) return;
    if (!drag.moved) skyPick(e.offsetX, e.offsetY, e.pointerType === 'touch');
    drag = null;
  });
  canvas.addEventListener('lostpointercapture', () => { drag = null; });
  canvas.addEventListener('pointerleave', () => skyFocus(null));
  canvas.addEventListener('blur', () => skyFocus(null));
  canvas.addEventListener('keydown', e => {
    const hits = skyMap.hits;
    if (e.key === 'Enter') skyOpen(skyMap.focus);
    else if (e.key === 'Escape') skyFocus(null);
    else if (e.key === 'Home') skySelect(skyMap.filter);
    else if (e.key === '+' || e.key === '=') skyZoom(.6);
    else if (e.key === '-') skyZoom(1/.6);
    else if (hits.length && ['ArrowLeft', 'ArrowRight'].includes(e.key)) {
      const i = hits.indexOf(skyMap.focus);
      const next = i === -1 ? hits.length - 1 : i + (e.key === 'ArrowLeft' ? -1 : 1);
      skyFocus(hits[(next + hits.length) % hits.length]);
    } else return;
    e.preventDefault();
  });
}


/* ---------------------------------------------------------------------- Simulator Lab & CSV Upload (Dual Survey: Rubin/LSST + Roman) */
async function initSimulatorLab() {
  if (!state.simPresets || !state.simLsstPresets) {
    const [romanRes, lsstRes] = await Promise.allSettled([
      state.simPresets ? Promise.resolve({ presets: state.simPresets }) : apiJson('/api/v1/simulate/presets'),
      state.simLsstPresets ? Promise.resolve({ presets: state.simLsstPresets }) : apiJson('/api/v1/lsst/simulate/presets'),
    ]);
    if (romanRes.status === 'fulfilled') state.simPresets = romanRes.value.presets || {};
    if (lsstRes.status === 'fulfilled') state.simLsstPresets = lsstRes.value.presets || {};
    if (!state.simLsstPresets || !Object.keys(state.simLsstPresets).length) {
      state.simSurvey = 'roman';
    }
    syncSimSurveyTabs();
    renderSimPresetCards();
    selectSimPreset(state.simSurvey === 'lsst' ? state.simLsstType : state.simType);
    if (state.simMode === 'presets' && !state.lastSimResult) {
      await runSimPreview();
    }
  } else if (state.lastSimResult) {
    if (state.lastSimSurvey === 'lsst') renderSimLsstResults(state.lastSimResult);
    else renderSimLightcurveView();
  }
}

function syncSimSurveyTabs() {
  document.querySelectorAll('#simSurveyTabs .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.simSurvey === state.simSurvey);
  });
  document.getElementById('simSeasonFilterRow')?.classList.toggle('hidden', state.simSurvey !== 'lsst');
  document.querySelectorAll('#simSeasonFilterTabs .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.seasonFilter === (state.simSeasonFilter || 'all'));
  });
  const injBtn = document.getElementById('btnSimInject');
  if (injBtn) {
    const showInj = state.simSurvey === 'roman' && Boolean(state.status?.replay_enabled);
    injBtn.classList.toggle('hidden', !showInj);
  }
}

function activeSimPresetsMap() {
  return state.simSurvey === 'lsst' ? (state.simLsstPresets || {}) : (state.simPresets || {});
}

function activeSimPresetKey() {
  return state.simSurvey === 'lsst' ? state.simLsstType : state.simType;
}

function renderSimPresetCards() {
  const el = document.getElementById('simPresetCards');
  if (!el) return;
  const presets = activeSimPresetsMap();
  const curKey = activeSimPresetKey();
  const sFilt = state.simSurvey === 'lsst' ? (state.simSeasonFilter || 'all') : 'all';
  const entries = Object.entries(presets).filter(([, info]) => {
    if (state.simSurvey !== 'lsst' || sFilt === 'all') return true;
    const isMulti = Boolean(info.multi_season || Number(info.defaults?.n_seasons || 1) >= 2);
    return sFilt === 'multi' ? isMulti : !isMulti;
  });
  el.innerHTML = entries.map(([key, info]) => {
    const nSeas = Number(info.defaults?.n_seasons || 1);
    const seasTag = state.simSurvey === 'lsst'
      ? `<span class="preset-season-tag mono ${nSeas >= 2 ? 'multi' : ''}">${nSeas >= 2 ? `${nSeas} yr` : '1 yr'}</span>`
      : '';
    return `
      <button class="preset-card ${key === curKey ? 'active' : ''}" data-sim-type="${esc(key)}" style="--preset-accent:${presetAccentFor(key, info.category)}">
        <div class="preset-head-row">
          <div class="preset-cat">${esc(info.category)}</div>
          ${seasTag}
        </div>
        <div class="preset-title">${esc(info.title)}</div>
      </button>`;
  }).join('');
  el.querySelectorAll('.preset-card').forEach((btn) => {
    btn.addEventListener('click', () => {
      selectSimPreset(btn.dataset.simType);
      runSimPreview();
    });
  });
}

function selectSimPreset(key) {
  const presets = activeSimPresetsMap();
  const fallbackKey = Object.keys(presets)[0];
  const chosen = (key && presets[key]) ? key : fallbackKey;
  if (!chosen) return;
  if (state.simSurvey === 'lsst') state.simLsstType = chosen;
  else state.simType = chosen;
  document.querySelectorAll('#simPresetCards .preset-card').forEach((c) => c.classList.toggle('active', c.dataset.simType === chosen));
  const info = presets[chosen];
  if (!info) return;
  document.getElementById('simSelectedTitle').textContent = info.title;
  document.getElementById('simSelectedDesc').textContent = info.description;

  const grid = document.getElementById('simParamInputs');
  if (Array.isArray(info.fields) && info.fields.length) {
    grid.innerHTML = info.fields.map((f) => {
      const defVal = info.defaults?.[f.key] ?? '';
      return `
        <div class="sim-field">
          <label>${esc(f.label)}</label>
          <input type="number" step="${f.step ?? 'any'}" min="${f.min ?? ''}" max="${f.max ?? ''}" value="${esc(defVal)}" data-sim-param="${esc(f.key)}" />
        </div>`;
    }).join('');
  } else {
    grid.innerHTML = Object.entries(info.defaults || {}).map(([k, v]) => {
      if (typeof v === 'boolean') {
        return `
          <div class="sim-field">
            <label>${esc(k)}</label>
            <label class="toggle-chip" style="justify-content:space-between">
              <span>Enabled</span>
              <input type="checkbox" data-sim-param="${esc(k)}" ${v ? 'checked' : ''} />
            </label>
          </div>`;
      }
      const step = Number.isInteger(v) ? '1' : '0.01';
      return `
        <div class="sim-field">
          <label>${esc(k)}</label>
          <input type="number" step="${step}" value="${esc(v)}" data-sim-param="${esc(k)}" />
        </div>`;
    }).join('');
  }
}

function setSimPlotChromeForSurvey(survey) {
  const isLsst = survey === 'lsst';
  document.getElementById('simLcModeTabs')?.classList.toggle('hidden', isLsst);
  document.getElementById('simMagScale')?.classList.toggle('hidden', isLsst);
  document.getElementById('simBandToggles')?.classList.toggle('hidden', isLsst);
  if (isLsst) document.getElementById('simPhaseBar')?.classList.add('hidden');
}

function rubinHostNote(score) {
  const other = score.without_host;
  if (!other || rubinDisplay(score).label) return '';
  if (other.deferred) return 'Without host data the model withholds a class.';
  const note = 'Without host data the base model favors ' + other.top_class + ' (' + rubinScoreLabel(other.top_prob) + ').';
  return other.domain_changed ? note + ' Check the host association.' : note;
}

function renderSimLsstResults(res) {
  const phone = rubinPhone();
  state.lastSimResult = res;
  state.lastSimSurvey = 'lsst';
  setSimPlotChromeForSurvey('lsst');
  document.getElementById('simResultsEmpty')?.classList.add('hidden');
  document.getElementById('simResultsContent')?.classList.remove('hidden');

  const sc = res.score || res;
  const { flat: isFlat, sparse } = rubinDisplay(sc);
  const topCls = isFlat ? 'Flat' : (sc.top_class || '—');
  const col = LSST_CLASS_COLORS[topCls] || '#38BDF8';
  const lblEl = document.getElementById('simVerdictLabel');
  if (lblEl) {
    lblEl.textContent = isFlat ? 'Flat' : `Base model · ${topCls} ${rubinScoreLabel(sc.top_prob)}`;
    lblEl.style.color = col;
    lblEl.classList.remove('hidden');
  }
  document.getElementById('simOodBadge')?.classList.toggle('hidden', isFlat || !sc.is_class99_anomaly_candidate);

  const hint = res.label_hint || res.title || 'Rubin / LSST 6-band ugrizy';
  const seasInfo = res.seasons || null;
  const nSeas = Number(seasInfo?.n_seasons || 1);
  const spanD = Number(seasInfo?.span_days || 0);
  setText(
    'simVerdictMeta',
    isFlat
      ? 'Needs more data points'
      : `${hint} · ${rubinQueueCount(sc, 'n_obs')}${nSeas >= 2 ? ` · ${nSeas} seasons (${Math.round(spanD)} d)` : ''} · ${Number(sc.latency_ms ?? 0).toFixed(1)} ms`,
  );

  renderRubinDomain('simDomainBadge', isFlat ? null : sc.domain_evidence?.sky);
  const simSeasEl = document.getElementById('simSeasonBadge');
  if (simSeasEl) {
    if (seasInfo) {
      simSeasEl.textContent = nSeas >= 2 ? `${nSeas} seasons · ${Math.round(spanD)} d` : `1 season · ${Math.round(spanD)} d`;
      simSeasEl.classList.remove('hidden');
    } else {
      simSeasEl.classList.add('hidden');
    }
  }
  setText(
    'simEvoSubtitle',
    nSeas >= 2
      ? `How predictions evolve across ${nSeas} Rubin observing seasons (${Math.round(spanD)} d)`
      : (spanD > 0 ? `How predictions evolve across the ${Math.round(spanD)}-day Rubin baseline` : 'How predictions evolve across the observing baseline'),
  );

  // Build subtle Season / Solar-Gap overlays for multi-season simulated events (MJD coordinates)
  const seasonShapes = [];
  const seasonAnnotations = [];
  if (nSeas >= 2 && Array.isArray(seasInfo?.solar_gaps_mjd)) {
    seasInfo.solar_gaps_mjd.forEach(([g0, g1]) => {
      seasonShapes.push({
        type: 'rect', xref: 'x', yref: 'paper',
        x0: Number(g0), x1: Number(g1), y0: 0, y1: 1,
        fillcolor: 'rgba(148, 163, 184, 0.075)',
        line: { width: 1, color: 'rgba(148, 163, 184, 0.16)', dash: 'dot' },
        layer: 'below',
      });
      seasonAnnotations.push({
        x: 0.5 * (Number(g0) + Number(g1)), y: 0.05, xref: 'x', yref: 'paper',
        text: 'Solar gap', showarrow: false,
        font: { size: 9.5, color: 'rgba(156, 163, 178, 0.65)', family: 'JetBrains Mono, monospace' },
      });
    });
    if (Array.isArray(seasInfo.season_windows_mjd)) {
      seasInfo.season_windows_mjd.forEach(([s0, s1], idx) => {
        seasonAnnotations.push({
          x: 0.5 * (Number(s0) + Number(s1)), y: 0.98, xref: 'x', yref: 'paper', yanchor: 'top',
          text: `Season ${idx + 1}`, showarrow: false,
          font: { size: 10, color: 'rgba(226, 232, 240, 0.72)', family: 'JetBrains Mono, monospace' },
          bgcolor: 'rgba(13, 15, 19, 0.72)', borderpad: 3,
        });
      });
    }
  }

  setText(
    'simDiagMeta',
    isFlat
      ? (sparse ? 'At least four model inputs are needed to display a class.' : 'The base model withheld a class.')
      : [rubinHostNote(sc), rubinSetNote(sc.conformal_set_95, topCls), rubinUnusualNote(sc),
         Number.isFinite(sc.mahalanobis_norm_score) && `Mahalanobis ${sc.mahalanobis_norm_score.toFixed(3)}`,
         Number.isFinite(sc.epistemic_jsd) && `JSD ${sc.epistemic_jsd.toFixed(4)}`].filter(Boolean).join(' · '),
  );

  const simEvoSec = document.getElementById('simEvoPlot')?.closest('.dossier-section');
  if (simEvoSec) simEvoSec.classList.toggle('hidden', isFlat);

  const pairs = isFlat ? [] : Object.entries(sc.probabilities || {}).sort((a, b) => Number(b[1]) - Number(a[1])).slice(0, 10);
  const barsEl = document.getElementById('simProbBars');
  if (barsEl) {
    barsEl.innerHTML = pairs.map(([cls, p]) => {
      const pct = Math.max(0, Math.min(100, Number(p) * 100)).toFixed(1);
      const c = LSST_CLASS_COLORS[cls] || '#38BDF8';
      return `
        <div class="pbar-row">
          <div class="pbar-top"><span style="color:${Number(p) > 0.15 ? '#F3F4F6' : '#7C8494'}">${esc(cls)}</span><strong class="mono" style="color:${c}">${esc(rubinScoreLabel(p))}</strong></div>
          <div class="pbar-track"><div class="pbar-fill" style="width:${pct}%;background:${c}"></div></div>
        </div>`;
    }).join('');
  }

  // Plot 6-band ugrizy signed DIA flux light curve (bands sorted by observation count)
  const lcEl = document.getElementById('simLcPlot');
  const phot = res.photometry || {};
  const mjds = phot.mjd || [];
  const bands = phot.band || [];
  const fluxes = phot.flux_fluxcal || phot.flux || [];
  const errs = phot.flux_err_fluxcal || phot.flux_err || [];
  const dets = phot.detected || [];
  if (lcEl && window.Plotly) {
    const byBand = {};
    for (let i = 0; i < mjds.length; i++) {
      const b = String(bands[i] || '').toLowerCase();
      if (!byBand[b]) byBand[b] = { dx: [], dy: [], de: [], fx: [], fy: [], fe: [] };
      const mVal = Number(mjds[i]);
      const fl = Number(fluxes[i]);
      const er = Number(errs[i] ?? 0);
      if (dets[i]) { byBand[b].dx.push(mVal); byBand[b].dy.push(fl); byBand[b].de.push(er); }
      else { byBand[b].fx.push(mVal); byBand[b].fy.push(fl); byBand[b].fe.push(er); }
    }
    const bandOrder = Object.entries(byBand)
      .sort((a, b) => (b[1].dx.length + b[1].fx.length) - (a[1].dx.length + a[1].fx.length))
      .map(([b]) => b);
    const traces = [];
    for (const b of bandOrder) {
      const g = byBand[b];
      const nB = g.dx.length + g.fx.length;
      const c = LSST_BAND_COLORS[b] || '#38BDF8';
      if (g.dx.length) {
        traces.push({
          type: 'scatter', mode: 'markers', name: `${b} (${nB})`,
          x: g.dx, y: g.dy,
          error_y: state.simShowErr ? { type: 'data', array: g.de, visible: true, thickness: 0.9, width: 0, color: `${c}55` } : undefined,
          marker: { color: c, size: 5.5, opacity: 0.92, line: { color: '#07080A', width: 0.5 } },
          hovertemplate: `<b>${b}</b> det · MJD <b>%{x:.2f}</b><br>Flux <b>%{y:.1f}</b> FLUXCAL<extra></extra>`,
        });
      }
      if (g.fx.length) {
        traces.push({
          type: 'scatter', mode: 'markers', name: `${b} (${nB})`, showlegend: !g.dx.length,
          x: g.fx, y: g.fy,
          error_y: state.simShowErr ? { type: 'data', array: g.fe, visible: true, thickness: 0.75, width: 0, color: `${c}38` } : undefined,
          marker: { color: 'rgba(0,0,0,0)', size: 4.5, opacity: 0.5, symbol: 'circle-open', line: { color: c, width: 1.1 } },
          hovertemplate: `<b>${b}</b> baseline · MJD <b>%{x:.2f}</b><br>Flux <b>%{y:.1f}</b> FLUXCAL<extra></extra>`,
        });
      }
    }
    Plotly.react(lcEl, traces, {
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: PLOTLY_FONT, hoverlabel: PLOTLY_HOVERLABEL,
      margin: phone ? { l: 51, r: 12, t: 64, b: 40 } : { l: 58, r: 16, t: 24, b: 40 },
      xaxis: makeObsidianAxis(phone ? `MJD · ${mjds.length} obs` :
        `MJD · Rubin / LSST 6-Band Photometry · ${mjds.length} obs${nSeas >= 2 ? ` · ${nSeas} seasons` : ''}`,
        { tickformat: '.0f', separatethousands: false, ...(phone ? { nticks: 4 } : {}) }),
      yaxis: makeObsidianAxis('Signed DIA Flux (FLUXCAL)', { zeroline: true, zerolinecolor: 'rgba(255,255,255,0.16)' }),
      shapes: seasonShapes,
      annotations: seasonAnnotations,
      legend: { orientation: 'h', ...(phone ? { y: 1.02, yanchor: 'bottom' } : { y: 1.16 }), x: 0, bgcolor: 'rgba(0,0,0,0)', font: { size: 10.5, color: '#9CA3B2', family: 'JetBrains Mono, monospace' } },
      hovermode: 'closest',
    }, { responsive: true, displayModeBar: false });
  }

  const evoEl = document.getElementById('simEvoPlot');
  evoEl?._detachProbability?.();
  const evo = res.evolution || [];
  if (evoEl && window.Plotly && !isFlat) {
    if (evo.length) {
      const tracked = res.top_classes_tracked || Object.keys(evo[0].probs || {});
      const times = evo.map(r => Number(r.mjd));
      const dates = times.map(m => Number.isFinite(m) ? mjdToIso(m).slice(0, 19).replace('T', ' ') : '—');
      const evoTraces = tracked.map((cls) => ({
        type: 'scatter', mode: 'lines+markers', name: cls,
        x: times, customdata: dates,
        y: evo.map((r) => rubinDisplay(r).flat || !Number.isFinite(r.probs?.[cls]) ? null : r.probs[cls]),
        connectgaps: false,
        line: { color: LSST_CLASS_COLORS[cls] || '#38BDF8', width: 2 },
        marker: { size: 4.5 },
        hovertemplate: `<b>${esc(cls)}</b> · P = <b>%{y:.3f}</b><extra></extra>`,
      }));
      renderProbabilityChart(evoEl, evoTraces, {
        paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
        font: PLOTLY_FONT, hoverlabel: PLOTLY_HOVERLABEL,
        margin: { l: 54, r: 14, t: 18, b: 36 },
        xaxis: makeObsidianAxis('Simulated date · MJD', { type: 'linear', separatethousands: false }),
        yaxis: makeObsidianAxis('Class Probability', { range: [0, 1.04] }),
        shapes: seasonShapes,
        legend: { orientation: 'h', y: 1.18, x: 0, bgcolor: 'rgba(0,0,0,0)', font: { size: 10.5, color: '#9CA3B2', family: 'JetBrains Mono, monospace' } },
        hovermode: 'x unified',
      }, times, '%{customdata}<br>MJD %{x:.5f}');
    } else {
      Plotly.react(evoEl, [], {
        paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
        font: PLOTLY_FONT,
        annotations: [{ text: 'Only the final score is available', showarrow: false, font: { color: '#9CA3B2', size: 12 } }],
      }, { responsive: true, displayModeBar: false });
    }
  }
}

function collectSimParams() {
  const params = {};
  document.querySelectorAll('[data-sim-param]').forEach((inp) => {
    const k = inp.dataset.simParam;
    if (inp.type === 'checkbox') params[k] = inp.checked;
    else {
      const val = parseFloat(inp.value);
      if (Number.isFinite(val)) params[k] = val;
    }
  });
  return params;
}

function renderSimResults(res) {
  state.lastSimResult = res;
  state.lastSimSurvey = 'roman';
  setSimPlotChromeForSurvey('roman');
  document.getElementById('simEvoPlot')?.closest('.dossier-section')?.classList.remove('hidden');
  document.getElementById('simDomainBadge')?.classList.add('hidden');
  document.getElementById('simSeasonBadge')?.classList.add('hidden');
  setText('simEvoSubtitle', 'How predictions evolve across the 72-day window');
  state.simPeriodogram = null;
  document.getElementById('simResultsEmpty')?.classList.add('hidden');
  document.getElementById('simResultsContent')?.classList.remove('hidden');
  if (res.params?.period) {
    state.simPeriod = Number(res.params.period);
    document.getElementById('simPeriodInput').value = state.simPeriod.toFixed(4);
  }

  const lblEl = document.getElementById('simVerdictLabel');
  lblEl.textContent = `BinML: ${res.final_label}`;
  lblEl.style.color = CLASS_COLORS[res.final_label] || '#f8fafc';
  lblEl.classList.remove('hidden');
  document.getElementById('simOodBadge').classList.toggle('hidden', !res.ood_flag);

  const topP = Number(res.final_probabilities?.[res.final_label] || 0);
  document.getElementById('simVerdictMeta').textContent =
    `${res.label_hint} · Conf ${(topP * 100).toFixed(1)}% · m_base ${Number(res.m_base_ref).toFixed(2)}`;

  const eStr = res.energy_score != null ? `Logit Energy E = ${Number(res.energy_score).toFixed(2)} (OOD > ${res.ood_energy_threshold})` : '';
  const hStr = res.entropy_score != null ? ` · H = ${Number(res.entropy_score).toFixed(2)}` : '';
  document.getElementById('simDiagMeta').textContent = eStr + hStr;

  const pairs = Object.entries(res.final_probabilities || {}).sort((a, b) => b[1] - a[1]);
  document.getElementById('simProbBars').innerHTML = pairs.map(([cls, p]) => {
    const pct = (Number(p) * 100).toFixed(1);
    return `
      <div class="pbar-row">
        <div class="pbar-top"><span style="color:${Number(p) > 0.2 ? '#F3F4F6' : '#7C8494'}">${esc(cls)}</span><strong class="mono">${pct}%</strong></div>
        <div class="pbar-track"><div class="pbar-fill" style="width:${pct}%;background:${CLASS_COLORS[cls] || '#9AA1AE'}"></div></div>
      </div>`;
  }).join('');

  renderSimLightcurveView();
}

async function ensureSimPeriodogram() {
  if (!state.lastSimResult || state.simPeriodogram) return;
  const pts = (state.lastSimResult.bands && state.lastSimResult.bands.F146) || [];
  if (pts.length < 12) return;
  try {
    const pg = await apiJson('/api/v1/simulate/periodogram', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        time_days: pts.map((p) => p.day),
        mag: pts.map((p) => p.mag),
        mag_err: pts.map((p) => p.mag_err ?? 0.01),
      }),
    });
    state.simPeriodogram = pg;
    if (pg.best_period) {
      state.simPeriod = pg.best_period;
      document.getElementById('simPeriodInput').value = pg.best_period.toFixed(4);
    }
    renderPeakChips('simPeakChips', pg.peaks || [], (p) => {
      state.simPeriod = p;
      document.getElementById('simPeriodInput').value = p.toFixed(4);
      setSimLcMode('phase');
    });
  } catch (err) {
    showToast(`Periodogram error: ${err.message}`);
  }
}

function setSimLcMode(mode) {
  state.simLcMode = mode;
  document.querySelectorAll('#simLcModeTabs .seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.simLcMode === mode));
  document.getElementById('simPhaseBar').classList.toggle('hidden', mode === 'time');
  renderSimLightcurveView();
}

async function renderSimLightcurveView() {
  const res = state.lastSimResult;
  if (!res) return;
  const bandsObj = normalizeLcBands(res, 0);
  if ((state.simLcMode === 'periodogram' || state.simLcMode === 'phase') && !state.simPeriodogram) {
    await ensureSimPeriodogram();
  }
  renderLightcurveShared({
    lcPlotId: 'simLcPlot',
    evoPlotId: 'simEvoPlot',
    bandsObj,
    mBaseRef: Number(res.m_base_ref),
    xEnd: 72,
    originMjd: state.simOriginMjd || LSST_START_MJD,
    evolution: res.evolution || [],
    threshold: Number(res.threshold || 0.9563),
    mode: state.simLcMode,
    magScale: state.simMagScale,
    showErr: state.simShowErr,
    visibleBands: state.simBands,
    period: state.simPeriod,
    periodogram: state.simPeriodogram,
    onPickPeriod: (p) => {
      state.simPeriod = p;
      document.getElementById('simPeriodInput').value = p.toFixed(4);
      setSimLcMode('phase');
    },
  });
}

async function runSimPreview() {
  const btn = document.getElementById('btnSimPreview');
  btn.disabled = true;
  try {
    if (state.simSurvey === 'lsst') {
      const res = await apiJson('/api/v1/lsst/simulate/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          event_type: state.simLsstType,
          params: collectSimParams(),
          seed: state.simSeed,
          n_steps: 10,
        }),
      });
      renderSimLsstResults(res);
    } else {
      state.simOriginMjd = LSST_START_MJD;
      const res = await apiJson('/api/v1/simulate/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          event_type: state.simType,
          params: collectSimParams(),
          seed: state.simSeed,
          n_steps: 18,
        }),
      });
      renderSimResults(res);
    }
  } catch (err) {
    showToast(`Simulation error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

const UNSUPPORTED_SURVEY_RE = /(?:^|[^a-z0-9])(ogle|kmtnet|kmt|tess|ztf|kepler|gaia|asas|asassn|crts|moa|panstarrs|ps1|wise)(?:$|[^a-z0-9])/i;

function classifySupportedBand(rawBand) {
  const tok = String(rawBand ?? '').trim();
  if (!tok) return null;
  const upper = tok.toUpperCase();
  if (upper === 'F146' || upper === 'W146') return { survey: 'Roman', band: 'F146', roman: 'F146' };
  if (upper === 'F087' || upper === 'Z087') return { survey: 'Roman', band: 'F087', roman: 'F087' };
  if (upper === 'F213' || upper === 'K213') return { survey: 'Roman', band: 'F213', roman: 'F213' };
  // Support ALL Roman WFI filters (any Roman survey, not just GBTDS)
  if (upper === 'F062' || upper === 'R062') return { survey: 'Roman', band: 'F062', roman: 'F087' };
  if (upper === 'F106' || upper === 'Y106') return { survey: 'Roman', band: 'F106', roman: 'F087' };
  if (upper === 'F129' || upper === 'J129') return { survey: 'Roman', band: 'F129', roman: 'F146' };
  if (upper === 'F158' || upper === 'H158') return { survey: 'Roman', band: 'F158', roman: 'F146' };
  if (upper === 'F184') return { survey: 'Roman', band: 'F184', roman: 'F213' };
  const lsstPrefixed = tok.match(/^(?:lsst|rubin)[_\-\s]?([ugrizy])$/i);
  if (lsstPrefixed) return { survey: 'LSST', band: lsstPrefixed[1].toLowerCase(), roman: null };
  if (/^[ugrizy]$/.test(tok)) return { survey: 'LSST', band: tok, roman: null };
  return null;
}

function validateAndPrepareRomanLsstCsv(text, filename = '') {
  const fnMatch = String(filename || '').match(UNSUPPORTED_SURVEY_RE);
  if (fnMatch) {
    return {
      ok: false,
      error: `Unsupported survey "${fnMatch[1]}". Only Roman (F146, F087, F213) and LSST (u, g, r, i, z, y) light curves are supported.`,
    };
  }

  const rawLines = String(text || '').split(/\r?\n/);
  const commentLines = rawLines.filter((ln) => ln.trim().startsWith('#'));
  for (const cl of commentLines) {
    const cm = cl.match(UNSUPPORTED_SURVEY_RE);
    if (cm) {
      return {
        ok: false,
        error: `Unsupported survey "${cm[1]}" detected in header. Only Roman (F146, F087, F213) and LSST (u, g, r, i, z, y) are supported.`,
      };
    }
  }

  const lines = rawLines.map((ln) => ln.trim()).filter((ln) => ln && !ln.startsWith('#'));
  if (!lines.length) return { ok: false, error: 'Uploaded light curve contains no data rows.' };

  const sample = lines[0];
  const delim = sample.includes(',') ? ',' : (sample.includes('\t') ? '\t' : null);
  const splitLine = (ln) => (delim ? ln.split(delim) : ln.split(/\s+/)).map((c) => c.trim());

  const firstCols = splitLine(lines[0]);
  const firstIsNum = firstCols[0] !== '' && Number.isFinite(Number(firstCols[0]));
  const firstIsBand = !firstIsNum && Boolean(classifySupportedBand(firstCols[0]));
  const hasHeader = !firstIsNum && !firstIsBand;

  let idxT = 0;
  let idxM = 1;
  let idxE = null;
  let idxB = null;
  let idxSurvey = null;
  const dataLines = hasHeader ? lines.slice(1) : lines;

  if (hasHeader) {
    const lower = firstCols.map((c) => c.toLowerCase());
    for (const c of ['day_since_season_start', 'day', 'time', 'mjd', 'midpointmjdtai', 'ant_mjd', 'bjd', 'hjd', 'jd', 't']) {
      if (lower.includes(c)) { idxT = lower.indexOf(c); break; }
    }
    for (const c of ['flux_fluxcal', 'mag', 'magnitude', 'mag_ab', 'magpsf', 'ant_mag', 'flux', 'fluxcal', 'psfflux', 'ant_flux', 'm']) {
      if (lower.includes(c)) { idxM = lower.indexOf(c); break; }
    }
    for (const c of ['flux_err_fluxcal', 'mag_err', 'flux_err', 'fluxcalerr', 'psffluxerr', 'fluxerr', 'err', 'magerr', 'sigma', 'sigmapsf', 'e']) {
      if (lower.includes(c)) { idxE = lower.indexOf(c); break; }
    }
    for (const c of ['band', 'filter', 'filt', 'fid', 'passband']) {
      if (lower.includes(c)) { idxB = lower.indexOf(c); break; }
    }
    for (const c of ['survey', 'telescope', 'mission', 'instrument']) {
      if (lower.includes(c)) { idxSurvey = lower.indexOf(c); break; }
    }
  } else if (firstIsBand && firstCols.length >= 3) {
    idxB = 0; idxT = 1; idxM = 2; idxE = firstCols.length >= 4 ? 3 : null;
  } else if (firstCols.length >= 4 && !Number.isFinite(Number(firstCols[3]))) {
    idxT = 0; idxM = 1; idxE = 2; idxB = 3;
  } else if (firstCols.length >= 3 && !Number.isFinite(Number(firstCols[2]))) {
    idxT = 0; idxM = 1; idxB = 2;
  }

  if (idxB === null) {
    return {
      ok: false,
      error: 'Missing band column. Only Roman (F146, F087, F213) and LSST (u, g, r, i, z, y) light curves with a band/filter column are accepted.',
    };
  }

  const rows = [];
  const seenSurveys = new Set();
  const seenBands = new Set();
  const invalidBands = new Set();
  const invalidSurveys = new Set();

  for (const ln of dataLines) {
    const cols = splitLine(ln);
    if (cols.length <= Math.max(idxT, idxM, idxB)) continue;

    if (idxSurvey !== null && idxSurvey < cols.length && cols[idxSurvey]) {
      const sv = cols[idxSurvey].trim();
      if (!/^(roman|wfirst|gbtds|lsst|rubin)$/i.test(sv)) {
        invalidSurveys.add(sv);
      }
    }

    const rawBand = cols[idxB];
    const parsedBand = classifySupportedBand(rawBand);
    if (!parsedBand) {
      if (rawBand) invalidBands.add(rawBand);
      continue;
    }

    if (!cols[idxT] || !cols[idxM]) continue;
    const t = Number(cols[idxT]);
    const m = Number(cols[idxM]);
    if (!Number.isFinite(t) || !Number.isFinite(m)) continue;

    let e = NaN;
    if (idxE !== null && idxE < cols.length && cols[idxE] !== '') {
      const ev = Number(cols[idxE]);
      if (Number.isFinite(ev) && ev >= 0) e = ev;
    }

    seenSurveys.add(parsedBand.survey);
    seenBands.add(parsedBand.band);
    rows.push({ ...parsedBand, t, m, e, cols });
  }

  if (invalidSurveys.size) {
    return {
      ok: false,
      error: `Unsupported survey (${[...invalidSurveys].slice(0, 4).join(', ')}). Only Roman and LSST are supported.`,
    };
  }
  if (invalidBands.size) {
    return {
      ok: false,
      error: `Unsupported band(s): ${[...invalidBands].slice(0, 5).join(', ')}. Only Roman (F146, F087, F213) and LSST (u, g, r, i, z, y) are supported.`,
    };
  }
  const nativeRubin = seenSurveys.size === 1 && seenSurveys.has('LSST');
  if (!nativeRubin && rows.length < 5) {
    return { ok: false, error: rows.length ? 'Need at least 5 finite observations for Roman or mixed uploads.' : 'No finite observations found.' };
  }

  // Enforce LSST start date (2025-10-25 / MJD 60973.0) floor on graph data
  const timeColumn = hasHeader ? firstCols[idxT].toLowerCase() : '';
  const timeKeys = ['mjd', 'midpointmjdtai', 'ant_mjd', 'jd', 'day', 't', 'time'];
  if (nativeRubin && (!timeKeys.includes(timeColumn) || firstCols.filter(c => timeKeys.includes(c.toLowerCase())).length !== 1)) {
    return { ok: false, error: 'Use one explicit Rubin time column such as mjd, jd or day.' };
  }
  const isAbsJd = nativeRubin ? timeColumn === 'jd' : rows.some((r) => r.t >= 2400000.5);
  const isAbsMjd = !isAbsJd && ((nativeRubin && ['mjd', 'midpointmjdtai', 'ant_mjd'].includes(timeColumn))
    || rows.some((r) => r.t >= 50000));
  let filteredRows = rows;
  let droppedPreLsst = 0;
  let originMjd = LSST_START_MJD;

  if (isAbsJd || isAbsMjd) {
    const normalized = rows.map((r) => ({ ...r, t: isAbsJd ? (r.t - 2400000.5) : r.t }));
    filteredRows = normalized.filter((r) => r.t >= LSST_START_MJD);
    droppedPreLsst = normalized.length - filteredRows.length;
    if (!nativeRubin && filteredRows.length < 5) {
      return {
        ok: false,
        error: `Fewer than 5 observations on or after LSST start date (${LSST_START_DATE} / MJD ${LSST_START_MJD.toFixed(0)}).`,
      };
    }
    originMjd = Math.max(LSST_START_MJD, Math.min(...filteredRows.map((r) => r.t)));
  } else {
    filteredRows = rows.filter((r) => r.t >= 0);
    droppedPreLsst = rows.length - filteredRows.length;
    if (!nativeRubin && filteredRows.length < 5) {
      return { ok: false, error: 'Need at least 5 observations at day >= 0 (from LSST start date).' };
    }
    originMjd = LSST_START_MJD;
  }

  const surveyTag = seenSurveys.size > 1 ? 'Roman + LSST' : [...seenSurveys][0];
  const bandList = [...seenBands];

  if (nativeRubin) {
    if (!filteredRows.length) return { ok: false, error: 'No Rubin measurements remain in the selected time range.' };
    // Preserve signed flux, units, per-visit errors and detection flags. Only the
    // mixed-survey path below maps the optical bands onto Roman channels.
    const header = firstCols.slice();
    if (isAbsJd) header[idxT] = 'mjd';
    header[idxB] = 'band';
    const sep = delim || '\t';
    const body = filteredRows.map(r => {
      const fields = r.cols.slice();
      fields[idxB] = r.band;
      if (isAbsJd) fields[idxT] = String(r.t);
      return fields.join(sep);
    });
    return { ok: true, survey: surveyTag, bands: [...new Set(filteredRows.map(r => r.band))],
      count: body.length, originMjd, droppedPreLsst, text: [header.join(sep), ...body].join('\n') };
  }

  // Pure Roman input with no pre-LSST trimming or JD conversion passes verbatim to the server parser
  if (seenSurveys.size === 1 && seenSurveys.has('Roman') && droppedPreLsst === 0 && !isAbsJd) {
    return { ok: true, survey: surveyTag, bands: bandList, count: filteredRows.length, originMjd, droppedPreLsst, text };
  }

  // Normalize LSST (u/g/r/i/z/y) onto BinML's 3-channel Roman interface:
  // z (870 nm) -> F087, y (970 nm) -> F213, optical (i/r/g/u) -> F146 (median-aligned so color offsets do not add scatter).
  const byOptical = new Map();
  let hasRomanF146 = false;
  for (const r of filteredRows) {
    if (r.survey === 'Roman' && r.roman === 'F146') hasRomanF146 = true;
    if (r.survey === 'LSST' && ['i', 'r', 'g', 'u'].includes(r.band)) {
      if (!byOptical.has(r.band)) byOptical.set(r.band, []);
      byOptical.get(r.band).push(r.m);
    }
  }

  let primaryOptBand = null;
  let primaryRefMag = null;
  if (byOptical.size > 0) {
    const pref = ['i', 'r', 'g', 'u'];
    primaryOptBand = [...byOptical.keys()].sort((a, b) => {
      const diff = byOptical.get(b).length - byOptical.get(a).length;
      return diff !== 0 ? diff : pref.indexOf(a) - pref.indexOf(b);
    })[0];
    primaryRefMag = medianOf(byOptical.get(primaryOptBand));
  }
  const optMedians = new Map();
  for (const [b, mags] of byOptical.entries()) optMedians.set(b, medianOf(mags));

  // If only LSST z and/or y exist (no F146 / optical channel), route the largest band to F146 so BinML can score it
  let fallbackPrimaryLsst = null;
  if (!hasRomanF146 && byOptical.size === 0) {
    const zCnt = filteredRows.filter((r) => r.survey === 'LSST' && r.band === 'z').length;
    const yCnt = filteredRows.filter((r) => r.survey === 'LSST' && r.band === 'y').length;
    fallbackPrimaryLsst = zCnt >= yCnt ? 'z' : 'y';
  }

  const outLines = ['band,day,mag,mag_err'];
  for (const r of filteredRows) {
    let outBand = r.roman;
    let outMag = r.m;
    if (r.survey === 'LSST') {
      if (fallbackPrimaryLsst && r.band === fallbackPrimaryLsst) {
        outBand = 'F146';
      } else if (r.band === 'z') {
        outBand = 'F087';
      } else if (r.band === 'y') {
        outBand = 'F213';
      } else {
        outBand = 'F146';
        if (primaryRefMag != null && r.band !== primaryOptBand) {
          outMag = r.m - optMedians.get(r.band) + primaryRefMag;
        }
      }
    }
    const errStr = Number.isFinite(r.e) ? r.e.toFixed(5) : '';
    outLines.push(`${outBand},${r.t},${outMag.toFixed(5)},${errStr}`);
  }

  return {
    ok: true,
    survey: surveyTag,
    bands: bandList,
    count: filteredRows.length,
    originMjd,
    droppedPreLsst,
    text: outLines.join('\n'),
  };
}

async function classifyUploadedCsv() {
  const text = document.getElementById('csvTextarea').value.trim();
  const statusEl = document.getElementById('uploadFileStatus');
  if (!text) { showToast('Paste or drop a Roman or LSST CSV/ASCII light curve first'); return; }

  const check = validateAndPrepareRomanLsstCsv(text, state.uploadFilename || '');
  if (!check.ok) {
    statusEl.textContent = check.error;
    statusEl.classList.add('status-error');
    showToast(check.error);
    return;
  }
  statusEl.classList.remove('status-error');
  const trimNote = check.droppedPreLsst > 0 ? ` · trimmed ${check.droppedPreLsst} pre-LSST` : '';
  statusEl.textContent = `${check.survey} (${check.bands.join(', ')}) · ${check.count} epochs from ${formatUtcDate(check.originMjd)}${trimNote}`;

  const btn = document.getElementById('btnClassifyUpload');
  btn.disabled = true;
  try {
    // Pure Rubin / LSST CSV -> classify NATIVELY with BinML-LSST v2 (20-class 6-band ugrizy ONNX ensemble!)
    if (check.survey === 'LSST') {
      const res = await apiJson('/api/v1/lsst/classify/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: check.text }),
      });
      renderSimLsstResults({
        survey: 'lsst',
        label_hint: `Uploaded LSST (${check.bands.join('/')}) · ${state.uploadFilename || 'uploaded.csv'}`,
        score: res,
        photometry: res.photometry || {},
        evolution: [],
      });
      showToast(`Rubin/LSST ${state.uploadFilename || 'CSV'} · ${rubinDisplay(res).label || `${res.top_class} (${rubinScoreLabel(res.top_prob)})`}`);
      return;
    }

    const mBaseRaw = parseFloat(document.getElementById('uploadMBase').value);
    const tStartRaw = parseFloat(document.getElementById('uploadTStart').value);
    const payload = { text: check.text, filename: state.uploadFilename || 'uploaded.csv', n_steps: 18 };
    if (Number.isFinite(mBaseRaw)) payload.m_base_ref = mBaseRaw;
    if (Number.isFinite(tStartRaw)) {
      payload.t_start = tStartRaw >= 50000 ? Math.max(LSST_START_MJD, tStartRaw) : Math.max(0, tStartRaw);
    }

    state.simOriginMjd = Number.isFinite(tStartRaw) && tStartRaw >= 50000
      ? Math.max(LSST_START_MJD, tStartRaw)
      : (check.originMjd || LSST_START_MJD);

    const res = await apiJson('/api/v1/classify/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    renderSimResults(res);
    showToast(`Classified ${check.survey} ${payload.filename} → ${res.final_label}`);
  } catch (err) {
    showToast(`Upload classify error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

function loadSampleTransitCsv() {
  const rows = ['band,day,mag,mag_err'];
  const P = 2.45;
  for (let d = 0.02; d <= 36.0; d += 0.03) {
    const phase = ((d - 0.8) % P + P) % P;
    const inTr = Math.abs(phase - 0.0) < 0.055 || Math.abs(phase - P) < 0.055;
    const noise = (Math.sin(d * 97.1) * 0.003);
    const mag = 19.6 + (inTr ? 0.042 : 0.0) + noise;
    rows.push(`F146,${d.toFixed(4)},${mag.toFixed(4)},0.005`);
  }
  state.uploadFilename = 'sample_roman_transit.csv';
  document.getElementById('csvTextarea').value = rows.join('\n');
  document.getElementById('uploadFileStatus').textContent = `${rows.length - 1} Roman epochs loaded`;
  classifyUploadedCsv();
}

function loadSampleLsstCsv() {
  const rows = ['band,mjd,mag,mag_err'];
  const bands = [
    ['g', 20.6, 0.015],
    ['r', 19.8, 0.011],
    ['i', 19.3, 0.010],
    ['z', 19.0, 0.013],
  ];
  for (let d = 0; d <= 68; d += 0.85) {
    const [b, base, err] = bands[Math.floor(d * 1.7) % bands.length];
    const u = Math.sqrt(0.18 * 0.18 + Math.pow((d - 32.0) / 14.0, 2));
    const amp = (u * u + 2) / (u * Math.sqrt(u * u + 4));
    const dm = -2.5 * Math.log10(amp);
    const noise = Math.sin(d * 31.3) * err * 0.6;
    rows.push(`${b},${(LSST_START_MJD + 4 + d).toFixed(4)},${(base + dm + noise).toFixed(4)},${err.toFixed(4)}`);
  }
  state.uploadFilename = 'sample_lsst_microlens.csv';
  document.getElementById('csvTextarea').value = rows.join('\n');
  document.getElementById('uploadFileStatus').textContent = `${rows.length - 1} LSST epochs loaded`;
  classifyUploadedCsv();
}

async function injectSimulatedStar() {
  const btn = document.getElementById('btnSimInject');
  btn.disabled = true;
  try {
    const res = await apiJson('/api/v1/simulate/inject', {
      method: 'POST',
      headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ event_type: state.simType, params: collectSimParams(), seed: state.simSeed }),
    });
    showToast(`Injected ${res.oid} into classified Roman stream at Day ${Number(res.current_day).toFixed(1)}!`);
    setActiveTier('ALL');
    switchView('stream');
    await refreshStatus();
    await refreshAlerts();
    await selectStar(res.oid);
  } catch (err) {
    showToast(`Inject failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

/* ---------------------------------------------------------------------- Replay, Subscribe & Provenance */
function openSubscribeModal() {
  const origin = window.location.origin;
  const qp = buildFilterQueryParams();
  const atomUrl = `${origin}/api/v1/feeds/alerts.atom?${qp.toString()}`;
  const jsonUrl = `${origin}/api/v1/alerts?${qp.toString()}`;
  document.getElementById('subFilterSummary').textContent = qp.toString();
  document.getElementById('subAtomUrl').value = atomUrl;
  document.getElementById('subJsonUrl').value = jsonUrl;
  document.getElementById('subSlackSnippet').textContent =
`import requests
r = requests.get("${jsonUrl}").json()
for a in r["alerts"][:5]:
    print(f"[{a['alert_tier']}] {a['oid']} {a['latest_label']} P_anom={a['p_nonpspl']:.3f} E={a.get('energy_score')}")`;
  document.getElementById('subscribeModal').classList.remove('hidden');
}

function renderProvenanceAndApi(s) {
  const prov = s.provenance || {};
  const origin = window.location.origin;

  document.getElementById('pythonSnippet').textContent =
`import requests

BASE = "${origin}"

# 1. Live Vera C. Rubin / LSST alerts (20-class ELAsTiCC v2 + OOD, ~6 ms)
lsst = requests.get(
    f"{BASE}/api/v1/lsst/alerts",
    params={"prior_mode": "sky", "limit": 100},
).json()["alerts"]

# 2. Classify any Rubin alert live via NOIRLab ANTARES v2 or Fink
live = requests.post(
    f"{BASE}/api/v1/lsst/classify/antares-live/ANT2026wyszox5d7nsf"
).json()

# 3. Universal alert classifier (auto-routes ANY Roman GBTDS/HLTDS/HLWAS or Rubin/LSST packet)
# requests.post(f"{BASE}/api/v1/classify/alert", json={"packet": your_alert_dict}).json()

# 4. Classified Roman alerts, light curve & Lomb-Scargle periodogram
alerts = requests.get(
    f"{BASE}/api/v1/alerts", params={"tier": "ALERTS"}
).json()["alerts"]
oid = alerts[0]["oid"]
lc = requests.get(f"{BASE}/api/v1/alerts/{oid}/lightcurve").json()
pg = requests.get(f"{BASE}/api/v1/alerts/{oid}/periodogram").json()`;

  const rows = [
    ['Bramhaand broker', esc(s.broker_version || '—')],
    ['BinML package', esc(prov.binml_version || '1.0.0')],
    ['Checkpoint / Ensemble', `${esc(prov.weights_name)} (${esc(prov.backend)}, ${prov.n_ensemble || 1}×)`],
    ['Weights SHA-256', `<span class="mono">${esc((prov.weights_sha256 || '').slice(0, 24))}…</span>`],
    ['Anomaly Threshold (90% purity)', `<span class="mono">${Number(prov.anomaly_threshold || 0).toFixed(6)}</span>`],
    ['OOD Energy / Faint Guard', `<span class="mono">E > ${prov.ood_energy_threshold ?? -5.5} · m_base > ${prov.faint_mag_guard ?? 24.5}</span>`],
    ['Time-Gated Persistence', `${esc(prov.persistence_required)}× updates ≥ ${prov.min_persistence_gap_days ?? 1.5} d apart`],
    ['Replay Seed / Source', prov.replay_source ? `${esc(prov.replay_source)} (seed ${esc(prov.replay_seed)})` : 'Live Roman Feed'],
  ];
  document.getElementById('provenanceDetails').innerHTML = rows.map(
    ([k, v]) => `<div class="prov-row"><span class="muted">${esc(k)}</span><strong>${v}</strong></div>`
  ).join('');
  document.getElementById('scientificNotice').textContent = prov.scientific_notice || '';

  const runs = s.recent_runs || [];
  const runsTbody = document.getElementById('runsTableBody');
  if (runsTbody) {
    runsTbody.innerHTML = runs.length
      ? runs.map((r) => `
          <tr>
            <td class="mono">#${r.run_id}</td>
            <td class="mono">${esc(r.started_utc)}</td>
            <td class="mono">${esc(r.source)}</td>
            <td class="mono">${Number(r.day_lo).toFixed(1)} → ${Number(r.day_hi).toFixed(1)}</td>
            <td class="num mono">${r.n_events_updated}</td>
            <td class="num mono">${r.n_new_points}</td>
            <td class="num mono" style="color:var(--c-nonpspl)">${r.n_confirmed}</td>
            <td class="num mono">${Number(r.inference_ms).toFixed(1)} ms</td>
            <td class="mono">${esc(r.backend)}</td>
          </tr>`).join('')
      : `<tr><td colspan="9" class="empty-cell">No ingest runs recorded yet.</td></tr>`;
  }

  const tl = s.roman_timeline || {};
  const tlItems = [
    ['Rubin / LSST Survey Start (Graph Origin)', `${LSST_START_DATE} (MJD ${LSST_START_MJD.toFixed(1)})`],
    ['Roman Launch (Falcon Heavy → L2)', tl.launch_date],
    ['First Commissioning Images Released', tl.commissioning_first_images],
    ['Routine Science Operations Begin', tl.science_operations_start],
    ['Roman Season 1 (High-Cadence)', `${tl.gbtds_season1_start} → ${tl.gbtds_season1_end}`],
    ['Earliest Live Roman Streaming', tl.gbtds_season1_live_alerts_est],
    ['Roman Season 2 (Prior Baselines)', `${tl.gbtds_season2_start} → ${tl.gbtds_season2_end}`],
    ['SOC L2 Prompt Latency', tl.l2_prompt_latency_hours],
    ['RAPID Kafka Alert Latency after L2', tl.rapid_kafka_latency_after_l2],
  ];
  const tlEl = document.getElementById('timelineBody');
  if (tlEl) {
    tlEl.innerHTML = tlItems.map(
      ([k, v]) => `<div class="tl-item"><span>${esc(k)}</span><strong class="mono">${esc(v || '—')}</strong></div>`
    ).join('');
  }
}

/* ---------------------------------------------------------------------- Live Rubin / LSST Co-Hosted View */
function buildLsstQueryParams(overrideLimit = null) {
  const L = state.lsst;
  const qp = new URLSearchParams({
    dashboard: 'true',
    prior_mode: L.priorMode,
    sort: L.sort,
    limit: String(overrideLimit ?? L.limit ?? 200),
  });
  if (L.classFilter === '__PRIOR_FLIP__') qp.set('prior_flip', 'true');
  else if (L.classFilter === '__SN_AGREE__' && L.priorMode === 'sky') qp.set('sn_agreement', 'true');
  else if (L.classFilter === '__SN__' || L.classFilter === '__SN_AGREE__') qp.set('sn_only', 'true');
  else if (L.classFilter) qp.set('top_class', L.classFilter);
  if (L.domain) qp.set('domain', L.domain);
  if (L.oodOnly) qp.set('ood_only', 'true');
  if (L.tnsOnly) qp.set('tns_only', 'true');
  if (L.freshSnOnly) {
    qp.set('sn_only', 'true');
    qp.set('uncatalogued_only', 'true');
    qp.set('min_prob', '0.8');
  }
  if (L.search.trim()) {
    const cone = parseConeSearch(L.search);
    if (cone) {
      qp.set('ra', String(cone.ra));
      qp.set('dec', String(cone.dec));
      qp.set('radius', String(cone.radius));
    } else {
      qp.set('search', L.search.trim());
    }
  }
  return qp;
}

function lsstUtcStamp(iso) {
  if (typeof iso !== 'string' || !iso) return '—';
  // An absent timestamp or a date alone cannot establish a receipt time.
  if (!/^\d{4}-\d\d-\d\d[T ]\d\d:\d\d/.test(iso)) return '—';
  const time = Date.parse(/(Z|[+-]\d\d:\d\d)$/i.test(iso) ? iso : iso + 'Z');
  return Number.isFinite(time) ? new Date(time).toISOString().slice(0, 19).replace('T', ' ') + ' UTC' : '—';
}

function tnsSyncLabel(catalog) {
  switch (catalog?.state) {
    case 'ready': return 'Ready';
    case 'updating': return 'Updating';
    case 'delayed': return 'Update delayed';
    case 'disabled': return 'Disabled';
    default: return 'Unavailable';
  }
}

function lsstPollTime(iso) {
  const checked = lsstUtcStamp(iso);
  if (checked === '—') return '';
  const today = new Date().toISOString().slice(0, 10);
  return checked.startsWith(today) ? checked.slice(11, 16) + ' UTC' : checked.slice(0, 16) + ' UTC';
}

function singleTnsPosition(match, oid) {
  return match?.ambiguous === false && match.candidate_count === 1 &&
    typeof oid === 'string' && lsstSourceId(oid) && match.dia_object_id === oid &&
    typeof match.name === 'string' && /^[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}$/.test(match.name) &&
    Number.isFinite(match.separation_arcsec) && match.separation_arcsec >= 0;
}

function tnsTiming(match) {
  let first = lsstUtcStamp(match.first_detection_utc);
  if (first === '—' && Number.isFinite(match.first_detection_mjd)) {
    first = `MJD ${match.first_detection_mjd.toFixed(6)} TAI`;
  }
  const received = lsstUtcStamp(match.time_received);
  const days = match.days_before_report;
  let interval = '';
  if (first !== '—' && received !== '—' && Number.isFinite(days)) {
    const span = Math.abs(days);
    const value = span >= 1 ? `${span.toFixed(2)} d` : span >= 1 / 24 ? `${(span * 24).toFixed(1)} h` :
      span >= 1 / 1440 ? `${Math.round(span * 1440)} min` : 'Under 1 min';
    interval = days === 0 ? 'Same recorded time' : `${value} ${days > 0 ? 'before' : 'after'} TNS receipt`;
  }
  const evidence = received !== '—' && match.broker_before_report === true
    ? 'Recorded locally before receipt' : (days > 0 && interval ? 'Observation timing only' : '');
  return { first, received, interval, evidence };
}

function tnsObjectName(match) {
  return [match.name_prefix, match.name].filter(Boolean).join(' ');
}

function tnsGroups(match) {
  return [match.reporting_group && `Reported by ${match.reporting_group}`,
    match.source_group && match.source_group !== match.reporting_group && `Source group ${match.source_group}`]
    .filter(Boolean).join(' · ');
}

function renderLsstLocalTns(item) {
  const panel = document.getElementById('lsstLocalTns');
  if (!panel) return;
  const match = item.tns_local;
  const catalog = state.lsst.status?.alerts?.tns_catalog;
  if (!match) {
    const empty = catalog?.state === 'ready' ? 'No positional match recorded' : tnsSyncLabel(catalog);
    panel.textContent = `Local TNS · ${match === undefined ? 'No local check on this response' : empty}`;
    return;
  }
  if (!singleTnsPosition(match, item.dia_object_id)) {
    panel.textContent = match.ambiguous || match.candidate_count > 1
      ? 'Local TNS · Ambiguous position. Multiple objects are nearby.'
      : 'Local TNS · Could not verify this association.';
    return;
  }
  const { first, received, interval, evidence } = tnsTiming(match.detection_verified === false
    ? { time_received: match.time_received } : match);
  const description = [match.type, tnsGroups(match)].filter(Boolean).join(' · ');
  const url = `https://www.wis-tns.org/object/${encodeURIComponent(match.name)}`;
  panel.innerHTML = `<div class="lsst-xm-card">
    <div class="lsst-xm-top"><span class="lsst-xm-cat">Local TNS · positional candidate</span>
      <span class="lsst-xm-sep mono">${match.separation_arcsec.toFixed(3)}″</span></div>
    <div><a target="_blank" rel="noopener" class="lsst-xm-name" href="${url}">${esc(tnsObjectName(match))} ↗</a>
      ${description ? ' · ' + esc(description) : ''}</div>
    <div>${match.detection_verified === false ? 'Timing withheld · Could not verify the Rubin detection history'
      : `Earliest stored Rubin detection · ${esc(first)}`}</div>
    <div>TNS receipt · ${esc(received)}</div>
    ${interval || evidence ? `<div class="lsst-xm-name">${esc([interval, evidence].filter(Boolean).join(' · '))}</div>` : ''}
    <div class="lsst-xm-sub">Verify the association. These times cannot establish when the broker classified the object.</div>
  </div>`;
}

function renderRubinCounts(alerts) {
  const counts = alerts.dashboard_counts?.[state.lsst.priorMode] ?? alerts;
  setText('lsstKpiOod', Number(counts.class99_ood_candidates ?? 0).toLocaleString());
  if (counts.galactic_count != null) setText('lsstKpiGal', Number(counts.galactic_count).toLocaleString());
  if (counts.extragalactic_count != null) setText('lsstKpiExgal', Number(counts.extragalactic_count).toLocaleString());
}

// The latest finished night whose Rubin objects were looked up here one by one.
function rubinNightCheck(check) {
  const night = check?.nights?.[0];
  if (!night || !(night.listed > 0 || night.unreadable > 0 || night.fink_objects > 0)) return '';
  const day = new Date(`${night.night}T00:00:00Z`).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', timeZone: 'UTC' });
  const fink = Number(night.fink_objects ?? 0);
  if (!(night.listed > 0) && fink) return ` · ${day} night: ANTARES lists no objects, Fink has ${fink.toLocaleString()}`;
  const objects = `${Number(night.listed).toLocaleString()} ${night.listed === 1 ? 'object' : 'objects'}`;
  // ANTARES files an object under its newest night, so its number is lower. Far lower means that alerts are late.
  const late = fink > 2 * night.listed ? `, Fink has ${fink.toLocaleString()}` : '';
  const unreadable = night.unreadable > 0 ? `, ${Number(night.unreadable).toLocaleString()} unreadable` : '';
  if (night.missing === 0 && night.stored === night.listed) return ` · ${day} night: ${unreadable || night.listed === 1 ? '' : 'all '}${objects} stored${unreadable}${late}`;
  return ` · ${day} night: ${Number(night.missing).toLocaleString()} of ${objects} missing${unreadable}${late}`;
}

async function refreshLsstStatus() {
  const st = await apiJson('/api/v1/lsst/status');
  const initial = !state.lsst.status;
  state.lsst.status = st;
  const a = st.alerts || {};
  const total = Number(a.total_objects ?? 0);
  setText('lsstKpiTotal', total.toLocaleString());
  renderRubinCounts(a);
  setText('lsstKpiTns', Number(a.tns_crossmatched ?? 0).toLocaleString());
  const pollTime = lsstPollTime(a.last_poll_utc);
  setText('lsstHeaderSync', (pollTime ? `${total.toLocaleString()} live · ${pollTime}` : `${total.toLocaleString()} objects`) + rubinNightCheck(a.backfill_audit?.stream_check));
  const dot = document.getElementById('lsstOnlineDot');
  if (dot) dot.classList.toggle('hidden', !st.online);
  const isV2 = Boolean(st.model?.is_v2 || (st.classes || []).length >= 19);
  const altBtn = document.getElementById('lsstAltPriorBtn');
  if (altBtn) altBtn.textContent = isV2 ? 'Balanced' : 'PLAsTiCC';
  const clsSel = document.getElementById('lsstClassSelect');
  const clsList = Array.isArray(st.classes) && st.classes.length ? st.classes : null;
  if (clsSel && clsList && (clsSel.options.length !== clsList.length + 6 || !clsSel.querySelector('option[value="__PRIOR_FLIP__"]'))) {
    const curVal = clsSel.value;
    clsSel.innerHTML = `<option value="">All ${clsList.length} classes</option><option value="__SN__">Supernova (all types)</option>` +
      clsList.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join('') +
      '<option value="Flat">Flat</option><option value="Solar System">Solar System</option><optgroup label="Review"><option value="__SN_AGREE__" hidden disabled>Supernova · both agree</option><option value="__PRIOR_FLIP__">Domain changes with prior</option></optgroup>';
    clsSel.value = curVal;
  }
  syncRubinOpinionFilter();
  // Details can arrive first. Fill in the model cutoffs and local catalog state
  // without issuing new image, catalog or chart requests.
  if (initial && state.lsst.currentItem) {
    renderLsstInspector(state.lsst.currentItem, state.lsst.currentPhot, { metadataOnly: true });
  }
}

async function refreshLsstAlerts({ skipAutoSelect = false, forceSelectFirst = false, preserveScroll = false } = {}) {
  const selectionAtRequest = state.lsst.selectAbort;
  updateRubinFilters();
  document.getElementById('btnLsstFreshSNe')?.setAttribute('aria-pressed', String(Boolean(state.lsst.freshSnOnly)));
  const sortMenu = document.getElementById('lsstSortSelect');
  if (sortMenu) sortMenu.title = state.lsst.sort === 'n_alerts'
    ? 'Reported detections in the stored Rubin history, excluding forced measurements'
    : state.lsst.sort === 'n_obs' ? 'Observations in the base model sequence (up to 384)' : '';
  const listEl = document.getElementById('lsstTableBody');
  const prevScroll = (preserveScroll && listEl) ? listEl.scrollTop : 0;
  const qp = buildLsstQueryParams();
  const csvQp = buildLsstQueryParams(500);
  const csvBtn = document.getElementById('btnLsstExportCsv');
  if (csvBtn) csvBtn.href = `/api/v1/lsst/alerts.csv?${csvQp.toString()}`;
  const atomBtn = document.getElementById('btnLsstAtomFeed');
  if (atomBtn) {
    const atomQp = buildLsstQueryParams(50);
    atomQp.delete('sort');
    atomBtn.href = `/api/v1/lsst/feeds/alerts.atom?${atomQp.toString()}`;
  }
  const wanted = Number(state.lsst.limit || 200);
  state.lsst.queueAbort?.abort();
  const ctrl = new AbortController();
  state.lsst.queueAbort = ctrl;
  let res;
  try {
    const listQuery = new URLSearchParams(qp);
    listQuery.set('compact', 'true');
    const solar = state.lsst.classFilter === SOLAR;
    for (const button of [csvBtn, atomBtn]) button?.classList?.toggle('hidden', solar);
    res = solar
      ? await apiJson(solarQuery(qp, wanted), { signal: ctrl.signal }).then(r => ({ total: r.total, alerts: r.objects.map(solarItem) }))
      : wanted > 500
      ? await fetchLsstAlertsPaginated(listQuery, wanted, ctrl.signal)
      : await apiJson(`/api/v1/lsst/alerts?${listQuery.toString()}`, { signal: ctrl.signal });
  } catch (err) {
    if (ctrl.signal.aborted) return;
    throw err;
  }
  // The filters can change and then change back before an old request resolves.
  if (ctrl.signal.aborted || qp.toString() !== buildLsstQueryParams().toString()) return;
  state.lsst.alerts = res.alerts || [];
  state.lsst.total = Number(res.total ?? state.lsst.alerts.length);
  setText('lsstTableCount', `${state.lsst.alerts.length.toLocaleString()} / ${state.lsst.total.toLocaleString()}`);
  renderLsstTable();
  if (preserveScroll && listEl) {
    listEl.scrollTop = prevScroll;
  }
  // Keep any selection made while the filtered list was loading.
  if (rubinPhone() || state.activeView !== 'lsst' || state.lsst.selectAbort !== selectionAtRequest) return;
  if (forceSelectFirst && state.lsst.alerts.length) {
    selectLsstObject(state.lsst.alerts[0].dia_object_id);
  } else if (!skipAutoSelect && !state.lsst.currentItem && state.lsst.alerts.length) {
    selectLsstObject(state.lsst.alerts[0].dia_object_id);
  }
}

function resetLsstFilters() {
  state.lsst.classFilter = '';
  state.lsst.domain = '';
  state.lsst.oodOnly = false;
  state.lsst.tnsOnly = false;
  state.lsst.freshSnOnly = false;
  state.lsst.search = '';
  state.lsst.limit = 200;
  const sInp = document.getElementById('globalLookupInput');
  if (sInp) sInp.value = '';
  const clsSel = document.getElementById('lsstClassSelect');
  if (clsSel) { clsSel.value = ''; clsSel.classList.remove('active'); }
  resetLsstLiveLookup();
  document.querySelectorAll('#lsstClassPills .queue-pill').forEach((p) => {
    p.classList.remove('active');
  });
  document.querySelectorAll('#lsstDomainGroup .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.domain === '');
  });
  refreshLsstAlerts({ forceSelectFirst: true });
}

function rubinScoreLabel(prob, decimals = 1) {
  if (!Number.isFinite(prob) || prob < 0 || prob > 1) return '—';
  if (prob > 0.999) return '>99.9%';
  if (prob > 0.99 && decimals === 0) return '>99%';
  return (prob * 100).toFixed(decimals) + '%';
}

// Group the stored winner for display only. Never pick a different winner by summing scores.
const RUBIN_SN = new Set(['SNIa', 'SNIa-91bg', 'SNIax', 'SNIbc', 'SNII', 'SLSN-I']);
function rubinCategory(cls) {
  if (RUBIN_SN.has(cls)) return 'Supernova';
  if (cls === 'uLens-Single' || cls === 'uLens-Binary') return 'Microlensing';
  return cls;
}

function rubinCategorySummary(cls, prob, probs) {
  const category = rubinCategory(cls);
  const totals = new Map();
  for (const [name, value] of Object.entries(probs)) {
    if (!Number.isFinite(value) || value < 0 || value > 1) continue;
    const key = rubinCategory(name);
    totals.set(key, (totals.get(key) || 0) + value);
  }
  const score = totals.get(category) ?? prob;
  const larger = [...totals].sort((a, b) => b[1] - a[1])[0];
  const note = larger && larger[1] > score + .0001
    ? `BinML ranks individual classes. Combined, ${larger[0]} scores higher (${rubinScoreLabel(Math.min(1, larger[1]))}).` : '';
  const grouped = category !== cls && totals.has(category) &&
    Object.keys(probs).some(c => c !== cls && rubinCategory(c) === category);
  const label = grouped ? `${category} (${rubinScoreLabel(Math.min(1, score))})`
    : `${category === cls ? '' : category + ' · '}${cls} (${rubinScoreLabel(prob)})`;
  return { label, note, grouped, score: Math.min(1, score) };
}

function renderRubinOpinion(item, cls) {
  const el = document.getElementById('lsstSecondOpinion');
  if (!el) return;
  el.className = 'hidden';
  for (const id of ['lsstOpinionState', 'lsstOpinionResult', 'lsstOpinionEvidence']) setText(id, '');
  const so = item.second_opinion;
  if (!so || state.lsst.priorMode !== 'sky' || item.model_stage !== 'v9.1' || rubinDisplay(item, cls).label) return;

  if (so.state === 'waiting' || so.state === 'not_possible') {
    el.className = 'rubin-opinion pending';
    setText('lsstOpinionState', so.state === 'waiting' ? 'Waiting for data' : 'Unavailable');
    if (so.state === 'not_possible') {
      setText('lsstOpinionEvidence', so.reason === 'insufficient_detections'
        ? 'Fink has fewer than four usable detections.' : 'No second opinion for these observations.');
    }
    return;
  }
  if (so.state !== 'ready' || !so.category || rubinScoreLabel(so.category_prob) === '—') return;
  const agrees = rubinCategory(cls) === so.category;
  el.className = 'rubin-opinion' + (agrees ? '' : ' differs');
  setText('lsstOpinionState', agrees ? 'Same category' : 'Different category');
  const cataloged = so.category_source === 'gaia_dr4';
  setText('lsstOpinionResult', cataloged ? `${so.category} (from Gaia DR4)` : `${so.category} (${rubinScoreLabel(so.category_prob)})`);
  const facts = so.facts || {};
  const details = [];
  if (cataloged) details.push(`Model score for this type ${rubinScoreLabel(so.category_prob)}`);
  if (so.best_guess && rubinCategory(so.best_guess) === so.category) details.push(`Best guess · ${so.best_guess}`);
  if (so.category === 'Residual') details.push('Possible subtraction artifact');
  if (facts.both_signs) details.push('Brighter and fainter than the reference');
  if (facts.gaia?.matched && Number.isFinite(facts.gaia.sep_arcsec)) {
    details.push(`Gaia DR4 match ${facts.gaia.sep_arcsec.toFixed(2)}″ away`);
    if (typeof facts.gaia.listed_type === 'string') details.push(`Gaia DR4 lists it as ${facts.gaia.listed_type}`);
  }
  if (so.category === 'Dwarf-Nova' && facts.dwarf_nova_height_kpc > 5) {
    details.push(`Doubtful · about ${facts.dwarf_nova_height_kpc.toFixed(0)} kpc above the Milky Way disc if this was its peak`);
  }
  if (Number.isFinite(so.latest_mjd)) {
    details.push(`Fink through MJD ${so.latest_mjd.toFixed(4)}`);
  }
  setText('lsstOpinionEvidence', details.join(' · '));
}

function syncRubinOpinionFilter() {
  const menu = document.getElementById('lsstClassSelect');
  const sky = state.lsst.priorMode === 'sky';
  const option = menu?.querySelector?.('option[value="__SN_AGREE__"]');
  const enabled = state.lsst.status?.second_opinion_enabled === true;
  if (option) option.hidden = option.disabled = !(sky && enabled);
  if (!(sky && enabled) && state.lsst.classFilter === '__SN_AGREE__') {
    state.lsst.classFilter = '__SN__';
    if (menu) menu.value = '__SN__';
    showToast('Switched to all supernovae. The agreement filter needs the sky prior and second opinions.');
  }
}

function rubinQueueCount(item, sort) {
  const useInputs = sort === 'n_obs';
  const n = useInputs ? item.n_valid_obs : item.n_dia_sources;
  if (!Number.isSafeInteger(n) || n < 0) return '—';
  const unit = useInputs ? 'input' : 'alert';
  return n.toLocaleString('en-US') + ' ' + unit + (n === 1 ? '' : 's');
}

// Rubin spells a Solar System ID as the ASCII letters of its packed designation. Other IDs start with a small byte.
const SOLAR = 'Solar System';
function solarSystemId(oid) {
  if (!/^[1-9]\d{14,18}$/.test(String(oid))) return false;
  const letters = BigInt(oid).toString(16).padStart(16, '0').match(/../g).map(hex => String.fromCharCode(parseInt(hex, 16))).join('');
  return /^[\0A-Za-z0-9_][A-Za-z0-9_]{7}$/.test(letters);
}

function rubinObjectUrl(oid) {
  return `/api/v1/lsst/${solarSystemId(oid) ? 'solar-system' : 'alerts'}/${encodeURIComponent(oid)}`;
}

// A Solar System record in the shape of an alert. It has no classification.
function solarItem(row) {
  return row?.ss_object_id ? { ...row, dia_object_id: row.ss_object_id, n_dia_sources: row.n_points,
    top_class: SOLAR, top_class_plasticc: SOLAR } : row;
}

function solarQuery(qp, limit) {
  const query = new URLSearchParams({ sort: qp.get('sort') === 'latest_mjd' ? 'latest_mjd' : 'n_points', limit: String(limit) });
  if (qp.get('search')) query.set('search', qp.get('search'));
  return `/api/v1/lsst/solar-system?${query}`;
}

// Display deferrals leave the stored research scores intact.
function rubinDisplay(item, cls = item.top_class) {
  if (cls === SOLAR) return { label: SOLAR, flat: false, sparse: false, stale: false };
  const deferred = cls === 'Flat' || Boolean(item.detectability?.is_flat || item.suppress_probabilities);
  const sparse = Number.isSafeInteger(item.n_valid_obs) && item.n_valid_obs >= 0 && item.n_valid_obs <= 3;
  const stale = item.enriched_mjd != null && item.latest_mjd != null && item.enriched_mjd < item.latest_mjd;
  const flat = sparse || deferred;
  const label = flat ? 'Flat' : stale ? 'Earlier score' : '';
  return { label, flat, sparse, stale };
}

function rubinPrediction(item) {
  const alt = state.lsst.priorMode === 'plasticc';
  const probs = (alt ? item.probabilities_plasticc : item.probabilities) || {};
  const isV2 = Boolean(state.lsst.status?.model?.is_v2 || Object.keys(probs).length >= 19);
  const rawSet = alt ? item.conformal_set_95_plasticc : item.conformal_set_95;
  return {
    cls: alt ? item.top_class_plasticc : item.top_class,
    prob: alt ? item.top_prob_plasticc : item.top_prob,
    probs, isV2,
    cset: Array.isArray(rawSet) ? rawSet : null,
    prior: alt ? (isV2 ? 'Balanced ELAsTiCC prior' : 'PLAsTiCC prior') : 'Rubin sky-rate prior',
  };
}

// Class-specific cutoffs can exclude the highest-scoring class, even for a singleton set.
function rubinSetNote(cset, cls) {
  if (!Array.isArray(cset)) return 'Prediction set unavailable.';
  if (!cset.length) return 'The nominal 95% prediction set is empty.';
  const note = `Nominal 95% set · ${cset.join(', ')}.`;
  return cset.includes(cls) ? note : `${note} ${cls} is outside this set.`;
}

function rubinDomainText(scores) {
  if (!Number.isFinite(scores?.galactic) || !Number.isFinite(scores?.extragalactic)) return '';
  return 'Galactic ' + rubinScoreLabel(scores.galactic) + ' · Extragalactic ' + rubinScoreLabel(scores.extragalactic);
}

function renderRubinDomain(id, scores) {
  const badge = document.getElementById(id);
  if (!badge) return;
  if (!scores) {
    badge.classList.add('hidden');
    badge.textContent = '';
    badge.title = '';
    return;
  }
  const gal = scores.leader === 'galactic';
  badge.className = 'domain-pill' + (scores.split ? '' : gal ? ' domain-galactic' : ' domain-extragalactic');
  badge.textContent = scores.split ? 'Split scores' : gal ? 'Galactic' : 'Extragalactic';
  badge.title = rubinDomainText(scores) || 'Domain of the leading model class';
}

function rubinDomainReview(item) {
  const { cls, isV2 } = rubinPrediction(item);
  if (rubinDisplay(item, cls).label) return {};
  const ev = item.domain_evidence;
  const alt = state.lsst.priorMode === 'plasticc';
  const scores = alt ? ev?.balanced : ev?.sky;
  if (!scores) return {};
  const notes = [];
  const nearby = ev.nearby || [];
  const cross = nearby.find(m => m.domain !== scores.leader);
  const mismatch = cross || nearby.find(m => m.expected_class && m.expected_class !== cls);
  if (mismatch) {
    const d = Number(mismatch.sep_arcsec).toFixed(3) + '″';
    const source = mismatch.catalog === 'GAIA_DR3'
      ? 'Gaia shows a star ' + d + ' away with a ' + Number(mismatch.plx_snr).toFixed(1) + 'σ parallax.'
      : mismatch.catalog + ' lists ' + mismatch.catalog_type + ' (' + mismatch.expected_class + ') ' + d + ' away.';
    notes.push(source + ' Check the association.');
  }
  if (scores.split) notes.push('Combined class scores · ' + rubinDomainText(scores) + '.');
  if (ev.prior_flip) {
    const other = alt ? 'sky' : (isV2 ? 'balanced' : 'PLAsTiCC');
    notes.push('The ' + other + ' prior favors ' + (alt ? item.top_class : item.top_class_plasticc) + ' in the other domain.');
  }
  return { scores, note: notes.join(' ') };
}

function rubinUnusualNote(item) {
  if (item.is_ood_99) return 'Base-model distance exceeds the 99th percentile cutoff.';
  if (item.is_class99_anomaly_candidate) return 'The base model flagged this input for review.';
  return '';
}

function rubinReportScore(item) {
  // Copy the selected result. A separate cross-match may use another prior or epoch.
  const { cls, prob, probs, cset, prior } = rubinPrediction(item);
  const { flat, stale } = rubinDisplay(item, cls);
  if (cls === SOLAR) return `${SOLAR} · Moving object recognised by Rubin. Not classified by BinML.`;
  if (flat) return 'Flat · Awaiting more data. No physical class assigned.';
  if (stale) return 'New measurements received. Earlier score withheld.';
  const stage = item.model_stage || 'base model';
  const summary = rubinCategorySummary(cls, prob, probs);
  return [`BinML-LSST ${stage} · ${prior} · ${summary.label}`,
    summary.grouped && `BinML best guess · ${cls} (${rubinScoreLabel(prob)}).`, summary.note,
    rubinDomainReview(item).note, rubinSetNote(cset, cls), rubinUnusualNote(item)].filter(Boolean).join(' ');
}

function renderLsstTable() {
  const listEl = document.getElementById('lsstTableBody');
  if (!listEl) return;
  const rows = state.lsst.alerts;
  const usePl = state.lsst.priorMode === 'plasticc';

  if (!rows.length) {
    const q = state.lsst.search.trim();
    const isIdLike = /^\d{10,24}$/.test(q) || /^ANT[A-Za-z0-9]{6,32}$/i.test(q);
    const srcName = /^ANT/i.test(q) ? 'ANTARES' : 'Fink';
    listEl.innerHTML = `
      <div class="empty-state">
        <div>No stored Rubin alerts match these filters.</div>
        ${isIdLike ? `<button class="btn btn-primary btn-sm" id="btnEmptyLiveLookup">Fetch &amp; classify ${esc(q)} from ${srcName}</button>` : ''}
        <button class="btn btn-ghost btn-sm" id="btnEmptyResetLsst">Reset filters</button>
      </div>`;
    document.getElementById('btnEmptyResetLsst')?.addEventListener('click', resetLsstFilters);
    document.getElementById('btnEmptyLiveLookup')?.addEventListener('click', () => runLsstLiveLookup(q));
    return;
  }

  const rowsHtml = rows.map((ev) => {
    const cls = usePl ? ev.top_class_plasticc : ev.top_class;
    const prob = Number(usePl ? ev.top_prob_plasticc : ev.top_prob);
    const { label, flat } = rubinDisplay(ev, cls);
    const col = label ? LSST_CLASS_COLORS.Flat : (LSST_CLASS_COLORS[cls] || '#38BDF8');
    const isSel = ev.dia_object_id === state.lsst.selectedOid;
    const category = rubinCategory(cls);
    // Direct lookups can prepend a detail record instead of a compact queue row.
    const probs = usePl ? ev.probabilities_plasticc : ev.probabilities;
    let combined = ev.display_category_prob;
    if (category !== cls && !Number.isFinite(combined) && probs) {
      const summary = rubinCategorySummary(cls, prob, probs);
      if (summary.grouped) combined = summary.score;
    }
    const grouped = category !== cls && Number.isFinite(combined);
    const score = grouped ? combined : prob;
    const result = label || `${grouped ? category : cls} ${rubinScoreLabel(score, 0)}`;
    const other = !label && !usePl && ev.second_opinion_category;
    const difference = other && other !== category
      ? `<div class="q-second">Second opinion · ${esc(other)}</div>` : '';

    let subLeft = '';
    if (ev.tns_name) {
      subLeft = `<span class="q-tns" title="Upstream TNS label">${esc(ev.tns_name)}${ev.tns_type ? ' · ' + esc(ev.tns_type) : ''} · upstream</span>`;
    } else if (ev.simbad_otype) {
      subLeft = `<span>SIMBAD: ${esc(ev.simbad_otype)}</span>`;
    } else if (ev.vsx_type) {
      subLeft = `<span>VSX: ${esc(ev.vsx_type)}</span>`;
    } else if (cls === SOLAR) {
      subLeft = `<span>${esc(ev.name)}</span>`;
    } else if (label) {
      subLeft = flat ? '<span>Needs more data</span>' : '<span>New observations</span>';
    } else if (ev.fink_tag) {
      subLeft = `<span>${esc(String(ev.fink_tag).replace(/_/g, ' '))}</span>`;
    }

    const dateStr = formatShortDate(ev.latest_mjd);
    const obsStr = rubinQueueCount(ev, state.lsst.sort);
    const countTitle = 'Stored detections excluding forced points · ' + rubinQueueCount(ev, 'n_alerts')
      + ' · Base model sequence · ' + rubinQueueCount(ev, 'n_obs');
    const sepStr = ev.sep_arcsec != null ? `${Number(ev.sep_arcsec) < 120 ? Number(ev.sep_arcsec).toFixed(1) + '″' : (Number(ev.sep_arcsec) / 60).toFixed(1) + '′'} · ` : '';

    return `
      <button type="button" class="queue-row ${isSel ? 'selected' : ''}" data-loid="${esc(ev.dia_object_id)}" role="option" aria-selected="${isSel ? 'true' : 'false'}">
        <div class="q-line-1">
          <span class="q-id mono">${esc(ev.dia_object_id)}</span>
          <span class="q-class mono"><span class="q-dot" style="background:${col}"></span>${esc(result)}</span>
        </div>
        <div class="q-line-2">
          <span class="q-sub-left">${subLeft || '<span>Rubin alert</span>'}</span>
          <span class="q-sub-right mono" title="${esc(countTitle)}">${esc(sepStr)}${esc(dateStr)} · ${esc(obsStr)}</span>
        </div>${difference}
      </button>`;
  }).join('');

  const remaining = Math.max(0, Number(state.lsst.total || 0) - rows.length);
  const limit = Math.min(state.lsst.total, 5000);
  const footerHtml = remaining > 0 && rows.length < limit
    ? `<div class="queue-footer">
         <span class="muted">Showing 1–${rows.length.toLocaleString()} of ${state.lsst.total.toLocaleString()} alerts</span>
         <div class="queue-footer-actions">
           <button class="btn btn-ghost btn-sm" id="btnLsstLoadMore">Load next 200</button>
           <button class="btn btn-ghost btn-sm" id="btnLsstLoadAll">Show ${limit.toLocaleString()}</button>
         </div>
       </div>`
    : '';
  listEl.innerHTML = rowsHtml + footerHtml;

  listEl.querySelectorAll('.queue-row[data-loid]').forEach((row) => {
    row.addEventListener('click', async () => {
      if (rubinPhone()) row.setAttribute('aria-busy', 'true');
      try { await selectLsstObject(row.dataset.loid, { openDetail: true }); }
      finally { row.removeAttribute('aria-busy'); }
    });
  });
  document.getElementById('btnLsstLoadMore')?.addEventListener('click', async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    btn.textContent = 'Loading…';
    try {
      state.lsst.limit = Math.min(5000, (state.lsst.limit || 200) + 200);
      await refreshLsstAlerts({ skipAutoSelect: true, preserveScroll: true });
    } catch (err) {
      btn.disabled = false;
      btn.textContent = 'Load next 200';
      showToast(`Load more failed: ${err.message}`);
    }
  });
  document.getElementById('btnLsstLoadAll')?.addEventListener('click', async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    btn.textContent = 'Loading…';
    try {
      state.lsst.limit = Math.min(5000, Math.max(state.lsst.total || 5000, 200));
      await refreshLsstAlerts({ skipAutoSelect: true, preserveScroll: true });
    } catch (err) {
      btn.disabled = false;
      btn.textContent = `Show ${limit.toLocaleString()}`;
      showToast(`Load all failed: ${err.message}`);
    }
  });
}

function markLsstSelection(oid) {
  state.lsst.selectedOid = oid;
  const affected = `#lsstTableBody .selected[data-loid], #lsstTableBody [data-loid="${lsstSourceId(oid)}"]`;
  document.querySelectorAll(affected).forEach((row) => {
    const isSel = row.dataset.loid === oid;
    row.classList.toggle('selected', isSel);
    row.setAttribute('aria-selected', isSel ? 'true' : 'false');
  });
}

// On a phone the queue and inspector share one column. Keep the queue
// mounted so filters, fetched rows and the selected position survive Back.
const PHONE_QUERY = '(max-width: 740px)';
function rubinPhone() {
  return Boolean(window.matchMedia?.(PHONE_QUERY).matches);
}

function rubinPhoneList() {
  return rubinPhone() && !document.getElementById('view-lsst')?.classList.contains('phone-detail');
}

function showRubinPhoneDetail() {
  if (!rubinPhone() || state.activeView !== 'lsst') return;
  if (rubinPhoneList()) {
    state.lsst.queueTop = window.scrollY;
    state.lsst.listTop = document.getElementById('lsstTableBody')?.scrollTop;
  }
  document.getElementById('view-lsst').classList.add('phone-detail');
  loadCharts();
  window.scrollTo(0, 0);
  document.getElementById('lsstInspectorPanel')?.focus({ preventScroll: true });
}

function returnRubinQueue({ focus = true } = {}) {
  const view = document.getElementById('view-lsst');
  if (!view?.classList.contains('phone-detail')) return;
  resetLsstLiveLookup();
  state.lsst.antaresAbort?.abort();
  state.lsst.probCurveAbort?.abort();
  view.classList.remove('phone-detail');
  const url = new URL(window.location.href);
  url.searchParams.delete('oid');
  url.searchParams.set('view', 'lsst');
  window.history.replaceState({}, '', url.toString());
  if (state.activeView !== 'lsst') return;
  const list = document.getElementById('lsstTableBody');
  if (list) list.scrollTop = state.lsst.listTop || 0;
  window.scrollTo(0, state.lsst.queueTop || 0);
  if (focus) (list?.querySelector('.selected') || document.getElementById('phoneRubinFilters'))?.focus({ preventScroll: true });
}

function updateRubinFilters() {
  const { domain, classFilter, freshSnOnly, oodOnly } = state.lsst;
  const count = Number(Boolean(classFilter)) + Number(Boolean(freshSnOnly)) + Number(Boolean(oodOnly));
  document.getElementById('phoneRubinFilters')?.classList?.toggle('has-filter', count > 0);
  setText('phoneFilterLabel', count ? `Filters (${count})` : 'Filters');
  document.querySelectorAll('#lsstDomainGroup [data-domain]').forEach(b =>
    b.setAttribute('aria-pressed', String((b.dataset.domain || '') === (domain || ''))));
  document.getElementById('lsstUnusual')?.setAttribute('aria-pressed', String(Boolean(oodOnly)));
}

function wireRubinPhone() {
  const view = document.getElementById('view-lsst');
  const filters = document.getElementById('phoneRubinFilters');
  filters?.addEventListener('click', () => {
    const expanded = view.classList.toggle('phone-filters-open');
    filters.setAttribute('aria-expanded', String(expanded));
    if (!expanded && document.getElementById('btnLsstClassLegend')?.getAttribute('aria-expanded') === 'true') {
      document.getElementById('btnLsstClassLegend').click();
    }
  });
  document.getElementById('phoneRubinBack')?.addEventListener('click', () => {
    if (window.history.state?.rubinObject) window.history.back();
    else returnRubinQueue();
  });
  document.getElementById('phoneRubinCurve')?.addEventListener('click', () => {
    document.getElementById('rubinLightCurve')?.scrollIntoView({ block: 'start' });
  });
  window.addEventListener('popstate', e => {
    if (state.activeView !== 'lsst') return;
    if (e.state?.rubinObject) selectLsstObject(e.state.rubinObject, { openDetail: true });
    else if (rubinPhone()) returnRubinQueue();
  });
  const input = document.getElementById('globalLookupInput');
  const placeholder = input?.placeholder;
  function adaptWidth() {
    if (input) input.placeholder = rubinPhone() ? 'ID, TNS, RA/Dec' : placeholder;
    if (state.activeView !== 'lsst' || !state.lsst.loaded) return;
    if (rubinPhoneList()) {
      state.lsst.antaresAbort?.abort();
      state.lsst.probCurveAbort?.abort();
    } else {
      loadCharts();
      if (state.lsst.currentItem) renderLsstCharts();
      else if (!state.lsst.pendingOid && state.lsst.alerts.length) selectLsstObject(state.lsst.alerts[0].dia_object_id);
    }
  }
  window.matchMedia?.(PHONE_QUERY)?.addEventListener?.('change', adaptWidth);
  adaptWidth();
}

async function selectLsstObject(oid, { throwOnError = false, openDetail = false } = {}) {
  resetLsstLiveLookup();
  const ctrl = new AbortController();
  state.lsst.selectAbort = ctrl;
  // Keep the highlighted row and its images together until both responses agree.
  state.lsst.pendingOid = oid;
  state.lsst.replayPreview = null;
  if (state.lsst.selectedOid !== oid) state.lsst.probCurveAbort?.abort();
  try {
    const [detail, lcRes] = await Promise.all([
      apiJson(rubinObjectUrl(oid), { signal: ctrl.signal }).then(row => {
        const item = solarItem(row);
        // An explicit selection can start the small preview alongside the light
        // curve and Plotly. List autoselection does not spend model time here.
        if (openDetail && !ctrl.signal.aborted && item?.dia_object_id === oid &&
            state.activeView === 'lsst' && !document.hidden && longReplay(item) &&
            !rubinDisplay(item).label) {
          const cached = state.lsst.probCurveCache?.[oid];
          if (!cached || cached.next_page != null || cached.itemUpdatedAt !== item.updated_at) {
            const request = apiJson(replayEndpoint(oid) + replayPreviewQuery(item), {signal: ctrl.signal})
              .then(part => ({part}), error => ({error}));
            state.lsst.replayPreview = {item, request};
          }
        }
        return item;
      }),
      apiJson(rubinObjectUrl(oid) + '/lightcurve', { signal: ctrl.signal }),
    ]);
    if (ctrl.signal.aborted) return;
    if (detail?.dia_object_id !== oid || (lcRes?.ss_object_id ?? lcRes?.dia_object_id) !== oid) {
      throw new Error('The returned Rubin data does not match the selected object');
    }
    markLsstSelection(oid);
    state.lsst.currentItem = detail;
    state.lsst.currentPhot = lcRes.photometry || {};
    if (state.activeView === 'lsst') {
      const u = new URL(window.location.href);
      const fromQueue = openDetail && rubinPhoneList() && u.searchParams.get('oid') !== oid;
      u.searchParams.set('view', 'lsst');
      if (fromQueue) {
        u.searchParams.delete('oid');
        window.history.replaceState({}, '', u.toString());
        u.searchParams.set('oid', oid);
        window.history.pushState({ rubinObject: oid }, '', u.toString());
      } else {
        u.searchParams.set('oid', oid);
        window.history.replaceState(window.history.state?.rubinObject ? { rubinObject: oid } : {}, '', u.toString());
      }
      if (openDetail) showRubinPhoneDetail();
    }
    renderLsstInspector(detail, lcRes.photometry || {});
  } catch (err) {
    if (ctrl.signal.aborted || err.name === 'AbortError') return;
    ctrl.abort();
    state.lsst.replayPreview = null;
    if (throwOnError) throw err;
    showToast(`Could not load Rubin object ${oid}: ${err.message}`);
  } finally {
    if (state.lsst.selectAbort === ctrl) state.lsst.pendingOid = null;
  }
}

function renderLsstCoordinates(ra, dec) {
  const available = ra != null && dec != null;
  setText('lsstInspCoords', available ? `${raToHms(ra)} ${decToDms(dec)}` : 'Coordinates unavailable');
  setText('lsstInspDegrees', available ? `(${Number(ra).toFixed(4)}°, ${Number(dec).toFixed(4)}°)` : '');
  document.getElementById('btnLsstCopyCoords').hidden = !available;
}

function renderLsstInspector(item, phot, { metadataOnly = false } = {}) {
  if (!metadataOnly) {
    document.getElementById('lsstInspectorEmpty')?.classList.add('hidden');
    document.getElementById('lsstInspectorContent')?.classList.remove('hidden');
  }

  const { cls: rawTopCls, prob: topProb, probs, cset, isV2, prior } = rubinPrediction(item);
  const { flat: isFlat, sparse, stale, label } = rubinDisplay(item, rawTopCls);
  const topCls = isFlat ? 'Flat' : rawTopCls;
  const col = LSST_CLASS_COLORS[topCls] || '#38BDF8';
  const pctStr = rubinScoreLabel(topProb);
  const summary = rubinCategorySummary(topCls, topProb, probs);

  const domainReview = rubinDomainReview(item);
  renderRubinDomain('lsstGraphDomainBadge', domainReview.scores);

  setText('lsstInspOid', item.dia_object_id);
  const photCsvEl = document.getElementById('btnLsstPhotCsv');
  if (photCsvEl) {
    photCsvEl.href = rubinObjectUrl(String(item.dia_object_id || '')) + '/photometry.csv';
  }
  const clsEl = document.getElementById('lsstInspClass');
  if (clsEl) {
    clsEl.textContent = label || summary.label;
    clsEl.style.color = col;
    clsEl.style.borderColor = `${col}44`;
    clsEl.style.background = `${col}14`;
  }

  document.getElementById('lsstInspOodBadge')?.classList.toggle('hidden', Boolean(label) || !item.is_class99_anomaly_candidate);
  const tnsEl = document.getElementById('lsstInspTnsBadge');
  if (tnsEl) {
    if (item.tns_name) {
      tnsEl.textContent = `Upstream TNS · ${item.tns_name}${item.tns_type ? ' · ' + item.tns_type : ''}`;
      tnsEl.classList.remove('hidden');
    } else {
      tnsEl.classList.add('hidden');
    }
  }

  const ra = item.ra_deg, dec = item.dec_deg;
  renderLsstCoordinates(ra, dec);

  // Plain-English Verdict Summary
  const spanDays = (item.latest_mjd != null && item.first_mjd != null) ? (Number(item.latest_mjd) - Number(item.first_mjd)) : null;
  const verdictCard = document.getElementById('lsstVerdictCard');
  const unusual = rubinUnusualNote(item);
  let verdictTone = 'verdict-neutral';
  let verdictTitle = `BinML · ${summary.label}`;
  let verdictDesc = [summary.grouped && `BinML best guess · ${topCls} (${pctStr}).`, summary.note,
    domainReview.note, rubinSetNote(cset, topCls), unusual].filter(Boolean).join(' ');

  const flagged = phot?.mjd?.length === 0 && phot.flagged?.mjd?.length;
  if (rawTopCls === SOLAR) {
    verdictTitle = `${SOLAR} · ${item.name}`;
    verdictDesc = 'Rubin recognised this moving object. BinML does not classify it. The position is that of the newest detection.';
  } else if (isFlat) {
    verdictTone = 'verdict-neutral';
    verdictTitle = flagged ? 'Flat · no usable measurement' : 'Flat · awaiting more data';
    verdictDesc = flagged
      ? `Rubin marked every measurement of this object as saturated, trailed or off the image (${flagged}). They are shown, but no model uses them.`
      : sparse
      ? `${item.n_valid_obs} measurement${item.n_valid_obs === 1 ? '' : 's'} in the model input. The dashboard waits for at least four before showing a class.`
      : 'The model withheld a classification. The source may still be variable.';
  } else if (stale) {
    verdictTone = 'verdict-neutral';
    verdictTitle = 'New observations · earlier score withheld';
    verdictDesc = 'The latest measurements arrived after the last classification.';
  } else if (domainReview.note || unusual || (cset && !cset.includes(topCls))) {
    verdictTone = unusual ? 'verdict-unusual' : 'verdict-ambiguous';
    verdictTitle = `Review · ${summary.label}`;
  } else if (cset) {
    verdictTone = cset.length > 1 ? 'verdict-ambiguous' : 'verdict-confident';
  }
  // Preserve the model prediction separately from a catalog subtype it cannot output.
  if (!label && item.tns_type === 'SLSN-II' && !Object.hasOwn(probs, 'SLSN-II')) {
    verdictTone = 'verdict-ambiguous';
    verdictTitle = 'TNS classification · SLSN-II';
    verdictDesc = `This subtype is outside the model’s classes. BinML · ${summary.label}. ${verdictDesc}`;
  }
  if (verdictCard) verdictCard.className = `verdict-card ${verdictTone}`;
  setText('lsstVerdictHeadline', verdictTitle);
  setText('lsstVerdictDetail', verdictDesc);
  renderRubinOpinion(item, rawTopCls);

  // A display deferral has no class probability. Do not invent a Flat score.
  for (const id of ['lsstPredictionSection', 'lsstProbCurveSection']) {
    document.getElementById(id)?.classList.toggle('hidden', Boolean(label));
  }
  if (label) state.lsst.probCurveAbort?.abort();
  const sortedAll = label ? [] : Object.entries(probs).sort((a, b) => Number(b[1]) - Number(a[1]));
  const visibleProbs = state.lsst.showAllProbs ? sortedAll : sortedAll.slice(0, 4);
  const toggleBtn = document.getElementById('btnLsstToggleAllProbs');
  if (toggleBtn) {
    toggleBtn.classList.toggle('hidden', Boolean(label));
    if (!label) toggleBtn.textContent = state.lsst.showAllProbs ? 'Show top 4' : `Show all ${sortedAll.length}`;
  }
  const barsEl = document.getElementById('lsstInspProbBars');
  if (barsEl) {
    barsEl.innerHTML = visibleProbs.map(([name, val]) => {
      const pct = Math.max(0, Math.min(100, Number(val) * 100));
      const c = LSST_CLASS_COLORS[name] || '#38BDF8';
      return `
        <div class="pbar-row">
          <div class="pbar-top">
            <span style="color:${Number(val) > 0.15 ? 'var(--text-bright)' : 'var(--text-dim)'}">${esc(name)}</span>
            <strong class="mono" style="color:${c}">${esc(rubinScoreLabel(Number(val)))}</strong>
          </div>
          <div class="pbar-track"><div class="pbar-fill" style="width:${pct.toFixed(1)}%;background:${c}"></div></div>
        </div>`;
    }).join('');
  }

  // Metadata & Diagnostics inside collapsible drawer
  const chips = [];
  chips.push(item.hostgal_photoz != null
    ? `<span class="meta-chip mono">Photo-z ${Number(item.hostgal_photoz).toFixed(3)}${item.hostgal_photoz_err != null ? ' ± ' + Number(item.hostgal_photoz_err).toFixed(3) : ''}</span>`
    : '<span class="meta-chip mono">Photo-z: none</span>');
  chips.push(`<span class="meta-chip mono">${esc(rubinQueueCount(item, "n_alerts"))} · ${item.n_forced_sources ?? 0} forced · ${esc(rubinQueueCount(item, "n_obs"))}</span>`);
  if (item.simbad_otype) chips.push(`<span class="meta-chip">SIMBAD: ${esc(item.simbad_otype)}</span>`);
  if (item.vsx_type) chips.push(`<span class="meta-chip">VSX: ${esc(item.vsx_type)}</span>`);
  if (item.gaia_name) chips.push('<span class="meta-chip mono">Gaia counterpart</span>');
  if (item.fink_tag) chips.push(`<span class="meta-chip mono">Tag: ${esc(item.fink_tag)}</span>`);
  const metaEl = document.getElementById('lsstInspMetaChips');
  if (metaEl) metaEl.innerHTML = chips.join('');

  // A moving object has no counterpart in catalogs of fixed positions.
  const solar = rawTopCls === SOLAR;
  for (const id of ['lsstXmatchGrid', 'lsstLocalTns', 'btnLsstRunXmatch']) document.getElementById(id)?.classList?.toggle('hidden', solar);
  if (solar) setText('lsstXmatchSummary', 'Not searched for a moving object');
  if (!metadataOnly && !solar) renderLsstKnownCatalogs(item);
  if (!solar) renderLsstLocalTns(item);

  const finkBtn = document.getElementById('lsstBtnFinkPortal');
  const portalTxt = document.getElementById('lsstBtnPortalText');
  const antMatch = String(item.fink_main_label || '').startsWith('ANTARES:')
    ? String(item.fink_main_label).slice(8)
    : (item.antares_locus_id || '');
  if (finkBtn && !metadataOnly) {
    if (antMatch) {
      finkBtn.href = `https://antares.noirlab.edu/loci/${encodeURIComponent(antMatch)}`;
    } else if (ra != null && dec != null) {
      finkBtn.href = `https://antares.noirlab.edu/loci?cone=${Number(ra).toFixed(5)},${Number(dec).toFixed(5)},5`;
    } else {
      finkBtn.href = 'https://antares.noirlab.edu/loci';
    }
    if (portalTxt) portalTxt.textContent = 'ANTARES';
  }
  setText('lsstInspPriorLabel', label || [item.model_stage, prior].filter(Boolean).join(' · '));

  const csetChips = cset?.length
    ? cset.map((c) => `<span class="conformal-chip">${esc(c)}</span>`).join('')
    : `<span class="muted">${cset ? 'No class met its cutoff' : 'Unavailable'}</span>`;
  const scGroups = isV2
    ? {
        'SN-like': ['SNIa', 'SNIa-91bg', 'SNIax', 'SNIbc', 'SNII'],
        Fast: ['KN', 'M-dwarf', 'Dwarf-Nova', 'uLens-Single', 'uLens-Binary'],
        Long: ['SLSN-I', 'TDE', 'ILOT', 'CART', 'PISN'],
        Periodic: ['Cepheid', 'RRL', 'Delta-Scuti', 'EB'],
        AGN: ['AGN'],
      }
    : {
        Supernova: ['SNIa', 'SNIa-91bg', 'SNIax', 'SNIbc', 'SNII', 'SLSN-I'],
        Exotic: ['TDE', 'KN'],
        AGN: ['AGN'],
        Galactic: ['muLens-Single', 'M-dwarf', 'EB', 'RRL', 'Mira'],
      };
  const sc = {};
  for (const [grp, members] of Object.entries(scGroups)) {
    sc[grp] = members.reduce((acc, m) => acc + Number(probs[m] || 0), 0);
  }
  const scStr = Object.entries(sc).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${rubinScoreLabel(Math.min(v, 1), 0)}`).join(' · ');

  let cadenceNote = '';
  if (spanDays !== null && spanDays < 14.0) {
    cadenceNote = `<div class="lsst-cadence-note">The observations span <b>${spanDays.toFixed(1)} days</b>. Short coverage can increase the distance from the calibration sample.</div>`;
  }
  // Use the saved flags. Rounded distances and the currently loaded model can differ from scoring time.
  const limits = state.lsst.status?.model?.ens_maha_thresholds;
  const cutoffs = Array.isArray(limits) && limits.length === 2 && limits.every(Number.isFinite)
    ? ` · current 95th / 99th cutoffs ${limits[0].toFixed(3)} / ${limits[1].toFixed(3)}` : '';
  const flag = item.is_ood_99 ? ' · above 99th' : item.is_ood_95 ? ' · above 95th' : '';
  const maha = Number.isFinite(item.mahalanobis_norm_score) ? item.mahalanobis_norm_score.toFixed(3) : '—';
  const jsd = Number.isFinite(item.epistemic_jsd) ? item.epistemic_jsd.toFixed(4) : '—';
  const altLbl = isV2 ? 'Rubin-Sky vs Balanced' : 'Rubin-Sky vs PLAsTiCC';
  const grouped = rubinDomainText(domainReview.scores);
  const diagEl = document.getElementById('lsstInspDiagnostics');
  if (diagEl) {
    diagEl.innerHTML = label ? '' : `
      <div>
        <div class="muted" style="margin-bottom:6px">Nominal 95% prediction set · 95% is a calibration target across examples. Each class has its own cutoff.</div>
        <div class="conformal-chips">${csetChips}</div>
      </div>
      ${grouped ? '<div class="lsst-diag-row"><span class="muted">Combined class scores</span><span class="mono">' + esc(grouped) + '</span></div>' : ''}
      <div class="lsst-diag-row"><span class="muted">${isV2 ? '5-Way ELAsTiCC hierarchy' : 'Superclass breakdown'}</span><span class="mono" style="color:var(--text-bright)">${esc(scStr || '—')}</span></div>
      <div class="lsst-diag-row"><span class="muted">Base Mahalanobis distance${cutoffs}</span><strong class="mono" style="color:${item.is_ood_99 ? 'var(--c-ood)' : (item.is_ood_95 ? 'var(--c-warn)' : 'var(--text-bright)')}">${maha}${flag}</strong></div>
      <div class="lsst-diag-row"><span class="muted">Base ensemble disagreement (JSD)</span><strong class="mono" style="color:var(--text-bright)">${jsd}</strong></div>
      <div class="lsst-diag-row"><span class="muted">${altLbl}</span><span class="mono" style="color:var(--text)">${esc(item.top_class)} (${esc(rubinScoreLabel(item.top_prob))}) vs ${esc(item.top_class_plasticc)} (${esc(rubinScoreLabel(item.top_prob_plasticc))})</span></div>
      ${cadenceNote}
    `;
  }

  if (metadataOnly) return;
  renderLsstCutout(item);
  renderLsstCharts();
}

// A light-curve unit, range or error-bar change does not affect the replay.
function renderLsstCharts() {
  if (plotsLoading || rubinPhoneList() || state.activeView !== 'lsst' || !state.lsst.currentItem) return;
  renderLsstActiveGraph();
  renderLsstProbCurve(state.lsst.currentItem);
}

const LSST_STAMPS = { science: 'Science', template: 'Template', difference: 'Difference' };

function lsstSourceId(value) {
  // Rubin IDs can be much larger than JavaScript's exact integer range.
  if (typeof value !== 'string' && !Number.isSafeInteger(value)) return '';
  return /^[1-9]\d{0,29}$/.test(String(value)) ? String(value) : '';
}

function clearLsstImage(img, message) {
  const link = img.parentElement;
  link.removeAttribute('href');
  link.removeAttribute('title');
  img.classList.add('hidden');
  if (img.src.startsWith('blob:')) URL.revokeObjectURL(img.src);
  img.removeAttribute('src');
  const fb = link.querySelector('.obs-cutout-fallback');
  fb.textContent = message;
  fb.classList.remove('hidden');
  link.querySelector('.obs-reticle')?.classList.add('hidden');
}

function showLsstImage(img, href, title) {
  const link = img.parentElement;
  img.alt = title;
  img.classList.remove('hidden');
  link.href = href;
  link.title = title;
  link.querySelector('.obs-cutout-fallback').classList.add('hidden');
  link.querySelector('.obs-reticle')?.classList.remove('hidden');
}

async function loadLsstStamp(img, kind, oid, signal, point = null, preview = null) {
  // Pin the upper viewer to the same visit when changing image type.
  // A clicked light-curve point has its own independent, mandatory source ID.
  const expected = point || preview?.visit;
  const id = expected && lsstSourceId(expected.dsid);
  clearLsstImage(img, 'Loading…');
  // Only the object preview may use the latest source. A historical request
  // without a verified ID must never silently switch observations.
  if ((typeof oid === 'number' && !Number.isSafeInteger(oid)) || (expected && !id)) {
    clearLsstImage(img, 'No verified ID');
    return;
  }
  const path = `${rubinObjectUrl(oid)}/cutout?kind=${kind}`;
  const exact = source => `${path}&dia_source_id=${source}`;
  const label = LSST_STAMPS[kind];
  try {
    const res = await fetch(id ? exact(id) : path, { signal, cache: id ? 'default' : 'no-store' });
    if (signal.aborted) return;
    if (point && res.status === 404) {
      clearLsstImage(img, 'Unavailable');
      return 'missing';
    }
    if (res.status === 502) {
      clearLsstImage(img, 'Image request failed · retry later');
      if (!point) setText('lsstCutoutCaption', `Latest ${label} unavailable`);
      return;
    }
    if (!res.ok || !res.headers.get('Content-Type')?.startsWith('image/png')) throw Error();
    const source = lsstSourceId(res.headers.get('X-DiaSourceId'));
    const band = (res.headers.get('X-Band') || '').toLowerCase();
    const mjd = Number(res.headers.get('X-Mjd-Tai'));
    if (res.headers.get('X-Cutout-Kind') !== kind ||
        !source || !/^[ugrizy]$/.test(band) || !Number.isFinite(mjd) || mjd <= 0 ||
        (expected && (id !== source || band !== expected.band || !Number.isFinite(expected.mjd) ||
          Math.abs(mjd - expected.mjd) > 0.1 / 86400))) {
      throw Error();
    }
    const blob = await res.blob();
    if (signal.aborted) return;
    img.src = URL.createObjectURL(blob);
    await img.decode();
    if (signal.aborted) return;
    showLsstImage(img, exact(source), `Open Rubin ${label} image`);
    if (!point) {
      if (preview) preview.visit = { dsid: source, band, mjd };
      setText('lsstCutoutCaption', `Latest ${label} · ${band} band\nMJD ${mjd.toFixed(6)} TAI`);
    }
    return 'shown';
  } catch {
    if (signal.aborted) return;
    clearLsstImage(img, 'Unavailable');
    if (!point) setText('lsstCutoutCaption', `Latest ${label} unavailable`);
  }
}

async function renderLsstCutout(item) {
  const img = document.getElementById('lsstCutoutImg');
  if (!img || !item) return;
  state.lsst.previewAbort?.abort();
  const ctrl = new AbortController();
  state.lsst.previewAbort = ctrl;
  const mode = state.lsst.cutoutMode || 'sky';
  document.querySelectorAll('#lsstCutoutModeTabs .obs-mini-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.cutoutMode === mode);
    b.setAttribute('aria-pressed', String(b.dataset.cutoutMode === mode));
  });
  img.classList.toggle('pixelated-stamp', mode !== 'sky');
  if (mode !== 'sky') {
    setText('lsstCutoutCaption', `Latest ${LSST_STAMPS[mode]}`);
    const key = [item.dia_object_id, item.latest_mjd, item.updated_at].join('/');
    if (state.lsst.previewVisit?.key !== key) state.lsst.previewVisit = { key };
    return loadLsstStamp(img, mode, item.dia_object_id, ctrl.signal, null, state.lsst.previewVisit);
  }
  state.lsst.previewVisit = null;
  clearLsstImage(img, 'Loading…');
  const ra = Number(item.ra_deg);
  const dec = Number(item.dec_deg);
  if (item.ra_deg == null || item.dec_deg == null || !Number.isFinite(ra) || !Number.isFinite(dec)) {
    clearLsstImage(img, 'No coordinates');
    setText('lsstCutoutCaption', 'Sky unavailable');
    return;
  }
  const raS = ra.toFixed(6);
  const decS = dec.toFixed(6);
  const viewer = `https://www.legacysurvey.org/viewer?ra=${raS}&dec=${decS}&layer=ls-dr10&zoom=15`;
  const sources = [
    ['DESI DR10', `https://www.legacysurvey.org/viewer/jpeg-cutout?ra=${raS}&dec=${decS}&size=220&layer=ls-dr10&pixscale=0.262`],
    ['HiPS DR10', `https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS/P/DESI-Legacy-Surveys/DR10/color&width=220&height=220&fov=0.015&projection=TAN&coordsys=icrs&ra=${raS}&dec=${decS}&format=jpg`],
    ['DSS2 Color', `https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS/P/DSS2/color&width=220&height=220&fov=0.02&projection=TAN&coordsys=icrs&ra=${raS}&dec=${decS}&format=jpg`],
  ];
  for (const [label, url] of sources) {
    if (ctrl.signal.aborted) return;
    setText('lsstCutoutCaption', label);
    img.src = url;
    try { await img.decode(); } catch { continue; }
    if (!ctrl.signal.aborted) showLsstImage(img, label === 'DESI DR10' ? viewer : url, `${label} sky image`);
    return;
  }
  if (!ctrl.signal.aborted) {
    clearLsstImage(img, 'Sky unavailable');
    setText('lsstCutoutCaption', 'Sky unavailable');
  }
}

function renderLsstKnownCatalogs(item) {
  const grid = document.getElementById('lsstXmatchGrid');
  if (!grid || !item) return;
  const oid = String(item.dia_object_id || '');
  state.lsst.xmatchCache = state.lsst.xmatchCache || {};
  const cached = state.lsst.xmatchCache[oid];
  if (cached && cached.itemUpdatedAt === item.updated_at && (item.latest_mjd == null || (cached.enriched_mjd != null &&
      Number(cached.enriched_mjd) >= Number(item.latest_mjd) - 1e-4)) &&
      !(item.model_stage === 'v9.1' && !cached.v91_physics_refined)) {
    renderLsstXmatchCards(cached);
    return;
  }
  delete state.lsst.xmatchCache[oid];
  const cards = [];
  if (item.tns_name) {
    cards.push(`
      <div class="lsst-xm-card matched">
        <div class="lsst-xm-top"><span class="lsst-xm-cat">Upstream TNS</span><span class="lsst-xm-sep mono">Stored</span></div>
        <div class="lsst-xm-name mono">${esc(item.tns_name)}</div>
        <div class="lsst-xm-sub">${esc(item.tns_type || 'Unclassified AT report')}</div>
      </div>`);
  }
  if (item.vsx_type) {
    cards.push(`
      <div class="lsst-xm-card matched">
        <div class="lsst-xm-top"><span class="lsst-xm-cat">AAVSO VSX</span><span class="lsst-xm-sep mono">Known</span></div>
        <div class="lsst-xm-name">${esc(item.vsx_type)}</div>
        <div class="lsst-xm-sub">Cataloged variable star</div>
      </div>`);
  }
  if (item.simbad_otype) {
    cards.push(`
      <div class="lsst-xm-card matched">
        <div class="lsst-xm-top"><span class="lsst-xm-cat">SIMBAD</span><span class="lsst-xm-sep mono">Known</span></div>
        <div class="lsst-xm-name">${esc(item.simbad_otype)}</div>
        <div class="lsst-xm-sub">Astronomical database match</div>
      </div>`);
  }
  if (item.gaia_name) {
    cards.push(`
      <div class="lsst-xm-card matched">
        <div class="lsst-xm-top"><span class="lsst-xm-cat">Gaia DR3</span><span class="lsst-xm-sep mono">Known</span></div>
        <div class="lsst-xm-name mono">${esc(item.gaia_name)}</div>
        <div class="lsst-xm-sub">Astrometric counterpart</div>
      </div>`);
  }
  const isPersistedV9 = Boolean(
    item.model_stage &&
    item.model_stage === 'v9.1' &&
    item.enriched_mjd != null &&
    (item.latest_mjd == null || Number(item.enriched_mjd) >= Number(item.latest_mjd) - 1e-4)
  );
  setText(
    'lsstXmatchSummary',
    isPersistedV9
      ? `${item.model_stage} scored · loading cached catalog cross-match…`
      : (cards.length ? `${cards.length} known catalog match${cards.length === 1 ? '' : 'es'} · running v9.1 multimodal physics & live cross-match…` : 'Running BinML v9.1 multimodal physics & live catalog cross-match…'),
  );
  grid.innerHTML = cards.length
    ? cards.join('')
    : (isPersistedV9
        ? `<div class="muted" style="font-size:12px">Persisted <strong>BinML ${esc(item.model_stage)}</strong> classification active — loading cross-match details…</div>`
        : '<div class="muted" style="font-size:12px">Running <strong>BinML v9.1</strong> multimodal physics + live SIMBAD / AAVSO VSX / Gaia DR3 / ANTARES cross-match…</div>');

  // Auto-run v9.1 multimodal physics + catalog cross-match (or fetch persisted SQLite bundle in <1ms)
  if (state.lsst.autoXmatchTimer) clearTimeout(state.lsst.autoXmatchTimer);
  if (oid && /^\d{6,24}$/.test(oid)) {
    state.lsst.autoXmatchTimer = setTimeout(() => {
      if (state.activeView === 'lsst' && state.lsst.selectedOid === oid && !(state.lsst.xmatchCache || {})[oid]) {
        runLsstXmatch({ silent: true });
      }
    }, isPersistedV9 ? 120 : 450);
  }
}

function renderLsstXmatchCards(data) {
  const grid = document.getElementById('lsstXmatchGrid');
  if (!grid || !data) return;
  const cards = [];
  const matches = data.matches || [];
  for (const m of matches) {
    const cat = String(m.catalog || '').replace('GAIA_DR3', 'Gaia DR3');
    const mirror = m.provider === 'VizieR VSX' || m.provider === 'SIMBAD Harvard';
    const origin = [
      m.provider && `via ${m.provider}${mirror ? ' mirror' : ''}`,
      m.archive_version && `archive ${m.archive_version}`,
    ].filter(Boolean).join(' · ');
    const sourceNote = origin ? `<div class="lsst-xm-sub">${esc(origin)}</div>` : '';
    const retryNote = m.post_score ? '<div class="lsst-xm-sub">Checked after scoring · Score unchanged</div>' : '';
    const sep = m.sep_arcsec != null ? `${Number(m.sep_arcsec).toFixed(2)}″` : '';
    if (m.matched) {
      const subParts = [];
      if (m.otype) subParts.push(m.otype);
      if (m.period_days != null) subParts.push(`P=${Number(m.period_days).toFixed(3)}d`);
      if (m.mag_g != null) subParts.push(`G=${Number(m.mag_g).toFixed(2)}`);
      if (m.parallax_mas != null) subParts.push(`π=${Number(m.parallax_mas).toFixed(2)} mas`);
      cards.push(`
        <div class="lsst-xm-card matched">
          <div class="lsst-xm-top"><span class="lsst-xm-cat">${esc(cat)}</span><span class="lsst-xm-sep mono">${esc(sep)}</span></div>
          <div class="lsst-xm-name">${esc(m.match_name || m.otype || 'Matched')}</div>
          <div class="lsst-xm-sub">${esc(subParts.join(' · ') || 'Catalog counterpart')}</div>
          ${sourceNote}
          ${retryNote}
        </div>`);
    } else {
      cards.push(`
        <div class="lsst-xm-card">
          <div class="lsst-xm-top"><span class="lsst-xm-cat">${esc(cat)}</span><span class="lsst-xm-sep mono">${m.status === 'error' ? 'Unavailable' : 'No match'}</span></div>
          <div class="lsst-xm-sub">${m.status === 'error' ? 'Upstream catalog unavailable' : 'No source within cone radius'}</div>
          ${sourceNote}
          ${retryNote}
        </div>`);
    }
  }
  // A mirror and the same catalog in ANTARES represent one catalog hit.
  const folded = new Set(matches.filter(m => m.matched).map(m =>
    m.catalog === 'GAIA_DR3' ? 'gaia_dr3_gaia_source' : String(m.catalog).toLowerCase()));
  const antCats = (data.antares_catalogs || []).filter(ac => !folded.has(String(ac.catalog).toLowerCase()));
  for (const ac of antCats) {
    const label = ac.catalog === 'tns_public_objects' ? 'TNS via ANTARES' : String(ac.catalog || '').replace(/_/g, ' ');
    const sep = ac.sep_arcsec != null ? `${Number(ac.sep_arcsec).toFixed(2)}″` : '';
    const extraParts = [];
    if (ac.otype) extraParts.push(ac.otype);
    if (ac.extra?.discovery_date) extraParts.push(`disc ${ac.extra.discovery_date}`);
    if (ac.extra?.redshift != null) extraParts.push(`z=${ac.extra.redshift}`);
    if (ac.extra?.photo_z != null) extraParts.push(`z_phot=${Number(ac.extra.photo_z).toFixed(3)}`);
    cards.push(`
      <div class="lsst-xm-card matched">
        <div class="lsst-xm-top"><span class="lsst-xm-cat">${esc(label)}</span><span class="lsst-xm-sep mono">${esc(sep)}</span></div>
        <div class="lsst-xm-name">${esc(ac.match_name || ac.catalog)}</div>
        <div class="lsst-xm-sub">${esc(extraParts.join(' · ') || 'ANTARES catalog match')}</div>
      </div>`);
  }
  const nHit = matches.filter((m) => m.matched).length + antCats.length;
  setText('lsstXmatchSummary', nHit > 0 ? `${data.summary || 'Matched'} · ${nHit} catalog hit${nHit === 1 ? '' : 's'}` :
    matches.some(m => m.status === 'error') ? 'Catalog lookup incomplete' : 'No catalog match within search cone');

  const withheld = rubinDisplay(state.lsst.currentItem || {}).label;
  const review = withheld ? null : data.catalog_review;
  if (review?.catalog === 'VSX' && ['RRL', 'EB'].includes(review.catalog_class)) {
    const type = review.catalog_class === 'RRL' ? 'an RR Lyrae star' : 'an eclipsing binary';
    const distance = Number(review.sep_arcsec).toFixed(3);
    const confidence = rubinScoreLabel(review.model_prob);
    cards.unshift(`
      <div class="lsst-xm-card" role="note" style="grid-column:1 / -1;border-color:var(--c-warn)">
        <div class="lsst-xm-cat" style="color:var(--c-warn)">Review suggested</div>
        <div class="lsst-xm-name">BinML sky prior · ${esc(review.model_class)} (${esc(confidence)})</div>
        <div class="lsst-xm-sub">VSX lists ${type} (${esc(review.catalog_type)}) ${distance}″ away.
          Check whether it is the same source. The model score is unchanged.</div>
      </div>`);
  }

  const mm = data.v91_physics_refined || data.v5_cutout_refined || data.v32_refined;
  if (mm && mm.top_class && !withheld) {
    const pct = mm.top_prob != null ? rubinScoreLabel(Number(mm.top_prob)) : '';
    const mods = Array.isArray(mm.modalities_used) && mm.modalities_used.length
      ? mm.modalities_used
      : (() => {
          const arr = ['LC'];
          const catsUsed = mm.catalogs_used || data.v32_refined?.catalogs_used || [];
          for (const c of catsUsed) arr.push(c);
          if (mm === data.v5_cutout_refined) arr.push('3-ch Cutout');
          return arr;
        })();
    const cset = rubinSetNote(mm.conformal_set_95, mm.top_class);
    const diagParts = [];
    const pInfo = data.v91_physics_refined?.physics;
    if (pInfo) {
      if (pInfo.i_minus_w1 != null) diagParts.push(`i−W1 ${Number(pInfo.i_minus_w1).toFixed(2)}`);
      else if (pInfo.r_minus_w1 != null) diagParts.push(`r−W1 ${Number(pInfo.r_minus_w1).toFixed(2)}`);
      if (pInfo.host_g_minus_r != null) diagParts.push(`host g−r ${Number(pInfo.host_g_minus_r).toFixed(2)}`);
      if (pInfo.dr8_zphot != null) diagParts.push(`z_phot ${Number(pInfo.dr8_zphot).toFixed(3)}`);
      if (pInfo.tpl_peak_offset_px != null) diagParts.push(`offset ${Number(pInfo.tpl_peak_offset_px).toFixed(1)} px`);
      if (pInfo.psf_size_ratio != null) diagParts.push(`PSF ${Number(pInfo.psf_size_ratio).toFixed(2)}×`);
      if (pInfo.gal_b_deg != null) diagParts.push(`|b| ${Number(pInfo.gal_b_deg).toFixed(0)}°`);
    } else if (data.v5_cutout_refined?.morphology) {
      const mInfo = data.v5_cutout_refined.morphology;
      if (mInfo.tpl_peak_offset_px != null) diagParts.push(`host offset ${Number(mInfo.tpl_peak_offset_px).toFixed(1)} px`);
      if (mInfo.tpl_concentration != null) diagParts.push(`conc ${Number(mInfo.tpl_concentration).toFixed(2)}`);
      if (mInfo.diff_dipole_ratio != null) diagParts.push(`dipole ${Number(mInfo.diff_dipole_ratio).toFixed(2)}`);
    }
    const subLine = [cset, diagParts.join(' · ')].filter(Boolean).join(' · ');
    const usedStamp = mm === data.v5_cutout_refined ||
      (mm === data.v91_physics_refined && mods.includes('Cutout'));
    const source = usedStamp && lsstSourceId(mm.dia_source_id);
    const stamp = [];
    if (source) {
      const meta = mm.stamp_meta || {};
      stamp.push('Model input · highest |SNR| cutout', `diaSourceId ${source}`);
      if (/^[ugrizy]$/.test(meta.band)) stamp.push(`${meta.band} band`);
      if (Number.isFinite(meta.mjd_tai)) stamp.push(`MJD TAI ${meta.mjd_tai.toFixed(6)}`);
      if (Number.isFinite(meta.psf_flux_njy)) stamp.push(`PSF flux ${meta.psf_flux_njy.toFixed(2)} nJy`);
    }
    const badgeTitle = data.v91_physics_refined
      ? 'BinML v9.1 Multimodal Physics'
      : (data.v5_cutout_refined ? 'BinML v5 Multimodal Refined' : 'BinML v3.2 Catalog Refined');
    cards.unshift(`
      <div class="lsst-xm-card matched" style="grid-column:1 / -1;border-color:rgba(56,189,248,0.50)">
        <div class="lsst-xm-top">
          <span class="lsst-xm-cat">${esc(badgeTitle)}</span>
          <span class="lsst-xm-sep mono">${esc(mods.join(' + '))}</span>
        </div>
        <div class="lsst-xm-name">Rubin sky prior · ${esc(mm.top_class)} <span class="mono" style="opacity:.85">${esc(pct)}</span></div>
        <div class="lsst-xm-sub">${esc(subLine || 'Multimodal physics refinement')}</div>
        ${source ? `<div class="lsst-xm-sub" style="overflow-wrap:anywhere">${esc(stamp.join(' · '))}. The selected and latest images may show other observations.</div>` : (mm === data.v91_physics_refined && !mods.includes('Cutout') ? '<div class="lsst-xm-sub">This prediction used no image features.</div>' : '')}
      </div>`);
  }
  grid.innerHTML = cards.join('');
}

async function runLsstXmatch({ silent = false } = {}) {
  const item = state.lsst.currentItem;
  if (!item?.dia_object_id) return;
  const oid = String(item.dia_object_id);
  if (state.lsst.xmatchInFlight === oid) return;
  state.lsst.xmatchInFlight = oid;
  const btn = document.getElementById('btnLsstRunXmatch');
  const grid = document.getElementById('lsstXmatchGrid');
  if (btn) { btn.disabled = true; btn.textContent = 'Querying…'; }
  if (!silent && grid) grid.innerHTML = '<div class="muted" style="font-size:12px">Querying BinML v9.1 physics + SIMBAD, AAVSO VSX, Gaia DR3, and ANTARES catalogs…</div>';
  try {
    const res = await apiJson(`/api/v1/lsst/alerts/${encodeURIComponent(oid)}/xmatch${silent ? '' : '?refresh=true'}`, { method: 'POST' });
    state.lsst.xmatchCache = state.lsst.xmatchCache || {};
    if (state.lsst.selectedOid !== oid || state.lsst.currentItem?.latest_mjd !== item.latest_mjd ||
        state.lsst.currentItem?.updated_at !== item.updated_at) return;
    state.lsst.xmatchCache[oid] = { ...res, itemUpdatedAt: item.updated_at };
    if (state.lsst.selectedOid === oid) renderLsstXmatchCards(res);
  } catch (err) {
    if (!silent && grid) grid.innerHTML = `<div class="muted" style="font-size:12px">Cross-match failed: ${esc(err.message)}</div>`;
  } finally {
    if (state.lsst.xmatchInFlight === oid) state.lsst.xmatchInFlight = null;
    if (btn) { btn.disabled = false; btn.textContent = 'Cross-Match'; }
  }
}

const EPOCH_STAMPS = { science: 'lsstEpochImgSci', template: 'lsstEpochImgTmp', difference: 'lsstEpochImgDiff' };

function resetLsstEpochCutout({ keepSelection = false } = {}) {
  state.lsst.epochAbort?.abort();
  if (!keepSelection) state.lsst.selectedEpoch = null;
  for (const imgId of Object.values(EPOCH_STAMPS)) {
    const img = document.getElementById(imgId);
    if (img) clearLsstImage(img, 'Unavailable');
  }
  state.lsst.selectedEpochIdx = -1;
  document.getElementById('lsstEpochCutoutStrip')?.classList.add('hidden');
  const hint = document.getElementById('lsstEpochCutoutHint');
  if (hint) {
    const hasEpochs = (state.lsst.epochPoints || []).some((pt) => pt.dsid);
    hint.classList.toggle('hidden', !hasEpochs);
  }
}

async function showEpochImages(oid, pt, signal) {
  const row = document.getElementById('lsstEpochImages');
  const status = document.getElementById('lsstEpochImageStatus');
  if (!row || !status) return;
  const images = Object.entries(EPOCH_STAMPS).map(([kind, id]) => [kind, document.getElementById(id)]);
  const hasId = !!lsstSourceId(pt.dsid);
  row.classList.toggle('hidden', !hasId);
  status.classList.toggle('hidden', hasId);
  if (!hasId) {
    for (const [, img] of images) clearLsstImage(img, '');
    status.textContent = 'Images unavailable for this detection (no source ID).';
    return;
  }
  const results = await Promise.all(images.map(([kind, img]) =>
    loadLsstStamp(img, kind, oid, signal, pt)));
  if (signal.aborted || results.includes('shown')) return;
  row.classList.add('hidden');
  status.textContent = results.every(result => result === 'missing')
    ? 'No verified images for this detection.'
    : 'Images could not be verified. Try again later.';
  status.classList.remove('hidden');
}

function renderLsstEpochCutout(epochIdx, { reuseStamps = false } = {}) {
  const pts = state.lsst.epochPoints || [];
  const item = state.lsst.currentItem;
  const strip = document.getElementById('lsstEpochCutoutStrip');
  const hint = document.getElementById('lsstEpochCutoutHint');
  if (!item || !strip || !pts.length || epochIdx < 0 || epochIdx >= pts.length) {
    resetLsstEpochCutout();
    return;
  }
  state.lsst.selectedEpochIdx = epochIdx;
  const pt = pts[epochIdx];
  const oid = item.dia_object_id;
  state.lsst.selectedEpoch = pt.dsid ? { oid, dsid: pt.dsid, band: pt.band, mjd: pt.mjd } : null;
  strip.classList.remove('hidden');
  hint?.classList.add('hidden');

  const bandEl = document.getElementById('lsstEpochBand');
  if (bandEl) {
    bandEl.textContent = pt.band || '—';
    bandEl.style.background = LSST_BAND_COLORS[pt.band] || '#38BDF8';
  }
  setText('lsstEpochMjd', `MJD ${pt.mjd.toFixed(6)}`);
  setText('lsstEpochDate', `${pt.taiDate} TAI`);
  const magTxt = Number.isFinite(pt.mag)
    ? `AB mag of |ΔF| ${pt.mag.toFixed(3)}${Number.isFinite(pt.err) && pt.err > 0 ? ` ± ${pt.err.toFixed(3)}` : ''}`
    : 'Detection';
  const fluxText = Number.isFinite(pt.flux) ? ' · ' + pt.flux.toFixed(2) +
    (pt.fluxErr > 0 ? ' ± ' + pt.fluxErr.toFixed(2) : '') + ' nJy' : '';
  setText('lsstEpochMag', magTxt + fluxText + (pt.negative ? ' · Fainter than reference' : ''));
  setText('lsstEpochSourceId', pt.dsid ? `diaSourceId ${pt.dsid}` : '');
  setText('lsstEpochCounter', `${epochIdx + 1} / ${pts.length}`);

  const prevBtn = document.getElementById('btnLsstEpochPrev');
  const nextBtn = document.getElementById('btnLsstEpochNext');
  if (prevBtn) prevBtn.disabled = epochIdx <= 0;
  if (nextBtn) nextBtn.disabled = epochIdx >= pts.length - 1;

  if (!reuseStamps) {
    state.lsst.epochAbort?.abort();
    const ctrl = new AbortController();
    state.lsst.epochAbort = ctrl;
    showEpochImages(oid, pt, ctrl.signal);
  }

  // Draw crisp vertical epoch cursor line on the ANTARES Plotly chart (without re-fetching!)
  const plotEl = document.getElementById('lsstLcPlot');
  if (plotEl && window.Plotly && plotEl.layout) {
    const baseShapes = (plotEl.layout.shapes || []).filter((sh) => !sh._isEpochCursor);
    baseShapes.push({
      type: 'line', xref: 'x', yref: 'paper',
      x0: pt.mjd, x1: pt.mjd, y0: 0, y1: 1,
      line: { color: '#38BDF8', width: 1.5, dash: 'dash' },
      _isEpochCursor: true,
    });
    Plotly.relayout(plotEl, { shapes: baseShapes });
  }
}

function renderLsstActiveGraph(opts = {}) {
  renderLsstAntaresGraph(state.lsst.currentItem, opts);
}

// Order independent sources by their UTC instants, never by a presumed discovery sequence.
function rubinTimeline(ms = {}, report) {
  const steps = [];
  const add = (kind, title, utc, details, linkName = '') => {
    const iso = lsstUtcStamp(utc);
    if (iso === '—') return;
    const instant = new Date(/(Z|[+-]\d\d:\d\d)$/i.test(utc) ? utc : utc + 'Z');
    const date = instant.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
    const time = iso.slice(11, 16) + ' UTC';
    const name = /^(?:AT|SN)\s+(\d{4}[a-z]+)$/i.exec(linkName);
    const detail = details.filter(Boolean).map(value => {
      if (name && value === linkName) {
        return `<a href="https://www.wis-tns.org/object/${encodeURIComponent(name[1])}" target="_blank" rel="noopener">${esc(value)} ↗</a>`;
      }
      return `<span>${esc(value)}</span>`;
    }).join('');
    steps.push({ kind, title, instant, date, time, detail });
  };
  const t0 = ms.first_obs_mjd;
  add('first', 'First stored observation', ms.first_obs_utc,
    [Number.isFinite(t0) && `MJD ${t0.toFixed(5)} TAI`]);
  const samePoint = ms.first_call_utc && ms.first_call_utc === ms.high_conf_utc &&
    ms.first_call_class === ms.high_conf_class;
  const replay = (key, title) => {
    const cls = ms[key + '_class'], p = ms[key + '_prob'], mjd = ms[key + '_mjd'];
    if (!cls || cls === 'Flat') return;
    const days = Number.isFinite(t0) && Number.isFinite(mjd) && mjd >= t0 ? mjd - t0 : null;
    const elapsed = days > 0 ? (days < .05 ? '<0.1 d from start' : `+${days.toFixed(1)} d`) : '';
    add('threshold', title, ms[key + '_utc'], [Number.isFinite(p) ? `${cls} ${rubinScoreLabel(p)}` : cls, elapsed]);
  };
  replay('first_call', samePoint ? 'Replay ≥50% and ≥85%' : 'Replay ≥50%');
  if (!samePoint) replay('high_conf', 'Replay ≥85%');
  if (report) {
    add('receipt', 'TNS receipt via ANTARES', report.added_utc, [report.name, tnsGroups(report)], report.name);
    if (report.type && lsstUtcStamp(report.added_utc) !== '—') {
      add('update', 'TNS record updated', report.lastmodified_utc,
        [report.type, Number.isFinite(report.redshift) && `z = ${report.redshift}`]);
    }
  }
  if (!steps.length) return '';
  steps.sort((a, b) => a.instant - b.instant);
  return `<ol class="replay-events" data-size="${steps.length}" aria-label="Observation, replay and catalog dates in UTC">
    ${steps.map(s => `<li class="replay-event replay-${s.kind}">
      <span class="replay-key">${esc(s.title)}</span>
      <time datetime="${s.instant.toISOString()}"><strong>${esc(s.date)}</strong><span>${esc(s.time)}</span></time>
      <span class="replay-info">${s.detail}</span>
    </li>`).join('')}
  </ol>`;
}

function mergeReplayPage(data, part) {
  const through = part.through_page ?? part.page;
  if (part.dia_object_id !== data.dia_object_id || part.revision !== data.revision ||
      part.total_epochs !== data.total_epochs || part.page !== data.next_page ||
      !Number.isInteger(through) || through < part.page || through - part.page >= 40 ||
      (part.next_page != null && part.next_page !== through + 1) || !part.points?.length) {
    throw Error('Replay changed');
  }
  const points = data.points.concat(part.points).sort((a, b) => a.epoch - b.epoch);
  if (points.some((p, i) => p.epoch >= data.total_epochs || !Number.isInteger(p.epoch) ||
      (i && (p.epoch <= points[i - 1].epoch || p.mjd <= points[i - 1].mjd))) ||
      (part.next_page == null && points.length !== data.total_epochs)) throw Error('Incomplete replay');
  return { ...data, points, next_page: part.next_page };
}

// Reuse only complete public score histories. Ask for page zero on a new
// visit so changed observations, a new scorer or fresh TNS context win.
const REPLAY_STORAGE = 'bramhaand:rubin-replays:1';
function savedReplays() {
  const raw = localStorage.getItem(REPLAY_STORAGE);
  if (!raw || raw.length > 2000000) return [];
  let entries;
  try { entries = JSON.parse(raw); } catch { return []; }
  const now = Date.now();
  return Array.isArray(entries) ? entries.filter(r => Number.isFinite(r?.saved) &&
    now >= r.saved && now - r.saved < 86400000) : [];
}

function saveReplay(data) {
  if (!data.replay_scope || !data.revision || data.next_page != null ||
      data.points.length !== data.total_epochs || data.total_epochs > 4500) return;
  try {
    const item = { oid: data.dia_object_id, revision: data.revision, scope: data.replay_scope,
      saved: Date.now(), points: data.points };
    const items = [item, ...savedReplays().filter(r => r.oid !== item.oid).slice(0, 2)];
    while (items.length) {
      const value = JSON.stringify(items);
      if (value.length <= 2000000) {
        localStorage.setItem(REPLAY_STORAGE, value);
        break;
      }
      items.pop();
    }
  } catch { /* Private mode, storage limits and corrupt records never block a replay. */ }
}

function restoreReplay(part) {
  if (part.next_page == null || !part.replay_scope || !part.revision) return part;
  try {
    const saved = savedReplays().find(r => r.oid === part.dia_object_id &&
      r.scope === part.replay_scope && r.revision === part.revision);
    const points = saved?.points;
    if (!Array.isArray(points) || points.length !== part.total_epochs) return part;
    const score = p => Number.isFinite(p) && p >= 0 && p <= 1;
    const known = name => typeof name === 'string' && Object.hasOwn(LSST_CLASS_COLORS, name);
    const valid = points.every((p, i) => p.epoch === i && Number.isFinite(p.mjd) &&
      Number.isInteger(p.n_obs) && p.n_obs > 0 && Number.isInteger(p.n_model) &&
      p.n_model > 0 && p.n_model <= p.n_obs && Number.isFinite(p.dt_days) &&
      lsstUtcStamp(p.utc) !== '—' && typeof p.is_flat === 'boolean' && known(p.top_class) &&
      score(p.top_prob) && p.probs && Object.keys(p.probs).length > 0 &&
      // Milestones use unrounded scores. Plot values round to four decimals.
      (p.is_flat || Math.abs(p.probs[p.top_class] - p.top_prob) <= .0000500001) &&
      Object.entries(p.probs).every(([k, v]) => known(k) && score(v)) &&
      (!i || (p.mjd > points[i - 1].mjd && p.n_obs > points[i - 1].n_obs)));
    if (valid && part.points.every(p => JSON.stringify(p) === JSON.stringify(points[p.epoch]))) {
      return { ...part, points, next_page: null };
    }
  } catch { /* A fresh continuation is always available. */ }
  return part;
}

function replayProgress(done, total) {
  const meter = document.getElementById('lsstReplayProgress');
  if (!meter) return;
  meter.hidden = !(total > done);
  if (!meter.hidden) {
    meter.max = total;
    meter.value = done;
  }
}

function waitForVisibleTab(signal) {
  if (!document.hidden || signal.aborted) return Promise.resolve();
  return new Promise(resolve => {
    function resume() {
      if (document.hidden && !signal.aborted) return;
      document.removeEventListener('visibilitychange', resume);
      signal.removeEventListener('abort', resume);
      resolve();
    }
    document.addEventListener('visibilitychange', resume);
    signal.addEventListener('abort', resume);
  });
}

// Calendar time may include genuine gaps in the stored photometry. Subtract
// them from the loading tint, even when neither endpoint has a score yet.
function drawReplayIntervals(shapes, annotations, points, gaps, partial, numbered, useUtc, width = 640) {
  const at = p => numbered ? p.n_obs : useUtc ? p.utc : p.mjd;
  const edge = (g, key) => useUtc ? g[key + '_utc'] : g[key + '_mjd'];
  const region = (x0, x1, gap) => shapes.push({
    type: 'rect', xref: 'x', yref: 'paper', x0, x1, y0: 0, y1: 1, layer: 'below',
    fillcolor: gap ? 'rgba(148,163,184,.105)' : 'rgba(56,189,248,.055)',
    line: gap ? { color: 'rgba(148,163,184,.32)', dash: 'dot', width: 1 } : { width: 0 },
  });
  const last = points.at(-1);
  // Progressive batches can fill several independent parts of the calendar.
  // Paint only missing runs, never the measured gap between observing seasons.
  if (partial) {
    let g = 0;
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1], b = points[i];
      if (b.epoch === a.epoch + 1) continue;
      let start = at(a);
      if (!numbered) {
        while (g < gaps.length && gaps[g].after_epoch < a.epoch) g++;
        while (g < gaps.length && gaps[g].after_epoch < b.epoch) {
          const gap = gaps[g++];
          const lo = edge(gap, 'start');
          if (start !== lo) region(start, lo, false);
          start = edge(gap, 'end');
        }
      }
      if (start !== at(b)) region(start, at(b), false);
    }
  }
  if (!numbered) {
    for (const gap of gaps) {
      const lo = edge(gap, 'start'), hi = edge(gap, 'end');
      const days = gap.end_mjd - gap.start_mjd;
      region(lo, hi, true);
      const pixels = (width - 90) * days / (last.mjd - points[0].mjd);
      if (pixels < 45) continue;
      const middle = (probabilityCoordinate(lo) + probabilityCoordinate(hi)) / 2;
      annotations.push({
        x: useUtc ? new Date(middle).toISOString() : middle, xref: 'x', y: .35, yref: 'paper',
        text: pixels >= 134 ? `No stored observations<br>${Math.round(days)} days` : pixels >= 76 ? `${Math.round(days)}-day gap` : `${Math.round(days)} d<br>gap`,
        font: { size: 11, color: '#ADB7C7' }, showarrow: false, align: 'center',
      });
    }
  }
  if (partial) shapes.sort((a, b) => probabilityCoordinate(a.x0) - probabilityCoordinate(b.x0));
}

// Wait for initial interest before starting an expensive replay.
function replayInView(el, signal) {
  if (!window.IntersectionObserver || signal.aborted) return Promise.resolve();
  return new Promise(resolve => {
    let near = false;
    const observer = new window.IntersectionObserver(entries => {
      near = entries.at(-1)?.isIntersecting;
      check();
    }, { rootMargin: '250px' });
    function check() {
      if (!signal.aborted && (!near || document.hidden)) return;
      observer.disconnect();
      document.removeEventListener('visibilitychange', check);
      signal.removeEventListener('abort', check);
      resolve();
    }
    signal.addEventListener('abort', check);
    document.addEventListener('visibilitychange', check);
    observer.observe(el);
  });
}

function longReplay(item) {
  return item.n_dia_sources > 120 || item.n_valid_obs > 120;
}

function replayEndpoint(oid) {
  return '/api/v1/lsst/alerts/' + encodeURIComponent(oid) + '/prob-curve';
}

function replayPreviewQuery(item) {
  if (!longReplay(item)) return '';
  return '?progressive=true' + (String(item.fink_main_label || '').startsWith('ANTARES:')
    ? '&defer_timeline=true' : '');
}

// A targeted score is separate from the paging cursor. The next full batch
// counts it once and no interpolated point ever enters the chart or milestones.
function replayInspector(endpoint, current, signal, history, progressive) {
  const panel = document.getElementById('lsstReplayInspect');
  const slider = document.getElementById('lsstEpochSlider');
  const field = document.getElementById('lsstEpochInput');
  const output = document.getElementById('lsstEpochResult');
  if (!panel || !slider || !field || !output) return () => {};
  panel.hidden = true;
  let selected = null, lookup = null, revision = null;
  const inspected = new Map();
  function stop() {
    lookup?.abort();
    lookup = null;
  }
  signal.addEventListener('abort', stop, {once: true});
  function show(point) {
    const stamp = lsstUtcStamp(point.utc);
    const score = point.n_obs <= 3 || point.is_flat || point.top_class === 'Flat'
      ? 'Flat' : point.top_class + ' ' + rubinScoreLabel(point.top_prob);
    output.textContent = score + ' · ' + stamp + ' · MJD ' + point.mjd.toFixed(5);
  }
  async function choose(value, commit) {
    const data = history();
    if (!current() || !data || revision !== data.revision) return;
    const epoch = Number(value) - 1;
    if (!Number.isInteger(epoch) || epoch < 0 || epoch >= data.total_epochs) {
      field.value = selected + 1;
      return;
    }
    stop();
    selected = epoch;
    field.value = slider.value = epoch + 1;
    const ready = data.points.find(p => p.epoch === epoch) || inspected.get(epoch);
    if (ready) return show(ready);
    if (!commit) {
      output.textContent = 'Release to score this epoch';
      return;
    }
    const target = new AbortController();
    lookup = target;
    output.textContent = 'Scoring epoch ' + (epoch + 1).toLocaleString() + '…';
    try {
      // Spinner and arrow-key repeats must not queue model requests.
      await new Promise(resolve => setTimeout(resolve, 150));
      if (!current() || lookup !== target) return;
      const url = endpoint + '?progressive=true&revision=' + encodeURIComponent(revision) + '&focus_epoch=' + epoch;
      const result = await apiJson(url, {signal: target.signal});
      if (!current() || lookup !== target) return;
      if (result.dia_object_id !== data.dia_object_id || result.revision !== revision ||
          result.replay_scope !== data.replay_scope || result.point?.epoch !== epoch) throw Error('Stale epoch');
      if (inspected.size >= 32) inspected.delete(inspected.keys().next().value);
      inspected.set(epoch, result.point);
      show(result.point);
    } catch (err) {
      if (current() && lookup === target) output.textContent = err.status === 429
        ? 'Busy · try this epoch again shortly' : 'Epoch unavailable · try again';
    } finally {
      if (lookup === target) lookup = null;
    }
  }
  slider.oninput = () => choose(slider.value, false);
  slider.onchange = () => choose(slider.value, true);
  field.onchange = () => choose(field.value, true);
  return () => {
    const data = history();
    panel.hidden = !progressive || !data?.replay_scope || !(data.total_epochs > 120);
    if (panel.hidden) {
      stop();
      revision = selected = null;
      return;
    }
    if (revision !== data.revision) {
      revision = data.revision;
      inspected.clear();
      field.max = slider.max = data.total_epochs;
      choose(data.total_epochs, false);
    } else {
      const ready = data.points.find(p => p.epoch === selected);
      if (ready) { stop(); show(ready); }
    }
  };
}

async function renderLsstProbCurve(item) {
  if (item && rubinDisplay(item).label) return;
  const plotEl = document.getElementById('lsstProbCurvePlot');
  const metaEl = document.getElementById('lsstProbCurveMeta');
  if (!item || !plotEl || !window.Plotly) return;
  const oid = String(item.dia_object_id || '');
  if (!oid) return;
  state.lsst.probCurveAbort?.abort();
  plotEl._detachProbability?.();
  const ctrl = new AbortController();
  state.lsst.probCurveAbort = ctrl;
  const current = () => !ctrl.signal.aborted && state.lsst.selectedOid === oid;
  const cache = state.lsst.probCurveCache ||= {};
  const retry = document.getElementById('btnLsstReplayRetry');
  const zoom = document.getElementById('btnLsstReplayEarly');
  const calendar = document.getElementById('btnLsstReplayDates');
  const numbered = document.getElementById('btnLsstReplayNumber');
  const controls = document.getElementById('lsstReplayModes');
  let view = 'calendar';
  function selectView(mode) {
    view = mode;
    for (const [button, name] of [[calendar, 'calendar'], [numbered, 'number'], [zoom, 'early']]) {
      button?.classList?.toggle?.('active', mode === name);
      button?.setAttribute?.('aria-pressed', String(mode === name));
    }
  }
  selectView(view);
  replayProgress(0, 0);
  setText('lsstReplayNote', '');
  if (controls) controls.hidden = true;
  if (retry) retry.hidden = true;
  setText('lsstReplayInputs', '');
  const timeline = document.getElementById('lsstProbTimeline');
  if (timeline) timeline.innerHTML = '';
  let data = cache[oid];
  // A previously partial chart may now be fully prepared by the server.
  if (data && (data.itemUpdatedAt !== item.updated_at || data.next_page != null && state.lsst.replayPreview?.item === item)) data = null;
  if (!data) {
    setText('lsstProbCurveMeta', 'Loading stored observations…');
    Plotly.react(plotEl, [], {
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: PLOTLY_FONT,
      xaxis: { visible: false }, yaxis: { visible: false },
    }, { displayModeBar: false, responsive: true });
  }
  const endpoint = replayEndpoint(oid);
  const progressive = longReplay(item);
  let preview = state.lsst.replayPreview?.item === item ? state.lsst.replayPreview.request : null;
  state.lsst.replayPreview = null;
  const inspect = replayInspector(endpoint, current, ctrl.signal, () => data, progressive);
  let contextRevision = null;
  async function fetchContext(first) {
    contextRevision = first.revision;
    try {
      const context = await apiJson(endpoint + '?progressive=true&timeline_only=true&revision=' +
        encodeURIComponent(first.revision), {signal: ctrl.signal});
      if (!current() || !data || data.revision !== first.revision ||
          context.dia_object_id !== oid || context.revision !== data.revision ||
          context.replay_scope !== data.replay_scope) return;
      data.tns_report = context.tns_report;
      data.timeline_deferred = false;
      if (data.tns_report) redraw();
    } catch { /* Optional context cannot interrupt a replay. */ }
  }
  let restarted = false;
  let retries = 0;
  let started = false;
  function redraw() {
    if (controls) controls.hidden = !data.points.length;
    if (zoom) zoom.hidden = data.points.length <= 20;
    drawLsstReplay(data, plotEl, metaEl, view);
    inspect();
  }
  for (const [button, name] of [[calendar, 'calendar'], [numbered, 'number'], [zoom, 'early']]) {
    if (button) button.onclick = () => {
      if (!current() || !data) return;
      selectView(name === 'early' && view === 'early' ? 'calendar' : name);
      redraw();
    };
  }
  while (current()) {
    if (data) {
      redraw();
      if (data.timeline_deferred && contextRevision !== data.revision) fetchContext(data);
      if (data.next_page == null) return;
    }
    // Once the visitor reaches this chart, keep going while they scroll.
    // One request at a time. Stop on selection changes and pause in hidden tabs.
    if (!started && (data || !preview)) {
      await replayInView(plotEl, ctrl.signal);
      started = true;
    }
    await waitForVisibleTab(ctrl.signal);
    if (!current()) return;
    const query = data ? '?page=' + data.next_page + '&revision=' + encodeURIComponent(data.revision) : '';
    try {
      const url = endpoint + (data ? query + (progressive ? '&progressive=true' : '') : replayPreviewQuery(item));
      let part;
      if (!data && preview) {
        const pending = preview;
        preview = null;
        const result = await pending;
        if (result.error) throw result.error;
        part = result.part;
      } else {
        part = await apiJson(url, { signal: ctrl.signal });
      }
      if (!current()) return;
      retries = 0;
      if (part.dia_object_id !== oid) throw Error('Wrong Rubin object');
      if (data) {
        if (data.replay_scope !== part.replay_scope) throw Object.assign(Error('Replay changed'), { status: 409 });
        data = mergeReplayPage(data, part);
        if (data.next_page == null) saveReplay(data);
      } else {
        data = { ...restoreReplay(part), itemUpdatedAt: item.updated_at };
        if (part.through_page != null && part.next_page == null) saveReplay(data);
      }
      // Bound retained histories, including partially loaded ones when changing objects.
      delete cache[oid];
      if (Object.keys(cache).length >= 8) delete cache[Object.keys(cache)[0]];
      cache[oid] = data;
    } catch (err) {
      if (!current()) return;
      if (err.status === 429 && ++retries <= 3 && !(err.retryAfter > 60)) {
        const seconds = Math.max(1, err.retryAfter || 2);
        setText('lsstProbCurveMeta', 'Replay paused · retrying in ' + seconds + ' s');
        await new Promise(resolve => {
          const timer = setTimeout(done, seconds * 1000);
          function done() {
            clearTimeout(timer);
            ctrl.signal.removeEventListener('abort', done);
            resolve();
          }
          ctrl.signal.addEventListener('abort', done);
        });
        continue;
      }
      if (err.status === 409) {
        delete cache[oid];
        data = null;
        inspect();
        selectView('calendar');
        if (controls) controls.hidden = true;
        replayProgress(0, 0);
        setText('lsstReplayNote', '');
        Plotly.react(plotEl, [], { xaxis: { visible: false }, yaxis: { visible: false } });
        if (timeline) timeline.innerHTML = '';
        setText('lsstReplayInputs', '');
        if (!restarted) {
          restarted = true;
          setText('lsstProbCurveMeta', 'Observations updated · restarting replay…');
          continue;
        }
      }
      setText('lsstProbCurveMeta', data ? 'Partial replay · ' + data.points.length + ' of ' + data.total_epochs + ' epochs' : 'Replay unavailable');
      if (retry) {
        retry.hidden = false;
        retry.onclick = () => { if (current()) renderLsstProbCurve(item); };
      }
      return;
    }
  }
}

function drawLsstReplay(data, plotEl, metaEl, view = 'calendar') {
  const early = view === 'early';
  const numbered = view === 'number';
  const pts = data.points || [];
  const visible = p => !p.is_flat && p.top_class !== 'Flat' && (p.n_obs == null || p.n_obs > 3);
  const scored = pts.filter(visible);
  const tracked = [...new Set(scored.map(p => p.top_class).filter(Boolean))];
  // Include brief leaders even when their maximum is below three more confident classes.
  const maxima = new Map();
  for (const point of scored) {
    for (const [cls, prob] of Object.entries(point.probs || {})) {
      if (!['Flat', 'Active'].includes(cls)) maxima.set(cls, Math.max(maxima.get(cls) || 0, prob));
    }
  }
  for (const [cls] of [...maxima].sort((a, b) => b[1] - a[1])) {
    if (tracked.length >= 3) break;
    if (!tracked.includes(cls)) tracked.push(cls);
  }
  const last = pts.at(-1);
  const partial = data.next_page != null;
  const percent = Math.min(99, Math.round(100 * pts.length / data.total_epochs));
  const progress = `Preview · ${pts.length.toLocaleString()} of ${data.total_epochs?.toLocaleString()} epochs · ${percent}%`;
  replayProgress(pts.length, data.total_epochs);
  if (last?.n_model && last.n_obs > last.n_model) {
    setText('lsstReplayInputs', `For the latest score, all ${last.n_obs.toLocaleString()} measurements contribute to filter summaries and ${last.n_model} are read individually. `);
  }
  const tnsRep = data.tns_report;
  const ms = { ...data.milestones };
  // A preview across a gap cannot date the first crossing of a threshold.
  if (data.revision || pts.some(p => p.n_obs != null && p.n_obs <= 3)) {
    const prefix = pts.filter((p, i) => (p.epoch == null || p.epoch === i) && visible(p));
    for (const [key, threshold] of [['first_call', .50], ['high_conf', .85]]) {
      const point = prefix.find(p => p.top_prob >= threshold);
      ms[key + '_utc'] = point?.utc;
      ms[key + '_mjd'] = point?.mjd;
      ms[key + '_class'] = point?.top_class;
      ms[key + '_prob'] = point?.top_prob;
    }
  }
  const timeline = document.getElementById('lsstProbTimeline');
  if (timeline) timeline.innerHTML = rubinTimeline(ms, tnsRep);
  setText('lsstReplayNote', early ? 'First 20 observation times, equally spaced.' :
    numbered ? 'Simultaneous measurements share one score.' :
    partial ? 'Blue shading marks scores still loading.' :
    last?.n_obs > pts.length ? 'Simultaneous measurements share one replay epoch.' : '');
  if (!scored.length || !tracked.length) {
    if (metaEl) metaEl.textContent = partial ? progress : 'No class scores yet';
    // A cached empty history may follow a different object's populated chart.
    Plotly.react(plotEl, [], {
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      xaxis: { visible: false }, yaxis: { visible: false },
    }, { displayModeBar: false, responsive: true });
    return;
  }

  const useUtc = pts.every(p => lsstUtcStamp(p.utc) !== '—');
  const fmtShortDate = (iso) => {
    if (!iso) return '—';
    const d = new Date(iso.endsWith('Z') ? iso : `${iso}Z`);
    if (Number.isNaN(d.getTime())) return String(iso).slice(0, 10);
    return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
  };
  // Skip uncomputed spans in either view. Also break calendar traces across
  // verified observing gaps, even after the last page has arrived.
  const gaps = data.time_gaps || [];
  if (!early && !numbered && !partial && gaps.length) {
    const format = (g, key) => fmtShortDate(useUtc ? g[key + '_utc'] : mjdToIso(g[key + '_mjd']));
    setText('lsstReplayNote', gaps.length === 1
      ? `Gap in stored data · ${format(gaps[0], 'start')} – ${format(gaps[0], 'end')}`
      : `${gaps.length} gaps of 60 days or longer in stored data`);
  }
  const breaks = new Set(gaps.map(g => g.after_epoch));
  const shown = early ? pts.slice(0, 20) : pts.flatMap((p, i) => {
    const prev = pts[i - 1];
    const skipped = prev && partial && p.epoch > prev.epoch + 1;
    return skipped || (!numbered && prev && breaks.has(prev.epoch)) ? [null, p] : [p];
  });
  const dates = shown.map(p => p && (useUtc ? p.utc : p.mjd));
  const xs = early ? shown.map((_, i) => i + 1) : numbered ? shown.map(p => p && p.n_obs) : dates;
  const times = shown.map(p => p?.mjd);
  const details = shown.map(p => p && [p.n_obs, p.dt_days, Number(p.mjd).toFixed(5),
    useUtc ? lsstUtcStamp(p.utc) : mjdToIso(p.mjd).slice(0, 19).replace('T', ' ') + ' TAI']);
  const lastObsMjd = Number(pts[pts.length - 1].mjd);
  const traces = tracked.map((cls, idx) => ({
    x: xs,
    y: shown.map(p => p && visible(p) && Number.isFinite(p.probs?.[cls]) ? p.probs[cls] * 100 : null),
    connectgaps: false,
    customdata: details,
    name: cls,
    uid: cls, type: 'scatter',
    mode: 'lines+markers',
    line: { color: LSST_CLASS_COLORS[cls] || '#94A3B8', width: idx === 0 ? 2.4 : 1.5 },
    marker: { size: shown.length > 120 ? 3 : 5, color: LSST_CLASS_COLORS[cls] || '#94A3B8' },
    hovertemplate: `<b>${esc(cls)}</b> · %{y:.1f}%<extra></extra>`,
  }));

  if (shown.some(p => p && !visible(p))) {
    // Deferred epochs live on a separate strip outside the numeric score scale.
    traces.push({
      uid: 'Flat', name: 'Flat', showlegend: false, type: 'scatter', mode: 'markers', yaxis: 'y2',
      x: xs, y: shown.map(p => p && !visible(p) ? .012 : null), customdata: details,
      marker: { symbol: 'line-ns-open', size: 7, color: '#94A3B8' },
      // Unified hover may otherwise pull in a *different* nearby time from the strip.
      hoverinfo: 'skip',
    });
  }
  const metaText = partial ? progress : data.total_epochs
    ? pts.length.toLocaleString() + ' epochs · ' + scored.length.toLocaleString() + ' scored'
    : `${scored.length} of ${pts.length} samples scored`;
  const shapes = [{
    type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 85, y1: 85,
    line: { color: 'rgba(52, 211, 153, 0.45)', width: 1, dash: 'dot' },
  }];
  const annotations = [];
  const firstObsMjd = Number(pts[0].mjd);
  const obsSpan = Math.max(lastObsMjd - firstObsMjd, 1.0);
  const inWinPad = Math.max(obsSpan * 0.25, 2.0);
  let rightEdgeCount = 0;
  let leftEdgeCount = 0;
  const addEdgePill = (side, text, color, borderColor) => {
    const isRight = side === 'right';
    const slot = isRight ? rightEdgeCount++ : leftEdgeCount++;
    annotations.push({
      x: isRight ? 0.992 : 0.008,
      y: Math.max(0.15, (isRight ? 0.76 : 0.96) - slot * 0.22),
      xref: 'paper', yref: 'paper',
      text: esc(text),
      showarrow: false,
      xanchor: isRight ? 'right' : 'left',
      yanchor: 'top',
      font: { size: 10, color },
      bgcolor: 'rgba(15, 23, 42, 0.90)',
      bordercolor: borderColor,
      borderwidth: 1, borderpad: 3,
    });
  };

  if (!early && !numbered && Number.isFinite(tnsRep?.added_mjd) && (!useUtc || lsstUtcStamp(tnsRep.added_utc) !== '—')) {
    const tMjd = Number(tnsRep.added_mjd);
    const tX = useUtc ? tnsRep.added_utc : tMjd;
    const tDate = tnsRep.added_utc ? fmtShortDate(tnsRep.added_utc) : `MJD ${tMjd.toFixed(1)}`;
    const tName = 'TNS receipt';
    const tInWin = tMjd >= (firstObsMjd - inWinPad) && tMjd <= (lastObsMjd + inWinPad);
    const hasUpdate = Boolean(
      Number.isFinite(tnsRep.lastmodified_mjd) && (!useUtc || lsstUtcStamp(tnsRep.lastmodified_utc) !== '—')
      && Number(tnsRep.lastmodified_mjd) > tMjd + 0.5
    );
    const mMjd = hasUpdate ? Number(tnsRep.lastmodified_mjd) : null;
    const mInWin = hasUpdate && mMjd >= (firstObsMjd - inWinPad) && mMjd <= (lastObsMjd + inWinPad);
    const xMinMjd = Math.min(firstObsMjd, tInWin ? tMjd : firstObsMjd);
    const xMaxMjd = Math.max(lastObsMjd, tInWin ? tMjd : lastObsMjd, mInWin ? mMjd : lastObsMjd);
    const xSpan = Math.max(xMaxMjd - xMinMjd, 1e-6);

    if (tInWin) {
      const tAnchorRight = (tMjd - xMinMjd) / xSpan > 0.70;
      shapes.push({
        type: 'line', xref: 'x', yref: 'paper', x0: tX, x1: tX, y0: 0, y1: 1,
        line: { color: '#FBBF24', width: 1.8, dash: 'dash' },
      });
      annotations.push({
        x: tX, y: 0.76, xref: 'x', yref: 'paper',
        text: esc(`${tName} · ${tDate}`),
        showarrow: false,
        xanchor: tAnchorRight ? 'right' : 'left',
        yanchor: 'top',
        xshift: tAnchorRight ? -5 : 5,
        font: { size: 10, color: '#FDE68A' },
        bgcolor: 'rgba(15, 23, 42, 0.88)',
        bordercolor: 'rgba(251, 191, 36, 0.55)',
        borderwidth: 1, borderpad: 3,
      });
    } else if (tMjd > lastObsMjd + inWinPad) {
      addEdgePill('right', `${tName} · ${tDate} →`, '#FDE68A', 'rgba(251, 191, 36, 0.55)');
    } else {
      addEdgePill('left', `← ${tName} · ${tDate}`, '#FDE68A', 'rgba(251, 191, 36, 0.55)');
    }

    if (hasUpdate) {
      const mX = useUtc ? tnsRep.lastmodified_utc : mMjd;
      const mDate = tnsRep.lastmodified_utc ? fmtShortDate(tnsRep.lastmodified_utc) : `MJD ${mMjd.toFixed(1)}`;
      if (mInWin) {
        const mAnchorRight = (mMjd - xMinMjd) / xSpan > 0.70;
        shapes.push({
          type: 'line', xref: 'x', yref: 'paper', x0: mX, x1: mX, y0: 0, y1: 1,
          line: { color: '#34D399', width: 1.6, dash: 'dash' },
        });
        annotations.push({
          x: mX, y: 0.48, xref: 'x', yref: 'paper',
          text: esc(`TNS updated · ${mDate}`),
          showarrow: false,
          xanchor: mAnchorRight ? 'right' : 'left',
          yanchor: 'top',
          xshift: mAnchorRight ? -5 : 5,
          font: { size: 10, color: '#A7F3D0' },
          bgcolor: 'rgba(15, 23, 42, 0.88)',
          bordercolor: 'rgba(52, 211, 153, 0.55)',
          borderwidth: 1, borderpad: 3,
        });
      } else if (mMjd > lastObsMjd + inWinPad) {
        addEdgePill('right', `TNS updated · ${mDate} →`, '#A7F3D0', 'rgba(52, 211, 153, 0.55)');
      } else {
        addEdgePill('left', `← TNS updated · ${mDate}`, '#A7F3D0', 'rgba(52, 211, 153, 0.55)');
      }
    }
  }
  if (!early) drawReplayIntervals(shapes, annotations, pts, gaps, partial, numbered, useUtc, plotEl.clientWidth);
  if (metaEl) metaEl.textContent = metaText;

  renderProbabilityChart(plotEl, traces, {
    uirevision: (data.revision || data.dia_object_id) + '-' + view,
    yaxis2: { overlaying: 'y', range: [0, 1], visible: false, fixedrange: true },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(15,23,42,0.28)',
    font: PLOTLY_FONT,
    margin: { t: 24, r: 16, b: 34, l: 44 },
    hovermode: 'x unified',
    legend: { orientation: 'h', y: 1.18, x: 0, font: { size: 11 } },
    xaxis: {
      type: !early && !numbered && useUtc ? 'date' : 'linear',
      title: { text: early ? 'First 20 epochs · equal spacing' : numbered ? 'Observation number' : useUtc ? 'Date (UTC) · MJD (TAI)' : 'Date (TAI) · MJD (TAI)', font: PLOTLY_TITLE_FONT, standoff: 8 },
      hoverformat: early || numbered ? 'd' : useUtc ? '%b %d, %Y' : '.5f',
      gridcolor: 'rgba(148,163,184,0.10)',
      tickfont: { size: 10, color: '#9CA3B2' },
    },
    yaxis: {
      title: { text: 'Score (%)', font: { size: 10.5, color: '#9CA3B2' } },
      range: [-8, 104],
      dtick: 25,
      gridcolor: 'rgba(148,163,184,0.12)',
      tickfont: { size: 10, color: '#9CA3B2' },
    },
    shapes,
    annotations,
  }, times, '%{customdata[3]}<br>MJD %{customdata[2]} TAI<br>Δt = %{customdata[1]} d · n = %{customdata[0]}',
    null, early || numbered ? dates : null, numbered);

}

// For each detection, compare the nearest earlier opposite sign in its own band.
// No magnitude inversion or estimated error enters the 5-sigma check.
function lsstReviewPairs(points) {
  const seen = new Set(), repeated = new Set(), last = new Map(), pairs = [];
  for (const p of points) {
    if (seen.has(p.dsid)) repeated.add(p.dsid);
    seen.add(p.dsid);
  }
  const sorted = points.map((p, idx) => ({ ...p, idx })).sort((a, b) => a.mjd - b.mjd);
  for (const p of sorted) {
    if (!lsstSourceId(p.dsid) || repeated.has(p.dsid) || !/^[ugrizy]$/.test(p.band) ||
        !Number.isFinite(p.mjd) || !Number.isFinite(p.flux) ||
        !Number.isFinite(p.fluxErr) || p.fluxErr <= 0) continue;
    const snr = p.flux / p.fluxErr;
    if (!Number.isFinite(snr) || Math.abs(snr) < 5) continue;
    const other = last.get(p.band + (snr < 0 ? '+' : '-'));
    const current = { ...p, snr };
    if (other && p.mjd > other.mjd && p.mjd <= other.mjd + 60 / 86400) {
      pairs.push({ first: other, second: current, seconds: 86400 * (p.mjd - other.mjd),
        strength: Math.min(Math.abs(snr), Math.abs(other.snr)) });
    }
    last.set(p.band + (snr < 0 ? '-' : '+'), current);
  }
  return pairs.sort((a, b) => b.strength - a.strength);
}

function clearLsstVisitReview() {
  const panel = document.getElementById('lsstPairReview');
  if (!panel) return;
  state.lsst.pairAbort?.abort();
  state.lsst.pairAbort = null;
  panel.ontoggle = null;
  panel.open = false;
  panel.classList.add('hidden');
  for (const suffix of ['First', 'Second']) {
    const img = document.getElementById('lsstPair' + suffix);
    if (img?.parentElement) clearLsstImage(img, '');
    const button = document.getElementById('lsstPairOpen' + suffix);
    if (button) button.onclick = null;
  }
  const select = document.getElementById('lsstPairSelect');
  if (select) select.onchange = null;
}

function showLsstVisitReview(oid, points) {
  const panel = document.getElementById('lsstPairReview');
  const select = document.getElementById('lsstPairSelect');
  if (!panel || !select || !lsstSourceId(oid)) return;
  const pairs = lsstReviewPairs(points);
  if (!pairs.length) return;
  const describe = pair => pair.first.band + ' band · ' + pair.seconds.toFixed(1) + ' s apart';
  setText('lsstPairSummary', pairs.length === 1
    ? 'Compare opposite signs · ' + describe(pairs[0])
    : 'Compare ' + pairs.length + ' visit pairs with opposite signs');
  select.innerHTML = pairs.map((p, i) => '<option value="' + i + '">' + (i + 1) +
    ' · MJD ' + p.first.mjd.toFixed(5) + ' · ' + p.first.band + '</option>').join('');
  select.value = '0';
  select.classList.toggle('hidden', pairs.length === 1);
  const current = () => state.lsst.selectedOid === oid && state.lsst.epochPoints === points;
  const load = () => {
    state.lsst.pairAbort?.abort();
    const pair = pairs[Number(select.value)];
    if (!panel.open || !current() || !pair) return;
    const ctrl = new AbortController();
    state.lsst.pairAbort = ctrl;
    setText('lsstPairTitle', 'Difference images · ' + describe(pair));
    for (const [suffix, pt] of [['First', pair.first], ['Second', pair.second]]) {
      const button = document.getElementById('lsstPairOpen' + suffix);
      button.textContent = (pt.snr > 0 ? '+' : '') + pt.snr.toFixed(2) + 'σ · MJD ' + pt.mjd.toFixed(6);
      button.title = 'Inspect observation ' + pt.dsid;
      button.onclick = () => {
        if (!current() || ctrl.signal.aborted) return;
        renderLsstEpochCutout(pt.idx);
      };
      const img = document.getElementById('lsstPair' + suffix);
      loadLsstStamp(img, 'difference', oid, ctrl.signal, pt);
    }
  };
  panel.ontoggle = select.onchange = load;
  panel.classList.remove('hidden');
}

// Render the broker's signed FLUXCAL measurements while the remote provider
// responds. Do not infer a parent, a source ID, or a detection from a limit.
function storedRubinCurve(oid, phot) {
  if (!phot || !lsstSourceId(oid)) return null;
  const { mjd, band, detected, point_dia_object_id: parents, dia_source_id: ids } = phot;
  const fluxes = phot.flux_fluxcal || phot.flux, errors = phot.flux_err_fluxcal || phot.flux_err;
  if (![mjd, band, fluxes, errors].every(Array.isArray) ||
      (parents != null && !Array.isArray(parents))) return null;
  const rows = [];
  const scale = 10 ** (-0.4 * (31.4 - 27.5));
  for (let i = 0; i < mjd.length; i++) {
    if (parents && lsstSourceId(parents[i]) !== oid) continue;
    const t = mjd[i], b = String(band[i]).trim().toLowerCase();
    const f = fluxes[i], e = errors[i];
    if (!Number.isFinite(t) || t <= 0 || !/^[ugrizy]$/.test(b) || !Number.isFinite(f)) continue;
    const validError = Number.isFinite(e) && e > 0;
    const detectedHere = Array.isArray(detected) && i < detected.length
      ? detected[i] === true || detected[i] === 1 : validError && Math.abs(f) >= 3 * e;
    const isLimit = !detectedHere || f === 0;
    if (isLimit && !validError) continue;
    const mag = 27.5 - 2.5 * Math.log10(isLimit ? 5 * e : Math.abs(f));
    if (!Number.isFinite(mag)) continue;
    rows.push({ mjd: t, band: b, mag: isLimit ? null : mag, mag_lim: isLimit ? mag : null,
      is_upper_limit: isLimit, is_negative: !isLimit && f < 0,
      mag_err: isLimit || !validError ? null : Math.min(5, (2.5 / Math.LN10) * e / Math.abs(f)),
      flux_njy: isLimit ? null : f / scale, flux_err_njy: isLimit || !validError ? null : e / scale,
      dia_source_id: !isLimit && Array.isArray(ids) ? lsstSourceId(ids[i]) : '' });
  }
  if (!rows.length) return null;
  rows.sort((a, b) => a.mjd - b.mjd);
  const data = { source: 'rubin_converted', dia_object_id: oid };
  for (const key of Object.keys(rows[0])) data[key] = rows.map(row => row[key]);
  return data;
}

async function renderLsstAntaresGraph(item, { forceRefresh = false } = {}) {
  const plotEl = document.getElementById('lsstLcPlot');
  if (!item || !plotEl) return;

  const oid = String(item.dia_object_id || '');
  const refBtn = document.getElementById('btnLsstGraphRefresh');
  clearLsstVisitReview();
  document.getElementById('lsstNegativeFluxNote')?.classList.add('hidden');
  setText('lsstGraphSourceNote', '');
  setText('lsstCountNote', '');
  setText('lsstObsCountBadge', '');

  const itemUpdatedAt = item.updated_at;
  const key = JSON.stringify([oid, itemUpdatedAt, item.latest_mjd, item.n_valid_obs]);
  const pending = state.lsst.antaresPending;
  const reuse = !forceRefresh && pending?.key === key && !pending.ctrl.signal.aborted;
  if (!reuse) state.lsst.antaresAbort?.abort();
  const ctrl = reuse ? pending.ctrl : new AbortController();
  state.lsst.antaresAbort = ctrl;
  // A control change redraws the stored points while sharing the remote lookup.
  // Only the latest draw may publish the response, even for the same object.
  const request = {};
  state.lsst.graphDraw = request;
  const current = () => !ctrl.signal.aborted && state.lsst.graphDraw === request &&
    state.lsst.selectedOid === oid && item.updated_at === itemUpdatedAt;

  if (forceRefresh) delete state.lsst.antaresCache[oid];
  refBtn?.classList.toggle('is-spinning', forceRefresh);
  if (refBtn) refBtn.disabled = forceRefresh;

  const cached = state.lsst.antaresCache[oid];
  let data = cached && cached.itemUpdatedAt === itemUpdatedAt && cached?.latestMjd === item.latest_mjd &&
    cached?.nObs === item.n_valid_obs && Date.now() - cached.at < 1800000 ? cached.payload : null;
  const sameObject = state.lsst.selectedEpoch?.oid === oid;
  if ((!data && !reuse) || !sameObject) {
    state.lsst.epochPoints = [];
    resetLsstEpochCutout({ keepSelection: sameObject });
  }
  const phot = state.lsst.currentPhot;
  if (item.top_class === SOLAR || (phot?.mjd?.length === 0 && phot.flagged)) {
    // Both have their complete light curve here. ANTARES files a moving object under many positions.
    data = storedRubinCurve(oid, phot.mjd.length ? phot : phot.flagged) || {};
    setText('lsstGraphSourceNote', 'Stored photometry');
    if (refBtn) refBtn.disabled = true;
  }
  if (!data) {
    const local = reuse ? pending.local : item === state.lsst.currentItem && storedRubinCurve(oid, state.lsst.currentPhot);
    plotEl.classList.remove('hidden');
    if (local) {
      drawRubinPhotometry(item, local, plotEl, current);
      setText('lsstGraphSourceNote', 'Stored photometry · checking ANTARES…');
    } else if (window.Plotly) {
      Plotly.react(plotEl, [], {
        paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: PLOTLY_FONT,
        annotations: [{ text: forceRefresh ? 'Refreshing live NOIRLab ANTARES v2 light curve…' : 'Loading NOIRLab ANTARES v2 light curve…', showarrow: false, font: { color: '#9CA3B2', size: 12.5 } }],
      }, { displayModeBar: false, responsive: true });
    }
    try {
      const qs = forceRefresh ? '?refresh=1' : '';
      const response = reuse ? pending.response :
        apiJson(`/api/v1/lsst/alerts/${encodeURIComponent(oid)}/antares-lightcurve${qs}`, { signal: ctrl.signal });
      state.lsst.antaresPending = { key, ctrl, response, local };
      data = await response;
      if (!current()) return;
      if (data.dia_object_id !== oid) throw Error('Mismatched Rubin object');
      if (local && (!data.mjd?.length || !data.band?.length || !data.mag?.length)) throw Error('Empty response');
      if (local) {
        clearLsstVisitReview();
        setText('lsstCountNote', '');
      }
      const cache = state.lsst.antaresCache;
      cache[oid] = { itemUpdatedAt, latestMjd: item.latest_mjd, nObs: item.n_valid_obs, payload: data, at: Date.now() };
      const keys = Object.keys(cache);
      if (keys.length > 20) delete cache[keys.reduce((a, b) => cache[a].at < cache[b].at ? a : b)];
    } catch (err) {
      if (err.name === 'AbortError' || !current()) return;
      if (local) {
        setText('lsstGraphSourceNote', 'Stored photometry · ANTARES unavailable');
        return;
      }
      if (window.Plotly) {
        Plotly.react(plotEl, [], {
          paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: PLOTLY_FONT,
          annotations: [{ text: `Could not load ANTARES graph (${err.message})`, showarrow: false, font: { color: '#F472B6', size: 12 } }],
        }, { displayModeBar: false, responsive: true });
      }
      return;
    } finally {
      if (state.lsst.graphDraw === request) state.lsst.antaresPending = null;
      if (state.lsst.graphDraw === request && refBtn) {
        refBtn.classList.remove('is-spinning');
        refBtn.disabled = false;
      }
    }
  }

  if (current()) drawRubinPhotometry(item, data, plotEl, current);
}

function drawRubinPhotometry(item, data, plotEl, current) {
  const phone = rubinPhone();
  const oid = String(item.dia_object_id);
  // Upgrade the ANTARES Portal link directly to the exact ANTARES locus URL once resolved
  if (data.antares_locus_id) {
    item.antares_locus_id = data.antares_locus_id;
    const finkBtn = document.getElementById('lsstBtnFinkPortal');
    if (finkBtn) finkBtn.href = `https://antares.noirlab.edu/loci/${encodeURIComponent(data.antares_locus_id)}`;
  }

  plotEl.classList.remove('hidden');
  if (typeof Plotly === 'undefined') return;

  const mjds = data.mjd || [];
  const bands = data.band || [];
  const mags = data.mag || [];
  const errs = data.mag_err || [];
  const lims = data.mag_lim || [];
  const isUls = data.is_upper_limit || [];
  const dsids = data.dia_source_id || [];
  const negatives = data.is_negative || [];
  const fluxMode = state.lsst.graphUnit === 'flux';
  const fluxes = data.flux_njy || [], fluxErrors = data.flux_err_njy || [];
  const source = data.source === 'rubin_converted' ? 'Stored photometry' : 'ANTARES';
  setText('lsstGraphSourceNote', source);

  // Apply range window (Full history vs Last 30d) cleanly
  let maxAllMjd = -Infinity;
  for (let i = 0; i < mjds.length; i++) {
    const m = Number(mjds[i]);
    if (Number.isFinite(m) && m > maxAllMjd) maxAllMjd = m;
  }
  const rangeMode = state.lsst.rangeMode || 'full';
  const minWindowMjd = (rangeMode === '30d' && Number.isFinite(maxAllMjd)) ? (maxAllMjd - 30.0) : -Infinity;

  const byBand = {};
  const visMjds = [];
  const epochPts = [];
  let visPts = 0, omitted = 0;
  for (let i = 0; i < mjds.length; i++) {
    const m = Number(mjds[i]);
    if (mjds[i] == null || !Number.isFinite(m) || m < minWindowMjd) continue;
    const b = String(bands[i] || '').toLowerCase();
    if (!/^[ugrizy]$/.test(b)) continue;
    const flux = fluxes[i], fluxErr = fluxErrors[i];
    if (fluxMode && (isUls[i] || !Number.isFinite(flux))) { omitted++; continue; }
    if (!byBand[b]) byBand[b] = { dx: [], dy: [], de: [], du: [], symbol: [], ux: [], uy: [], uu: [] };
    const taiDate = mjdToIso(m).slice(0, 10);  // Keep the Rubin MJD time scale.
    if (!isUls[i] && mags[i] != null && Number.isFinite(Number(mags[i]))) {
      const magV = Number(mags[i]);
      const errV = Number(errs[i] ?? 0);
      const dsidV = lsstSourceId(dsids[i]);
      const negative = Number.isFinite(flux) ? flux < 0 : negatives[i] === true;
      const epIdx = epochPts.length;
      epochPts.push({ mjd: m, taiDate, band: b, mag: magV, err: errV, dsid: dsidV, negative, flux, fluxErr });
      byBand[b].dx.push(m);
      byBand[b].dy.push(fluxMode ? flux : magV);
      byBand[b].de.push(fluxMode ? (Number.isFinite(fluxErr) && fluxErr > 0 ? fluxErr : null) : errV);
      byBand[b].symbol.push(negative ? 'diamond' : 'circle');
      byBand[b].du.push([taiDate, epIdx, dsidV ? 'Check images' : 'No source ID',
        fluxMode ? 'ΔF (nJy)' : negative ? 'Fainter than reference · AB mag of |ΔF|' : 'AB mag of |ΔF|']);
      visMjds.push(m);
      visPts += 1;
    } else if (lims[i] != null && Number.isFinite(Number(lims[i]))) {
      byBand[b].ux.push(m);
      byBand[b].uy.push(Number(lims[i]));
      byBand[b].uu.push(taiDate);
      visMjds.push(m);
      visPts += 1;
    }
  }
  state.lsst.epochPoints = epochPts;
  showLsstVisitReview(oid, epochPts);
  // A range change reindexes detections. Only restore the same verified observation.
  const selected = state.lsst.selectedEpoch;
  const restoreIdx = selected?.oid === oid ? epochPts.findIndex(pt =>
    pt.dsid === selected.dsid && pt.band === selected.band && pt.mjd === selected.mjd) : -1;
  if (restoreIdx < 0) resetLsstEpochCutout();
  const hasNegative = epochPts.some(pt => pt.negative);
  const limits = visPts - epochPts.length;
  const stored = item.n_dia_sources;
  if (visPts && (limits || (Number.isSafeInteger(stored) && stored !== epochPts.length))) {
    const shown = epochPts.length.toLocaleString() + (epochPts.length === 1 ? ' detection' : ' detections');
    const extra = limits ? ` and ${limits.toLocaleString()} upper limit${limits === 1 ? '' : 's'}` : '';
    const archive = Number.isSafeInteger(stored) && stored !== epochPts.length
      ? ` The archive holds ${stored.toLocaleString()} detection${stored === 1 ? '' : 's'} across all dates.` : '';
    setText('lsstCountNote', `Showing ${shown}${extra}.${archive}`);
  }
  const note = document.getElementById('lsstNegativeFluxNote');
  if (note) {
    const hints = [];
    if (hasNegative) {
      hints.push(epochPts.every(pt => pt.negative)
        ? 'Every detection is fainter than the reference image. Diamonds mark these measurements.'
        : 'Diamonds mark measurements fainter than the reference image.');
      if (!fluxMode) hints.push('AB magnitude shows the size of the change.');
    }
    if (limits) hints.push('Open triangles mark upper limits.');
    if (fluxMode && omitted) hints.push(omitted + ' limits or points without signed flux are available in AB mag.');
    note.textContent = hints.join(' ');
    note.classList.toggle('hidden', !hints.length);
  }

  // Detect authentic Rubin seasonal gaps (>= 60 days between consecutive epochs)
  const gapShapes = [];
  const gapAnnots = [];
  if (visMjds.length >= 2) {
    visMjds.sort((a, b) => a - b);
    for (let i = 1; i < visMjds.length; i++) {
      const dm = visMjds[i] - visMjds[i - 1];
      if (dm >= 60.0) {
        gapShapes.push({
          type: 'rect', xref: 'x', yref: 'paper',
          x0: visMjds[i - 1], x1: visMjds[i], y0: 0, y1: 1,
          fillcolor: 'rgba(148, 163, 184, 0.075)',
          line: { width: 1, color: 'rgba(148, 163, 184, 0.16)', dash: 'dot' },
          layer: 'below',
        });
        gapAnnots.push({
          x: 0.5 * (visMjds[i - 1] + visMjds[i]), y: 0.06, xref: 'x', yref: 'paper',
          text: phone ? `${Math.round(dm)} d` : `Seasonal gap (${Math.round(dm)} d)`, showarrow: false,
          font: { size: 9.5, color: 'rgba(156, 163, 178, 0.7)', family: 'JetBrains Mono, monospace' },
        });
      }
    }
  }

  // Sort band traces by descending number of observations!
  const sortedBands = Object.entries(byBand)
    .sort((a, b) => (b[1].dx.length + b[1].ux.length) - (a[1].dx.length + a[1].ux.length))
    .map(([b]) => b);

  const traces = [];
  for (const b of sortedBands) {
    const g = byBand[b];
    const nB = g.dx.length + g.ux.length;
    const col = LSST_BAND_COLORS[b] || '#38BDF8';
    if (g.dx.length) {
      traces.push({
        type: 'scatter', mode: 'markers', name: `${b} (${nB})`,
        x: g.dx, y: g.dy, customdata: g.du,
        error_y: state.lsst.antaresShowErr ? { type: 'data', array: g.de, visible: true, thickness: 1.0, width: 0, color: `${col}66` } : undefined,
        marker: { color: col, size: 7, symbol: g.symbol, opacity: 0.94, line: { color: '#07080A', width: 0.5 } },
        hovertemplate: `<b>${b}</b> (${source})${phone ? '<br>' : ' · '}MJD <b>%{x:.6f}</b>${phone ? '<br>' : ' '}(%{customdata[0]} TAI)<br>%{customdata[3]} <b>%{y:.3f}</b> · <i>%{customdata[2]}</i><extra></extra>`,
      });
    }
    if (g.ux.length) {
      traces.push({
        type: 'scatter', mode: 'markers', name: `${b} lim`, showlegend: !g.dx.length,
        x: g.ux, y: g.uy, customdata: g.uu,
        marker: { color: col, size: 7.0, opacity: 0.70, symbol: 'triangle-down-open', line: { width: 1.2 } },
        hovertemplate: `<b>${b}</b> 5σ limit (${source})${phone ? '<br>' : ' · '}MJD <b>%{x:.3f}</b> (%{customdata} TAI)<br>Mag &gt; <b>%{y:.2f}</b><extra></extra>`,
      });
    }
  }

  setText('lsstObsCountBadge', `${visPts.toLocaleString()} plotted · ${sortedBands.length} band${sortedBands.length === 1 ? '' : 's'}`);
  if (!traces.length) {
    Plotly.react(plotEl, [], {
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: PLOTLY_FONT,
      annotations: [{ text: fluxMode && omitted ? 'No signed flux in this range · switch to AB mag' :
        rangeMode === '30d' ? 'No observations in the last 30 days — switch to Full history' : 'No photometry available for this object', showarrow: false, font: { color: '#9CA3B2', size: 12 } }],
    }, { displayModeBar: false, responsive: true });
    return;
  }

  Plotly.react(plotEl, traces, {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    margin: phone ? { l: 53, r: 12, t: 64, b: 42 } : { l: 58, r: 16, t: 24, b: 42 },
    font: PLOTLY_FONT,
    hoverlabel: PLOTLY_HOVERLABEL,
    // Preserve distinct times on a single night and while zooming into a longer series.
    xaxis: makeObsidianAxis('MJD (TAI)', {
      separatethousands: false, automargin: true, nticks: phone ? 3 : 8,
      tickformatstops: [
        { dtickrange: [null, .000001], value: '.9f' },
        { dtickrange: [.000001, .0001], value: '.6f' },
        { dtickrange: [.0001, .001], value: '.4f' },
        { dtickrange: [.001, .01], value: '.3f' },
        { dtickrange: [.01, .1], value: '.2f' },
        { dtickrange: [.1, null], value: '.1f' },
      ],
    }),
    yaxis: fluxMode
      ? makeObsidianAxis('Difference flux (nJy)', { autorange: true, zeroline: true, zerolinecolor: '#708198' })
      : makeObsidianAxis('AB magnitude of |ΔF|', { autorange: 'reversed' }),
    shapes: gapShapes,
    annotations: gapAnnots,
    legend: {
      orientation: 'h', ...(phone ? { y: 1.02, yanchor: 'bottom' } : { y: 1.15 }), x: 0, bgcolor: 'rgba(0,0,0,0)',
      font: { size: 10.5, color: '#9CA3B2', family: 'JetBrains Mono, monospace' },
    },
    hovermode: 'closest',
    ...(phone ? { dragmode: false } : {}),
  }, { responsive: true, displayModeBar: false, displaylogo: false });

  // Click any detection dot to view its exact per-epoch Rubin Science / Template / Difference cutouts
  if (restoreIdx >= 0) renderLsstEpochCutout(restoreIdx, { reuseStamps: state.lsst.selectedEpochIdx >= 0 });
  if (typeof plotEl.removeAllListeners === 'function') {
    plotEl.removeAllListeners('plotly_click');
    plotEl.removeAllListeners('plotly_hover');
    plotEl.removeAllListeners('plotly_unhover');
  }
  // One exact difference image after a deliberate hover. Bound speculation
  // across objects, skip touch/data saver and let normal clicks verify metadata.
  if (!phone && window.matchMedia?.('(hover: hover)').matches && !window.navigator?.connection?.saveData) {
    let timer;
    plotEl.on('plotly_unhover', () => clearTimeout(timer));
    plotEl.on('plotly_hover', evt => {
      clearTimeout(timer);
      const info = evt?.points?.[0]?.customdata;
      const p = Array.isArray(info) && epochPts[info[1]];
      if (!p?.dsid) return;
      timer = setTimeout(() => {
        if (!current() || document.hidden || state.lsst.epochPoints !== epochPts ||
            state.lsst.selectedEpoch?.dsid === p.dsid || Date.now() < (state.lsst.nextStampHint || 0)) return;
        state.lsst.nextStampHint = Date.now() + 10000;
        fetch('/api/v1/lsst/alerts/' + encodeURIComponent(oid) + '/cutout?kind=difference&dia_source_id=' + p.dsid,
          { priority: 'low', signal: state.lsst.antaresAbort.signal })
          .then(r => r.ok ? r.blob() : null).catch(() => {});
      }, 350);
    });
  }
  plotEl.on('plotly_click', (evt) => {
    if (!current() || state.lsst.epochPoints !== epochPts) return;
    const pt = evt?.points?.[0];
    if (!pt || !Array.isArray(pt.customdata)) return;
    const epIdx = Number(pt.customdata[1]);
    if (Number.isInteger(epIdx) && epIdx >= 0) {
      renderLsstEpochCutout(epIdx);
    }
  });
}

function renderLsstLightcurve(phot) {
  const el = document.getElementById('lsstLcPlot');
  const noticeEl = document.getElementById('lsstOutlierNotice');
  if (!el || typeof Plotly === 'undefined') return;

  const mjds = phot?.mjd || [];
  const bands = phot?.band || [];
  const fluxes = phot?.flux_fluxcal || phot?.flux || [];
  const errs = phot?.flux_err_fluxcal || phot?.flux_err || [];
  const dets = phot?.detected || [];

  // 1. Keep all Rubin Operations epochs (>= 2025-10-25 / MJD 60973.0)
  const postLsst = [];
  let maxAllMjd = -Infinity;
  for (let i = 0; i < mjds.length; i++) {
    const m = Number(mjds[i]);
    if (Number.isFinite(m) && m >= LSST_START_MJD) {
      postLsst.push(i);
      if (m > maxAllMjd) maxAllMjd = m;
    }
  }

  // 2. Apply user range selection (full / 30d / det) & forced-phot visibility
  const rangeMode = state.lsst.rangeMode || 'full';
  const showForced = state.lsst.showForced !== false && rangeMode !== 'det';
  const minWindowMjd = rangeMode === '30d' && Number.isFinite(maxAllMjd) ? (maxAllMjd - 30.0) : LSST_START_MJD;

  const validIdx = [];
  let minMjd = Infinity;
  let maxMjd = -Infinity;
  const visibleFluxes = [];

  for (const i of postLsst) {
    const m = Number(mjds[i]);
    const isDet = Boolean(dets[i]);
    if (m < minWindowMjd) continue;
    if (!isDet && !showForced) continue;
    const fl = Number(fluxes[i]);
    if (!Number.isFinite(fl)) continue;
    validIdx.push(i);
    visibleFluxes.push(fl);
    if (m < minMjd) minMjd = m;
    if (m > maxMjd) maxMjd = m;
  }

  if (!validIdx.length) {
    noticeEl?.classList.add('hidden');
    Plotly.react(el, [], {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: PLOTLY_FONT,
      annotations: [{
        text: 'No epochs in this range — switch back to Full history',
        showarrow: false,
        font: { color: '#9CA3B2', family: 'Plus Jakarta Sans, sans-serif', size: 12 },
      }],
    }, { displayModeBar: false, responsive: true });
    return;
  }

  // 3. Smart outlier distortion protection (prevents 1–3 extreme noisy spikes from flattening the curve, while keeping real peaks intact)
  let yRange = null;
  if (visibleFluxes.length >= 12) {
    const sortedFl = [...visibleFluxes].sort((a, b) => a - b);
    const nFl = sortedFl.length;
    const loRef = nFl >= 22 ? percentile(sortedFl, 0.05) : sortedFl[1];
    const hiRef = nFl >= 22 ? percentile(sortedFl, 0.95) : sortedFl[nFl - 2];
    const coreSpan = Math.max(80, hiRef - loRef);
    const fenceLo = loRef - coreSpan * 2.2;
    const fenceHi = hiRef + coreSpan * 2.2;
    const inliers = [];
    const outliers = [];
    for (const v of sortedFl) {
      if (v < fenceLo || v > fenceHi) outliers.push(v);
      else inliers.push(v);
    }

    const maxAllowedClip = Math.max(3, Math.floor(nFl * 0.05));
    if (outliers.length > 0 && outliers.length <= maxAllowedClip && inliers.length >= 8 && state.lsst.clipOutliers) {
      const inLo = inliers[0];
      const inHi = inliers[inliers.length - 1];
      const pad = Math.max(25, (inHi - inLo) * 0.14);
      const yLo = inLo - pad;
      const yHi = inHi + pad;
      const actuallyClipped = sortedFl.filter((v) => v < yLo || v > yHi);
      if (actuallyClipped.length > 0) {
        yRange = [yLo, yHi];
        const peakVal = Math.abs(actuallyClipped[actuallyClipped.length - 1]) >= Math.abs(actuallyClipped[0])
          ? actuallyClipped[actuallyClipped.length - 1]
          : actuallyClipped[0];
        setText('lsstOutlierText', `${actuallyClipped.length} extreme point${actuallyClipped.length === 1 ? '' : 's'} clipped (peak ${peakVal.toFixed(0)} FLUXCAL)`);
        noticeEl?.classList.remove('hidden');
      } else {
        noticeEl?.classList.add('hidden');
      }
    } else {
      noticeEl?.classList.add('hidden');
    }
  } else {
    noticeEl?.classList.add('hidden');
  }

  // 4. Detect seasonal Sun gaps (> 45 days) and annotate clearly
  const uniqueDays = [...new Set(validIdx.map((i) => Math.round(Number(mjds[i]) * 2) / 2))].sort((a, b) => a - b);
  const gapShapes = [];
  const gapAnnots = [];
  for (let k = 1; k < uniqueDays.length; k++) {
    const dt = uniqueDays[k] - uniqueDays[k - 1];
    if (dt >= 45) {
      const x0 = mjdToIso(uniqueDays[k - 1]);
      const x1 = mjdToIso(uniqueDays[k]);
      const xMid = mjdToIso(0.5 * (uniqueDays[k - 1] + uniqueDays[k]));
      gapShapes.push({
        type: 'rect',
        xref: 'x',
        yref: 'paper',
        x0, x1, y0: 0, y1: 1,
        fillcolor: 'rgba(255, 255, 255, 0.025)',
        line: { width: 0 },
        layer: 'below',
      });
      gapAnnots.push({
        x: xMid,
        y: 0.96,
        yref: 'paper',
        text: `Seasonal gap · ${(dt / 30.4).toFixed(1)} mo`,
        showarrow: false,
        font: { size: 10, color: '#8D96A6', family: 'JetBrains Mono, monospace' },
      });
    }
  }

  const byBand = {};
  for (const b of ['u', 'g', 'r', 'i', 'z', 'y']) {
    byBand[b] = { dx: [], dy: [], de: [], dm: [], fx: [], fy: [], fe: [], fm: [] };
  }
  for (const i of validIdx) {
    const b = String(bands[i]).toLowerCase();
    if (!byBand[b]) byBand[b] = { dx: [], dy: [], de: [], dm: [], fx: [], fy: [], fe: [], fm: [] };
    const m = Number(mjds[i]);
    const iso = mjdToIso(m);
    const fl = Number(fluxes[i]);
    const er = Number(errs[i] ?? 0);
    if (dets[i]) { byBand[b].dx.push(iso); byBand[b].dy.push(fl); byBand[b].de.push(er); byBand[b].dm.push(m.toFixed(2)); }
    else { byBand[b].fx.push(iso); byBand[b].fy.push(fl); byBand[b].fe.push(er); byBand[b].fm.push(m.toFixed(2)); }
  }

  // Sort band traces by descending observation count!
  const sortedBandEntries = Object.entries(byBand)
    .filter(([, g]) => g.dx.length + g.fx.length > 0)
    .sort((a, b) => (b[1].dx.length + b[1].fx.length) - (a[1].dx.length + a[1].fx.length));

  setText('lsstObsCountBadge', `${validIdx.length.toLocaleString()} obs · ${sortedBandEntries.length} band${sortedBandEntries.length === 1 ? '' : 's'}`);

  const traces = [];
  for (const [b, g] of sortedBandEntries) {
    const nB = g.dx.length + g.fx.length;
    const col = LSST_BAND_COLORS[b] || '#38BDF8';
    if (g.dx.length) {
      traces.push({
        type: 'scatter', mode: 'markers', name: `${b} (${nB})`,
        x: g.dx, y: g.dy, customdata: g.dm,
        error_y: state.lsst.showErr ? { type: 'data', array: g.de, visible: true, thickness: 0.9, width: 0, color: `${col}55` } : undefined,
        marker: { color: col, size: 5.5, opacity: 0.92, line: { color: '#07080A', width: 0.5 } },
        hovertemplate: `<b>${b}</b> detection · %{x|%Y-%m-%d %H:%M} UTC (MJD %{customdata})<br>Flux <b>%{y:.1f}</b> FLUXCAL<extra></extra>`,
      });
    }
    if (g.fx.length) {
      traces.push({
        type: 'scatter', mode: 'markers', name: `${b} (${nB})`, showlegend: !g.dx.length,
        x: g.fx, y: g.fy, customdata: g.fm,
        error_y: state.lsst.showErr ? { type: 'data', array: g.fe, visible: true, thickness: 0.75, width: 0, color: `${col}38` } : undefined,
        marker: { color: 'rgba(0,0,0,0)', size: 4.8, opacity: 0.52, symbol: 'circle-open', line: { color: col, width: 1.15 } },
        hovertemplate: `<b>${b}</b> forced phot · %{x|%Y-%m-%d %H:%M} UTC (MJD %{customdata})<br>Flux <b>%{y:.1f}</b> FLUXCAL<extra></extra>`,
      });
    }
  }

  Plotly.react(el, traces, {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    margin: { l: 58, r: 16, t: 24, b: 42 },
    font: PLOTLY_FONT,
    hoverlabel: PLOTLY_HOVERLABEL,
    xaxis: makeObsidianAxis(`${formatUtcDate(minMjd)} → ${formatUtcDate(maxMjd)} · ${validIdx.length.toLocaleString()} epochs (UTC)`, { type: 'date' }),
    yaxis: makeObsidianAxis('Signed DIA Flux (FLUXCAL)', {
      zeroline: true,
      zerolinecolor: 'rgba(255, 255, 255, 0.16)',
      ...(yRange ? { range: yRange } : {}),
    }),
    legend: {
      orientation: 'h',
      y: 1.15,
      x: 0,
      bgcolor: 'rgba(0,0,0,0)',
      font: { size: 10.5, color: '#9CA3B2', family: 'JetBrains Mono, monospace' },
    },
    shapes: gapShapes,
    annotations: gapAnnots,
    hovermode: 'closest',
  }, { responsive: true, displayModeBar: false, displaylogo: false });
}

function resetLsstLiveLookup() {
  // Stored selections and live lookups share the same inspector.
  state.lsst.selectAbort?.abort();
  state.lsst.pendingOid = null;
  state.lsst.liveChoice = null;
  const picker = document.getElementById('lsstLiveObjectId');
  if (picker) {
    picker.hidden = picker.disabled = true;
    picker.innerHTML = '';
  }
  const btn = document.getElementById('btnLsstLiveLookup');
  if (btn) { btn.disabled = false; btn.textContent = 'Fetch & classify live'; }
  document.getElementById('lsstLiveLookupBanner')?.classList.add('hidden');
}

function showLsstLivePrompt(oid, isAntares) {
  setText('lsstLiveLookupHint', `Fetch live Rubin photometry for ${oid} from ${isAntares ? 'NOIRLab ANTARES' : 'Fink'}`);
  document.getElementById('lsstLiveLookupBanner')?.classList.remove('hidden');
}

async function runLsstLiveLookup(explicitOid = null) {
  const inp = document.getElementById('globalLookupInput');
  const picker = document.getElementById('lsstLiveObjectId');
  const choice = explicitOid ? null : state.lsst.liveChoice;
  const selected = choice ? picker.value : null;
  if (choice && picker.disabled) return;
  if (choice && !choice.ids.includes(selected)) {
    picker.focus();
    return;
  }
  const oid = (explicitOid || choice?.locus || inp?.value || '').trim();
  const isAntares = /^ANT[A-Za-z0-9]{4,32}$/i.test(oid);
  if (!choice) resetLsstLiveLookup();
  if (!isAntares && !/^\d{6,24}$/.test(oid)) {
    showToast('Enter an ANTARES locus (ANT2026…) or numeric Rubin diaObjectId');
    return;
  }
  if (choice) picker.disabled = true;
  else showLsstLivePrompt(oid, isAntares);
  const ctrl = new AbortController();
  state.lsst.selectAbort = ctrl;
  const btn = document.getElementById('btnLsstLiveLookup');
  if (btn) { btn.disabled = true; btn.textContent = isAntares ? 'Fetching from ANTARES…' : 'Fetching from Fink…'; }
  try {
    const ep = isAntares
      ? `/api/v1/lsst/classify/antares-live/${encodeURIComponent(oid)}`
      : `/api/v1/lsst/classify/fink-live/${encodeURIComponent(oid)}`;
    const url = selected ? `${ep}?dia_object_id=${encodeURIComponent(selected)}` : ep;
    const res = await apiJson(url, { method: 'POST', signal: ctrl.signal });
    if (ctrl.signal.aborted) return;
    if (res.dia_object_ids != null) {
      const ids = res.dia_object_ids;
      if (!isAntares || selected || res.antares_locus_id !== oid || !Array.isArray(ids) ||
          ids.length < 2 || !ids.every(id => typeof id === 'string' && lsstSourceId(id)) ||
          new Set(ids).size !== ids.length) {
        throw new Error('Cannot verify the Rubin object IDs for this locus');
      }
      state.lsst.liveChoice = { locus: oid, ids };
      setText('lsstLiveLookupHint', `Choose one of ${ids.length} Rubin objects in ${oid}`);
      picker.innerHTML = '<option value="" disabled selected>Select a Rubin object ID</option>' +
        ids.map(id => `<option value="${id}">${id}</option>`).join('');
      picker.hidden = picker.disabled = false;
      picker.focus();
      return;
    }
    if (!res.score || typeof res.dia_object_id !== 'string' ||
        (selected && (res.dia_object_id !== selected || res.antares_locus_id !== oid))) {
      throw new Error('The classification does not match the requested object');
    }
    const lm = res.live_meta || {};
    const sc = res.score || {};
    const merged = {
      dia_object_id: res.dia_object_id,
      antares_locus_id: res.antares_locus_id || lm.antares_locus_id || '',
      fink_main_label: lm.fink_main_label || '',
      ra_deg: lm.ra, dec_deg: lm.dec, latest_mjd: lm.latest_mjd, first_mjd: lm.first_mjd,
      n_dia_sources: lm.n_dia_sources, n_forced_sources: lm.n_forced_sources,
      hostgal_photoz: lm.hostgal_photoz, hostgal_photoz_err: lm.hostgal_photoz_err,
      tns_name: lm.tns_name, tns_type: lm.tns_type,
      simbad_otype: lm.simbad_otype, vsx_type: lm.vsx_type, gaia_name: lm.gaia_name,
      fink_tag: isAntares ? 'antares:live_lookup' : 'live_lookup',
      ...sc,
    };
    markLsstSelection(res.dia_object_id);
    state.lsst.currentItem = merged;
    state.lsst.currentPhot = res.photometry || {};
    if (rubinPhone() && state.activeView === 'lsst') {
      const url = new URL(window.location.href);
      url.searchParams.set('view', 'lsst');
      url.searchParams.set('oid', merged.dia_object_id);
      window.history.replaceState({}, '', url.toString());
      showRubinPhoneDetail();
    }
    renderLsstInspector(merged, res.photometry || {});
    resetLsstLiveLookup();
    const { cls, prob } = rubinPrediction(merged);
    showToast(`Rubin ${res.dia_object_id} · ${rubinDisplay(merged, cls).label || `${cls} (${rubinScoreLabel(prob)})`}`);
  } catch (err) {
    if (!ctrl.signal.aborted) showToast(`Could not classify ${selected || oid} (${err.message})`);
  } finally {
    if (!ctrl.signal.aborted) {
      if (choice) picker.disabled = false;
      if (btn) { btn.disabled = false; btn.textContent = state.lsst.liveChoice ? 'Classify selected object' : 'Fetch & classify live'; }
    }
  }
}

async function pollLsstFink() {
  const btn = document.getElementById('btnLsstPoll');
  if (btn) { btn.disabled = true; btn.textContent = 'Syncing…'; }
  try {
    const res = await apiJson('/api/v1/lsst/refresh', { method: 'POST' });
    skyMap.expires = 0;
    await refreshLsstStatus();
    await refreshLsstAlerts({ skipAutoSelect: true });
    const tot = Number(res.total_objects ?? state.lsst.total ?? 0).toLocaleString();
    if (res.scored > 0) {
      showToast(`Synced +${res.scored} new Rubin alerts (${tot} total live)`);
    } else if (res.status === 'polling_in_progress') {
      showToast(`Background backfill running (${tot} live Rubin alerts loaded)`);
    } else {
      showToast(`Rubin stream up to date (${tot} live alerts)`);
    }
  } catch (err) {
    // Always refresh local view even if upstream refresh rate-limited
    await refreshLsstStatus().catch(() => {});
    await refreshLsstAlerts({ skipAutoSelect: true }).catch(() => {});
    showToast(`Refreshed view (${err.message})`);
  } finally {
    if (btn) { btn.disabled = false; btn.innerHTML = `${ICON_REFRESH}<span>Sync</span>`; }
  }
}

function startLsstStatusHeartbeat() {
  if (state.lsst.heartbeatTimer) return;
  state.lsst.heartbeatTimer = setInterval(() => {
    if (state.activeView === 'lsst' && !document.hidden) {
      refreshLsstStatus().catch(() => {});
    }
  }, 45000);
}

async function initLsstView({ skipAutoSelect = false } = {}) {
  try {
    refreshLsstStatus().catch(() => setText('lsstHeaderSync', 'Status unavailable'));
    startLsstStatusHeartbeat();
    await refreshLsstAlerts({ skipAutoSelect });
    state.lsst.loaded = true;
  } catch (err) {
    showToast(`LSST load error: ${err.message}`);
  }
}

// Start the chart library alongside the first view that can actually plot.
// The map, API and object list are usable without waiting for a third party.
let plotsLoading = false;
function loadCharts() {
  if (window.Plotly || plotsLoading || !document.head) return;
  plotsLoading = true;
  const script = document.createElement('script');
  script.src = 'https://cdn.plot.ly/plotly-2.35.2.min.js';
  script.onerror = () => {
    plotsLoading = false;
    showToast('Charts unavailable. Reopen the view to retry.');
  };
  script.onload = () => {
    plotsLoading = false;
    if (state.activeView === 'lsst' && !state.lsst.pendingOid) renderLsstCharts();
    if (state.activeView === 'stream' && state.currentDetail && state.currentLc) renderInspectorLightcurveView();
    if (state.activeView === 'simulator' && state.lastSimResult) {
      if (state.lastSimSurvey === 'lsst') renderSimLsstResults(state.lastSimResult);
      else renderSimLightcurveView();
    }
  };
  document.head.appendChild(script);
}

let romanImportAttempt = 0;
function switchView(name, { skipLsstAutoSelect = false } = {}) {
  if ((name === 'lsst' && !rubinPhoneList()) || name === 'stream' || name === 'simulator') loadCharts();
  const previous = state.activeView;
  if (name !== 'lsst') {
    state.lsst.probCurveAbort?.abort();
    state.lsst.replayPreview = null;
    state.lsst.antaresAbort?.abort();
  }
  state.activeView = name;
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.view === name));
  document.getElementById('view-roman')?.classList.toggle('hidden', name !== 'roman');
  document.getElementById('view-stream')?.classList.toggle('hidden', name !== 'stream');
  document.getElementById('view-lsst')?.classList.toggle('hidden', name !== 'lsst');
  document.getElementById('view-skymap')?.classList.toggle('hidden', name !== 'skymap');
  document.getElementById('view-simulator')?.classList.toggle('hidden', name !== 'simulator');
  document.getElementById('view-api')?.classList.toggle('hidden', name !== 'api');

  // Archive navigation never controls the replay clock.
  document.getElementById('lsstHeaderStatus')?.classList.toggle('hidden', name !== 'lsst');
  document.getElementById('replayControls')?.classList.add('hidden');

  if (previous === 'roman' && name !== 'roman') {
    const url = new URL(location.href);
    url.searchParams.delete('star');
    url.searchParams.delete('exp');
    url.searchParams.set('view', name);
    history.replaceState({}, '', url);
  }
  if (name === 'roman') {
    const root = document.getElementById('view-roman');
    if (!root) return;
    const url = new URL(location.href);
    url.searchParams.delete('oid');
    url.searchParams.set('view', 'roman');
    history.replaceState({}, '', url);
    // Browsers remember failed module downloads for the lifetime of this page.
    const retryQuery = romanImportAttempt ? '&retry=' + romanImportAttempt : '';
    return import('/static/roman-archive.js?v=2' + retryQuery)
      .then(module => { if (state.activeView === 'roman') return module.openArchive(root); })
      .catch(() => {
        romanImportAttempt++;
        root.textContent = 'Roman archive unavailable. ';
        const retry = document.createElement('button');
        retry.className = 'btn btn-ghost';
        retry.textContent = 'Retry';
        retry.onclick = () => switchView('roman');
        root.append(retry);
      });
  }
  if (name === 'lsst') {
    if (rubinPhone() && (skipLsstAutoSelect || previous === 'lsst')) returnRubinQueue();
    if (skipLsstAutoSelect && previous === 'skymap') {
      // Never present the last object's plots as the result of a map click.
      document.getElementById('lsstInspectorContent')?.classList.add('hidden');
      document.getElementById('lsstInspectorEmpty')?.classList.remove('hidden');
    }
    if (!skipLsstAutoSelect && previous !== 'lsst' && state.lsst.currentItem) {
      document.getElementById('lsstInspectorEmpty')?.classList.add('hidden');
      document.getElementById('lsstInspectorContent')?.classList.remove('hidden');
      renderLsstCharts();
    }
    if (!state.lsst.loaded) return initLsstView({ skipAutoSelect: skipLsstAutoSelect });
    if (!rubinPhone() && !skipLsstAutoSelect && !state.lsst.currentItem && !state.lsst.pendingOid && state.lsst.alerts.length) {
      selectLsstObject(state.lsst.alerts[0].dia_object_id);
    }
    return;
  }
  if (name === 'stream') {
    if (!state.alerts.length) {
      refreshAlerts().catch(() => {});
    } else if (!state.selectedOid) {
      selectStar(state.alerts[0].oid, { silentMissing: true }).catch(() => {});
    } else if (state.currentDetail && state.currentLc) {
      renderInspectorLightcurveView();
    }
    return;
  }
  if (name === 'skymap') renderSkymap();
  if (name === 'simulator') initSimulatorLab();
}

async function stepReplay() {
  if (state.stepping) return;
  state.stepping = true;
  const btn = document.getElementById('btnStep');
  btn.disabled = true;
  try {
    const res = await apiJson('/api/v1/replay/step', { method: 'POST', headers: getAuthHeaders() });
    await refreshStatus();
    await refreshAlerts();
    if (res.season_complete) {
      stopAutoPlay();
      showToast('72-day Roman season complete!');
    } else {
      showToast(`Day ${Number(res.day_hi).toFixed(1)}: scored ${res.n_events_updated} stars in ${Number(res.inference_ms).toFixed(0)} ms`);
    }
  } catch (err) {
    stopAutoPlay();
    showToast(`Step failed: ${err.message}`);
  } finally {
    state.stepping = false;
    btn.disabled = Number(state.status?.current_day || 0) >= 72.0;
  }
}

function stopAutoPlay() {
  state.autoPlayActive = false;
  if (state.autoPlayTimer) { clearTimeout(state.autoPlayTimer); state.autoPlayTimer = null; }
  const b = document.getElementById('btnAutoPlay');
  b.innerHTML = `${ICON_PLAY}<span>Play</span>`;
  b.classList.remove('btn-active');
}

async function autoPlayLoop() {
  if (!state.autoPlayActive) return;
  await stepReplay();
  if (state.autoPlayActive && Number(state.status?.current_day || 0) < 72.0) {
    state.autoPlayTimer = setTimeout(autoPlayLoop, 1800);
  }
}

function toggleAutoPlay() {
  if (state.autoPlayActive) { stopAutoPlay(); return; }
  state.autoPlayActive = true;
  const b = document.getElementById('btnAutoPlay');
  b.innerHTML = `${ICON_PAUSE}<span>Pause</span>`;
  b.classList.add('btn-active');
  autoPlayLoop();
}

async function runLiveXmatch() {
  const reqOid = state.selectedOid;
  if (!reqOid) return;
  const btn = document.getElementById('btnRunXmatch');
  btn.disabled = true;
  btn.textContent = 'Querying TAP…';
  try {
    const res = await apiJson(`/api/v1/alerts/${encodeURIComponent(reqOid)}/xmatch`, {
      method: 'POST', headers: getAuthHeaders(),
    });
    if (state.selectedOid === reqOid) renderXmatchCards(res.matches || []);
    showToast(`Cross-match ${res.cached ? '(cached)' : 'complete'} for ${reqOid}: ${res.summary}`);
    await refreshAlerts();
  } catch (err) {
    showToast(`Cross-match failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Run Cross-Match';
  }
}

/* ---------------------------------------------------------------------- Wire UI Events */
function wireEvents() {
  wireRubinPhone();
  document.querySelectorAll('.tab').forEach((t) => t.addEventListener('click', () => switchView(t.dataset.view)));

  document.querySelectorAll('#tierPills .queue-pill').forEach((p) => {
    p.addEventListener('click', () => { setActiveTier(p.dataset.tier); refreshAlerts(); });
  });
  document.getElementById('romanClassSelect').addEventListener('change', (e) => {
    setActiveTier(e.target.value || 'ALERTS');
    refreshAlerts();
  });

  document.getElementById('btnUnvettedOnly').addEventListener('click', (e) => {
    state.vettingFilter = state.vettingFilter === 'UNVETTED' ? 'ALL' : 'UNVETTED';
    e.currentTarget.classList.toggle('active', state.vettingFilter === 'UNVETTED');
    refreshAlerts();
  });

  document.getElementById('sortSelect').addEventListener('change', (e) => {
    state.sort = e.target.value;
    refreshAlerts({ forceSelectFirst: true });
  });
  document.getElementById('btnOpenRomanArchive')?.addEventListener('click', () => switchView('roman'));
  document.getElementById('btnGoRomanSim')?.addEventListener('click', () => {
    state.simMode = 'presets';
    state.simSurvey = 'roman';
    document.querySelectorAll('#simModeTabs .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.simMode === 'presets'));
    document.getElementById('simPresetsPane')?.classList.remove('hidden');
    document.getElementById('simUploadPane')?.classList.add('hidden');
    switchView('simulator');
    syncSimSurveyTabs();
    if (state.simPresets) {
      renderSimPresetCards();
      selectSimPreset(state.simType);
      runSimPreview();
    }
  });

  let searchDebounce = null;
  document.getElementById('searchInput').addEventListener('input', (e) => {
    state.search = e.target.value;
    clearTimeout(searchDebounce);
    searchDebounce = setTimeout(refreshAlerts, 200);
  });

  let sliderDebounce = null;
  document.getElementById('minPSlider').addEventListener('input', (e) => {
    state.minPNonpspl = parseFloat(e.target.value);
    document.getElementById('minPVal').textContent = state.minPNonpspl.toFixed(2);
    clearTimeout(sliderDebounce);
    sliderDebounce = setTimeout(refreshAlerts, 150);
  });

  document.getElementById('truthToggle').addEventListener('change', (e) => { state.includeTruth = e.target.checked; refreshAlerts(); });

  // Roman inspector plot controls
  document.querySelectorAll('#inspLcModeTabs .seg-btn').forEach((b) => {
    b.addEventListener('click', () => setInspLcMode(b.dataset.lcMode));
  });
  document.querySelectorAll('#inspMagScale .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.inspMagScale = b.dataset.scale;
      document.querySelectorAll('#inspMagScale .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.scale === state.inspMagScale));
      renderInspectorLightcurveView();
    });
  });
  document.getElementById('btnInspErrBars').addEventListener('click', (e) => {
    state.inspShowErr = !state.inspShowErr;
    e.currentTarget.classList.toggle('active', state.inspShowErr);
    renderInspectorLightcurveView();
  });
  document.querySelectorAll('#inspBandToggles .band-chip').forEach((b) => {
    b.addEventListener('click', () => {
      const band = b.dataset.band;
      state.inspBands[band] = !state.inspBands[band];
      b.classList.toggle('active', state.inspBands[band]);
      renderInspectorLightcurveView();
    });
  });
  document.getElementById('inspPeriodInput').addEventListener('change', (e) => {
    const v = parseFloat(e.target.value);
    if (Number.isFinite(v) && v >= 0.04) { state.inspPeriod = v; renderInspectorLightcurveView(); }
  });
  document.getElementById('btnInspHalfP').addEventListener('click', () => {
    state.inspPeriod = Math.max(0.04, state.inspPeriod * 0.5);
    document.getElementById('inspPeriodInput').value = state.inspPeriod.toFixed(4);
    renderInspectorLightcurveView();
  });
  document.getElementById('btnInspDoubleP').addEventListener('click', () => {
    state.inspPeriod = Math.min(72.0, state.inspPeriod * 2.0);
    document.getElementById('inspPeriodInput').value = state.inspPeriod.toFixed(4);
    renderInspectorLightcurveView();
  });
  document.getElementById('btnRomanCopyCoords').addEventListener('click', async () => {
    const ev = state.currentDetail?.event;
    if (!ev || ev.ra_deg == null || ev.dec_deg == null) return;
    const txt = `${Number(ev.ra_deg).toFixed(6)}, ${Number(ev.dec_deg).toFixed(6)}`;
    try { await navigator.clipboard.writeText(txt); showToast(`Copied coordinates: ${txt}`); }
    catch { showToast(txt); }
  });

  // Collaborator vetting controls
  const savedRev = localStorage.getItem('roman_binml_reviewer');
  if (savedRev) document.getElementById('vetReviewerInput').value = savedRev;
  document.querySelectorAll('#vetDispPills .vet-pill').forEach((p) => {
    p.addEventListener('click', () => {
      state.selectedDisp = p.dataset.disp;
      document.querySelectorAll('#vetDispPills .vet-pill').forEach((x) => x.classList.toggle('active', x.dataset.disp === state.selectedDisp));
    });
  });
  document.getElementById('btnSubmitVet').addEventListener('click', submitVetting);

  // Aladin FOV + Survey + Lazy Drawer Initialization
  document.getElementById('romanSkyDrawer').addEventListener('toggle', (e) => {
    if (e.currentTarget.open && state.currentDetail?.event) {
      renderAladinCutout(state.currentDetail.event.ra_deg, state.currentDetail.event.dec_deg);
    }
  });
  document.querySelectorAll('#aladinFovGroup .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.aladinFov = parseFloat(b.dataset.fov);
      document.querySelectorAll('#aladinFovGroup .seg-btn').forEach((x) => x.classList.toggle('active', x === b));
      if (state.currentDetail) renderAladinCutout(state.currentDetail.event.ra_deg, state.currentDetail.event.dec_deg);
    });
  });
  document.getElementById('aladinSurvey').addEventListener('change', () => {
    if (state.currentDetail) renderAladinCutout(state.currentDetail.event.ra_deg, state.currentDetail.event.dec_deg);
  });

  // Simulator Lab & CSV Upload controls
  document.querySelectorAll('#simModeTabs .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.simMode = b.dataset.simMode;
      document.querySelectorAll('#simModeTabs .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.simMode === state.simMode));
      document.getElementById('simPresetsPane').classList.toggle('hidden', state.simMode !== 'presets');
      document.getElementById('simUploadPane').classList.toggle('hidden', state.simMode !== 'upload');
      if (state.simMode === 'presets' && (state.simLsstPresets || state.simPresets) && !state.lastSimResult) {
        runSimPreview();
      }
    });
  });
  document.querySelectorAll('#simSurveyTabs .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.simSurvey = b.dataset.simSurvey;
      syncSimSurveyTabs();
      renderSimPresetCards();
      selectSimPreset(activeSimPresetKey());
      runSimPreview();
    });
  });
  document.querySelectorAll('#simSeasonFilterTabs .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.simSeasonFilter = b.dataset.seasonFilter || 'all';
      syncSimSurveyTabs();
      renderSimPresetCards();
      const firstCard = document.querySelector('#simPresetCards .preset-card');
      const curStillVisible = Boolean(document.querySelector(`#simPresetCards .preset-card[data-sim-type="${CSS.escape(activeSimPresetKey())}"]`));
      if (!curStillVisible && firstCard) {
        selectSimPreset(firstCard.dataset.simType);
        runSimPreview();
      }
    });
  });
  document.querySelectorAll('#simLcModeTabs .seg-btn').forEach((b) => {
    b.addEventListener('click', () => setSimLcMode(b.dataset.simLcMode));
  });
  document.querySelectorAll('#simMagScale .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.simMagScale = b.dataset.simScale;
      document.querySelectorAll('#simMagScale .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.simScale === state.simMagScale));
      renderSimLightcurveView();
    });
  });
  document.getElementById('btnSimErrBars').addEventListener('click', (e) => {
    state.simShowErr = !state.simShowErr;
    e.currentTarget.classList.toggle('active', state.simShowErr);
    if (state.lastSimSurvey === 'lsst' && state.lastSimResult) renderSimLsstResults(state.lastSimResult);
    else renderSimLightcurveView();
  });
  document.querySelectorAll('#simBandToggles .band-chip').forEach((b) => {
    b.addEventListener('click', () => {
      const band = b.dataset.simBand;
      state.simBands[band] = !state.simBands[band];
      b.classList.toggle('active', state.simBands[band]);
      renderSimLightcurveView();
    });
  });
  document.getElementById('simPeriodInput').addEventListener('change', (e) => {
    const v = parseFloat(e.target.value);
    if (Number.isFinite(v) && v >= 0.04) { state.simPeriod = v; renderSimLightcurveView(); }
  });
  document.getElementById('btnSimHalfP').addEventListener('click', () => {
    state.simPeriod = Math.max(0.04, state.simPeriod * 0.5);
    document.getElementById('simPeriodInput').value = state.simPeriod.toFixed(4);
    renderSimLightcurveView();
  });
  document.getElementById('btnSimDoubleP').addEventListener('click', () => {
    state.simPeriod = Math.min(72.0, state.simPeriod * 2.0);
    document.getElementById('simPeriodInput').value = state.simPeriod.toFixed(4);
    renderSimLightcurveView();
  });

  // Dropzone file loading
  const dz = document.getElementById('csvDropzone');
  const readFileObj = (file) => {
    if (!file) return;
    state.uploadFilename = file.name;
    const reader = new FileReader();
    reader.onload = () => {
      document.getElementById('csvTextarea').value = String(reader.result || '');
      document.getElementById('uploadFileStatus').textContent = `Loaded ${file.name}`;
      classifyUploadedCsv();
    };
    reader.readAsText(file);
  };
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', (e) => {
    e.preventDefault();
    dz.classList.remove('dragover');
    if (e.dataTransfer?.files?.length) readFileObj(e.dataTransfer.files[0]);
  });
  document.getElementById('csvFileInput').addEventListener('change', (e) => {
    if (e.target.files?.length) readFileObj(e.target.files[0]);
  });
  document.getElementById('csvTextarea').addEventListener('input', () => {
    state.uploadFilename = 'pasted.csv';
    document.getElementById('uploadFileStatus').classList.remove('status-error');
  });
  document.getElementById('btnLoadSampleCsv').addEventListener('click', loadSampleTransitCsv);
  document.getElementById('btnLoadSampleLsstCsv').addEventListener('click', loadSampleLsstCsv);
  document.getElementById('btnClassifyUpload').addEventListener('click', classifyUploadedCsv);

  // Replay & Misc buttons
  document.getElementById('btnStep').addEventListener('click', stepReplay);
  document.getElementById('btnAutoPlay').addEventListener('click', toggleAutoPlay);
  document.getElementById('btnReset').addEventListener('click', async () => {
    stopAutoPlay();
    const btn = document.getElementById('btnReset');
    btn.disabled = true;
    try {
      showToast('Resetting 72-day season to Day 16…');
      await apiJson('/api/v1/replay/reset?bootstrap_days=16', { method: 'POST', headers: getAuthHeaders() });
      state.selectedOid = null;
      const u = new URL(window.location.href);
      u.searchParams.delete('oid');
      window.history.replaceState({}, '', u.toString());
      await refreshStatus();
      await refreshAlerts();
    } catch (err) {
      showToast(`Reset failed: ${err.message}`);
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById('btnRunXmatch').addEventListener('click', runLiveXmatch);
  wireSkyMap();

  document.getElementById('btnShareLink').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(window.location.href); showToast('Shareable star link copied!'); }
    catch { showToast(window.location.href); }
  });
  document.getElementById('btnCopySnippet').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(document.getElementById('pythonSnippet').textContent); showToast('Python API snippet copied!'); }
    catch { showToast('Copy failed'); }
  });
  document.getElementById('btnCopyAtom').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(document.getElementById('subAtomUrl').value); showToast('Atom/RSS feed URL copied!'); }
    catch { showToast('Copy failed'); }
  });
  document.getElementById('btnCopyJson').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(document.getElementById('subJsonUrl').value); showToast('JSON feed URL copied!'); }
    catch { showToast('Copy failed'); }
  });

  document.getElementById('btnSimPreview').addEventListener('click', runSimPreview);
  document.getElementById('btnSimInject').addEventListener('click', injectSimulatedStar);
  document.getElementById('btnSimRandomSeed').addEventListener('click', () => {
    state.simSeed = Math.floor(Math.random() * 900000) + 100000;
    runSimPreview();
  });

  // Live Rubin / LSST view controls
  document.querySelectorAll('#lsstPriorMode .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.lsst.priorMode = b.dataset.prior;
      syncRubinOpinionFilter();
      if (state.lsst.status?.alerts) renderRubinCounts(state.lsst.status.alerts);
      document.querySelectorAll('#lsstPriorMode .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.prior === state.lsst.priorMode));
      refreshLsstAlerts({ skipAutoSelect: true });
      if (state.lsst.currentItem) renderLsstInspector(state.lsst.currentItem, state.lsst.currentPhot || {});
    });
  });

  document.querySelectorAll('#lsstClassPills .queue-pill').forEach((p) => {
    p.addEventListener('click', () => {
      const v = p.dataset.lcls;
      if (v === '__FRESH_SN__') {
        state.lsst.freshSnOnly = !state.lsst.freshSnOnly;
        state.lsst.oodOnly = false;
        state.lsst.tnsOnly = false;
        document.querySelectorAll('#lsstClassPills .queue-pill').forEach((x) => {
          x.classList.toggle('active', x.dataset.lcls === '__FRESH_SN__' && state.lsst.freshSnOnly);
        });
        if (state.lsst.freshSnOnly) {
          state.lsst.classFilter = '';
          state.lsst.domain = '';
          state.lsst.sort = 'latest_mjd';
          const clsSel = document.getElementById('lsstClassSelect');
          if (clsSel) { clsSel.value = ''; clsSel.classList.remove('active'); }
          const sortSel = document.getElementById('lsstSortSelect');
          if (sortSel) sortSel.value = 'latest_mjd';
          document.querySelectorAll('#lsstDomainGroup .seg-btn').forEach((x) => {
            x.classList.toggle('active', (x.dataset.domain || '') === '');
          });
        }
      } else if (v === '__OOD__') {
        state.lsst.oodOnly = !state.lsst.oodOnly;
        state.lsst.tnsOnly = false;
        state.lsst.freshSnOnly = false;
        document.querySelectorAll('#lsstClassPills .queue-pill').forEach((x) => {
          x.classList.toggle('active', x.dataset.lcls === '__OOD__' && state.lsst.oodOnly);
        });
        if (state.lsst.oodOnly) {
          state.lsst.classFilter = '';
          const clsSel = document.getElementById('lsstClassSelect');
          if (clsSel) { clsSel.value = ''; clsSel.classList.remove('active'); }
        }
      } else {
        state.lsst.oodOnly = false;
        state.lsst.tnsOnly = false;
        state.lsst.freshSnOnly = false;
        state.lsst.classFilter = (v && !v.startsWith('__')) ? v : '';
      }
      state.lsst.limit = 200;
      syncLsstLegendHighlight();
      refreshLsstAlerts({ forceSelectFirst: true });
    });
  });

  document.querySelectorAll('#lsstDomainGroup .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.lsst.domain = b.dataset.domain || '';
      state.lsst.classFilter = '';
      state.lsst.freshSnOnly = false;
      document.querySelectorAll('#lsstClassPills .queue-pill[data-lcls="__FRESH_SN__"]').forEach((x) => x.classList.remove('active'));
      const clsSel = document.getElementById('lsstClassSelect');
      if (clsSel) { clsSel.value = ''; clsSel.classList.remove('active'); }
      document.querySelectorAll('#lsstDomainGroup .seg-btn').forEach((x) => {
        x.classList.toggle('active', (x.dataset.domain || '') === state.lsst.domain);
      });
      state.lsst.limit = 200;
      syncLsstLegendHighlight();
      refreshLsstAlerts({ forceSelectFirst: true });
    });
  });

  document.getElementById('lsstClassSelect').addEventListener('change', (e) => {
    const val = e.target.value;
    e.currentTarget.classList.toggle('active', Boolean(val));
    state.lsst.classFilter = val;
    state.lsst.domain = '';
    state.lsst.oodOnly = false;
    state.lsst.tnsOnly = false;
    state.lsst.freshSnOnly = false;
    state.lsst.limit = 200;
    document.querySelectorAll('#lsstDomainGroup .seg-btn').forEach((x) => {
      x.classList.toggle('active', (x.dataset.domain || '') === '');
    });
    document.querySelectorAll('#lsstClassPills .queue-pill').forEach((x) => {
      x.classList.remove('active');
    });
    syncLsstLegendHighlight();
    refreshLsstAlerts({ forceSelectFirst: true });
  });

  document.getElementById('btnLsstClassLegend')?.addEventListener('click', () => toggleLsstClassLegend());
  document.getElementById('btnCloseLsstClassLegend')?.addEventListener('click', () => toggleLsstClassLegend(false));
  document.getElementById('btnLsstOpenLegendFromProbs')?.addEventListener('click', () => {
    if (rubinPhone()) {
      returnRubinQueue({ focus: false });
      const filters = document.getElementById('phoneRubinFilters');
      if (filters.getAttribute('aria-expanded') !== 'true') filters.click();
    }
    toggleLsstClassLegend(true);
    document.getElementById('lsstClassLegendPanel')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  });

  document.getElementById('lsstSortSelect').addEventListener('change', (e) => {
    state.lsst.sort = e.target.value;
    state.lsst.limit = 200;
    refreshLsstAlerts({ forceSelectFirst: true });
  });

  document.getElementById('lsstLiveLookupBanner')?.addEventListener('submit', (e) => {
    e.preventDefault();
    return runLsstLiveLookup();
  });
  document.getElementById('btnLsstPoll')?.addEventListener('click', pollLsstFink);

  // Unified global search pill: live filter + ID lookup + TNS + RA, Dec coordinate search
  let lsstSearchTimer = null;
  const globalLookupInp = document.getElementById('globalLookupInput');
  globalLookupInp?.addEventListener('input', (e) => {
    resetLsstLiveLookup();
    if (rubinPhone() && state.activeView === 'lsst') returnRubinQueue({ focus: false });
    const val = e.target.value;
    state.lsst.search = val;
    state.lsst.limit = 200;
    const trimmed = val.trim();
    const isAnt = /^ANT[A-Za-z0-9]{6,32}$/i.test(trimmed);
    const isId = isAnt || /^\d{10,24}$/.test(trimmed);
    if (isId) showLsstLivePrompt(trimmed, isAnt);
    if (state.activeView === 'lsst') {
      clearTimeout(lsstSearchTimer);
      lsstSearchTimer = setTimeout(() => refreshLsstAlerts({ skipAutoSelect: true }), 200);
    }
  });
  document.getElementById('globalLookupForm')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    resetLsstLiveLookup();
    const q = (globalLookupInp?.value || '').trim();
    if (!q) {
      state.lsst.search = '';
      if (state.activeView === 'lsst') await refreshLsstAlerts({ forceSelectFirst: true });
      return;
    }
    if (state.activeView !== 'lsst') {
      await switchView('lsst', { skipLsstAutoSelect: true });
      if (globalLookupInp.value.trim() !== q) return;
    }
    const isAnt = /^ANT[A-Za-z0-9]{4,32}$/i.test(q);
    const isNumId = /^\d{6,24}$/.test(q);
    if (isAnt || isNumId) {
      // A local search can match only one member of a multi-object locus.
      // The live endpoint returns all verified choices before classification.
      if (isNumId) {
        try {
          await selectLsstObject(q, { throwOnError: true, openDetail: true });
          if (globalLookupInp.value.trim() === q && state.lsst.currentItem?.dia_object_id === q) {
            showToast(`Opened Rubin object ${q}`);
          }
          return;
        } catch (_) {
          if (globalLookupInp.value.trim() !== q) return;
        }
      }
      await runLsstLiveLookup(q);
      return;
    }
    state.lsst.search = q;
    state.lsst.limit = 200;
    await refreshLsstAlerts({ forceSelectFirst: true });
  });

  // In-flow Observation Cutout Mode (Sky / Rubin Sci / Template / Difference)
  document.querySelectorAll('#lsstCutoutModeTabs .obs-mini-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.lsst.cutoutMode = b.dataset.cutoutMode || 'sky';
      if (state.lsst.currentItem) renderLsstCutout(state.lsst.currentItem);
    });
  });

  // ANTARES Light Curve controls (Full history / Last 30d, ±1σ, Refresh)
  document.querySelectorAll('#lsstUnits .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.lsst.graphUnit = b.dataset.lsstUnit;
      document.querySelectorAll('#lsstUnits .seg-btn').forEach((x) => {
        const active = x.dataset.lsstUnit === state.lsst.graphUnit;
        x.classList.toggle('active', active);
        x.setAttribute('aria-pressed', String(active));
      });
      renderLsstActiveGraph();
    });
  });
  document.querySelectorAll('#lsstRangeTabs .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      state.lsst.rangeMode = b.dataset.lsstRange || 'full';
      document.querySelectorAll('#lsstRangeTabs .seg-btn').forEach((x) => {
        x.classList.toggle('active', x.dataset.lsstRange === state.lsst.rangeMode);
        x.setAttribute('aria-pressed', String(x.dataset.lsstRange === state.lsst.rangeMode));
      });
      if (state.lsst.currentItem) renderLsstAntaresGraph(state.lsst.currentItem);
    });
  });
  document.getElementById('btnLsstAntaresErrBars')?.addEventListener('click', (e) => {
    state.lsst.antaresShowErr = !state.lsst.antaresShowErr;
    e.currentTarget.classList.toggle('active', state.lsst.antaresShowErr);
    if (state.lsst.currentItem) renderLsstAntaresGraph(state.lsst.currentItem);
  });
  document.getElementById('btnLsstGraphRefresh')?.addEventListener('click', () => {
    if (state.lsst.currentItem) renderLsstAntaresGraph(state.lsst.currentItem, { forceRefresh: true });
  });
  document.getElementById('btnLsstOpenEpochCutouts')?.addEventListener('click', () => {
    const pts = state.lsst.epochPoints || [];
    for (let i = pts.length - 1; i >= 0; i--) {
      if (pts[i].dsid) return renderLsstEpochCutout(i);
    }
    showToast('No detection with a source ID is available');
  });
  document.getElementById('btnLsstRunXmatch')?.addEventListener('click', () => runLsstXmatch());
  document.getElementById('btnLsstEpochPrev')?.addEventListener('click', () => {
    if (state.lsst.selectedEpochIdx > 0) renderLsstEpochCutout(state.lsst.selectedEpochIdx - 1);
  });
  document.getElementById('btnLsstEpochNext')?.addEventListener('click', () => {
    const pts = state.lsst.epochPoints || [];
    if (state.lsst.selectedEpochIdx >= 0 && state.lsst.selectedEpochIdx < pts.length - 1) {
      renderLsstEpochCutout(state.lsst.selectedEpochIdx + 1);
    }
  });
  document.getElementById('btnLsstEpochClose')?.addEventListener('click', () => {
    resetLsstEpochCutout();
    const plotEl = document.getElementById('lsstLcPlot');
    if (plotEl && window.Plotly && plotEl.layout) {
      const baseShapes = (plotEl.layout.shapes || []).filter((sh) => !sh._isEpochCursor);
      Plotly.relayout(plotEl, { shapes: baseShapes });
    }
  });
  document.getElementById('btnLsstToggleAllProbs').addEventListener('click', () => {
    state.lsst.showAllProbs = !state.lsst.showAllProbs;
    if (state.lsst.currentItem) renderLsstInspector(state.lsst.currentItem, state.lsst.currentPhot || {});
  });
  document.getElementById('btnLsstCopyCoords').addEventListener('click', async () => {
    const it = state.lsst.currentItem;
    if (!it || it.ra_deg == null || it.dec_deg == null) return;
    const txt = `${Number(it.ra_deg).toFixed(6)}, ${Number(it.dec_deg).toFixed(6)}`;
    try { await navigator.clipboard.writeText(txt); showToast(`Copied coordinates: ${txt}`); }
    catch { showToast(txt); }
  });
  document.getElementById('btnLsstCopyReport')?.addEventListener('click', async () => {
    const it = state.lsst.currentItem;
    if (!it) return;
    const oid = String(it.dia_object_id || '');
    const raStr = it.ra_deg != null ? `${Number(it.ra_deg).toFixed(6)} (${raToHms(it.ra_deg)})` : 'N/A';
    const decStr = it.dec_deg != null ? `${Number(it.dec_deg).toFixed(6)} (${decToDms(it.dec_deg)})` : 'N/A';
    const tnsLine = it.tns_name ? `${it.tns_name}${it.tns_type ? ` (${it.tns_type})` : ''}` : 'No stored label';
    const local = it.tns_local;
    const localLines = singleTnsPosition(local, it.dia_object_id)
      ? [[`Local TNS positional candidate · ${tnsObjectName(local)}`, `${local.separation_arcsec.toFixed(3)}″`, tnsGroups(local)]
        .filter(Boolean).join(' · ')] : [];
    const report = [
      it.top_class === SOLAR ? `Rubin/LSST ${SOLAR} object ${it.name} — LSST ssObjectId ${oid}` : `Rubin/LSST Transient Candidate — LSST diaObjectId ${oid}`,
      `RA (J2000): ${raStr} | Dec (J2000): ${decStr}`,
      `${it.n_dia_sources ?? '—'} reported detections · ${it.n_valid_obs ?? '—'} model inputs | MJD ${it.first_mjd != null ? Number(it.first_mjd).toFixed(2) : '—'} -> ${it.latest_mjd != null ? Number(it.latest_mjd).toFixed(2) : '—'}`,
      rubinReportScore(it),
      `Upstream TNS · ${tnsLine}`,
      ...localLines,
      `Live Dossier: https://www.bramhaand.com/?view=lsst&oid=${encodeURIComponent(oid)}`,
    ].join('\n');
    try { await navigator.clipboard.writeText(report); showToast('TNS / ATel follow-up summary copied!'); }
    catch { showToast('Copy failed — check clipboard permissions'); }
  });
  document.getElementById('btnLsstShareLink').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(window.location.href); showToast('Direct Rubin object link copied!'); }
    catch { showToast(window.location.href); }
  });

  // Modals + Escape handling
  const tlModal = document.getElementById('timelineModal');
  const subModal = document.getElementById('subscribeModal');
  document.getElementById('btnTimeline')?.addEventListener('click', () => tlModal?.classList.remove('hidden'));
  document.getElementById('btnCloseModal')?.addEventListener('click', () => tlModal?.classList.add('hidden'));
  tlModal?.addEventListener('click', (e) => { if (e.target === tlModal) tlModal.classList.add('hidden'); });

  document.getElementById('btnSubscribe')?.addEventListener('click', openSubscribeModal);
  document.getElementById('btnCloseSubModal')?.addEventListener('click', () => subModal?.classList.add('hidden'));
  subModal?.addEventListener('click', (e) => { if (e.target === subModal) subModal.classList.add('hidden'); });

  // Scoped keyboard shortcuts (both Rubin/LSST & Roman stream queues + global Escape for modals)
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      tlModal?.classList.add('hidden');
      subModal?.classList.add('hidden');
      return;
    }
    if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;

    if (state.activeView === 'lsst') {
      if (e.key === '/') {
        e.preventDefault();
        document.getElementById('globalLookupInput')?.focus();
      } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        if (rubinPhone() || !state.lsst.alerts.length) return;
        e.preventDefault();
        const target = state.lsst.pendingOid || state.lsst.selectedOid;
        const idx = state.lsst.alerts.findIndex((a) => a.dia_object_id === target);
        const next = e.key === 'ArrowDown'
          ? Math.min(state.lsst.alerts.length - 1, idx + 1)
          : Math.max(0, idx <= 0 ? 0 : idx - 1);
        const nextId = state.lsst.alerts[next].dia_object_id;
        selectLsstObject(nextId);
        const row = document.querySelector(`#lsstTableBody [data-loid="${CSS.escape(nextId)}"]`);
        row?.scrollIntoView({ block: 'nearest' });
      }
      return;
    }

    if (state.activeView === 'stream') {
      if (e.key === '/') {
        e.preventDefault();
        document.getElementById('searchInput')?.focus();
      } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        if (!state.alerts.length) return;
        e.preventDefault();
        const idx = state.alerts.findIndex((a) => a.oid === state.selectedOid);
        const next = e.key === 'ArrowDown'
          ? Math.min(state.alerts.length - 1, idx + 1)
          : Math.max(0, idx <= 0 ? 0 : idx - 1);
        const nextOid = state.alerts[next].oid;
        selectStar(nextOid);
        const row = document.querySelector(`#alertTableBody [data-oid="${CSS.escape(nextOid)}"]`);
        row?.scrollIntoView({ block: 'nearest' });
      } else if (e.key === 'ArrowRight' && state.status?.replay_enabled) {
        stepReplay();
      }
    }
  });
}

function syncLsstLegendHighlight() {
  const activeCode = state.lsst.oodOnly ? '__OOD__' : (state.lsst.classFilter || '');
  document.querySelectorAll('#lsstClassLegendGrid .legend-item-btn').forEach((btn) => {
    btn.classList.toggle('active', Boolean(activeCode) && btn.dataset.legendClass === activeCode);
  });
}

function toggleLsstClassLegend(forceState) {
  const panel = document.getElementById('lsstClassLegendPanel');
  const btn = document.getElementById('btnLsstClassLegend');
  if (!panel) return;
  const open = typeof forceState === 'boolean' ? forceState : panel.classList.contains('hidden');
  panel.classList.toggle('hidden', !open);
  if (btn) {
    btn.classList.toggle('active', open);
    btn.setAttribute('aria-expanded', open ? 'true' : 'false');
  }
}

function renderLsstClassLegend() {
  const grid = document.getElementById('lsstClassLegendGrid');
  if (grid) {
    grid.innerHTML = LSST_CLASS_LEGEND_GROUPS.map((grp) => `
      <div class="legend-family-card">
        <div class="legend-family-head">
          <span class="legend-family-title">${esc(grp.family)}</span>
          <span class="legend-domain-tag ${esc(grp.domainClass)}">${esc(grp.domain)}</span>
        </div>
        <div class="legend-items">
          ${grp.items.map((it) => {
            const swatch = it.code === '__OOD__' ? '#F472B6' : (LSST_CLASS_COLORS[it.code] || '#38BDF8');
            const displayCode = it.code === '__OOD__' ? 'Unusual' : it.code;
            return `
              <button type="button" class="legend-item-btn" data-legend-class="${esc(it.code)}" title="Filter Rubin stream by ${esc(displayCode)}">
                <div class="legend-item-top">
                  <span class="legend-swatch" style="background:${swatch}"></span>
                  <span class="legend-code mono">${esc(displayCode)}</span>
                  <span class="legend-fullname">${esc(it.name)}</span>
                </div>
                <div class="legend-desc">${esc(it.desc)}</div>
              </button>
            `;
          }).join('')}
        </div>
      </div>
    `).join('');

    grid.querySelectorAll('.legend-item-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const code = btn.dataset.legendClass || '';
        state.lsst.freshSnOnly = false;
        document.getElementById('btnLsstFreshSNe')?.classList.remove('active');
        const clsSel = document.getElementById('lsstClassSelect');
        if (code === '__OOD__') {
          state.lsst.oodOnly = !state.lsst.oodOnly;
          state.lsst.classFilter = '';
          state.lsst.tnsOnly = false;
          if (clsSel) { clsSel.value = ''; clsSel.classList.remove('active'); }
          document.querySelectorAll('#lsstClassPills .queue-pill[data-lcls="__OOD__"]').forEach((p) => {
            p.classList.toggle('active', state.lsst.oodOnly);
          });
        } else {
          const nextCls = (state.lsst.classFilter === code) ? '' : code;
          state.lsst.classFilter = nextCls;
          state.lsst.oodOnly = false;
          state.lsst.tnsOnly = false;
          state.lsst.domain = '';
          if (clsSel) { clsSel.value = nextCls; clsSel.classList.toggle('active', Boolean(nextCls)); }
          document.querySelectorAll('#lsstDomainGroup .seg-btn').forEach((x) => {
            x.classList.toggle('active', (x.dataset.domain || '') === '');
          });
          document.querySelectorAll('#lsstClassPills .queue-pill').forEach((x) => x.classList.remove('active'));
        }
        state.lsst.limit = 200;
        syncLsstLegendHighlight();
        refreshLsstAlerts({ forceSelectFirst: true });
      });
    });
    syncLsstLegendHighlight();
  }

}

async function boot() {
  // Capture URL deep-link parameters BEFORE anything mutates history state
  const initParams = new URLSearchParams(window.location.search);
  const rawView = (initParams.get('view') || '').toLowerCase();
  const initialOid = initParams.get('oid');

  let targetView = 'lsst';
  if (rawView === 'roman' || (rawView === 'stream' && !initialOid)) {
    targetView = 'roman';
  } else if (rawView === 'stream') {
    targetView = 'stream';
  } else if (['skymap', 'simulator', 'api', 'lsst'].includes(rawView)) {
    targetView = rawView;
  } else if (initialOid && !/^\d{6,24}$/.test(initialOid)) {
    // Non-numeric OIDs (e.g. ROMAN-..., SIM-...) belong to the Roman stream
    targetView = 'stream';
  }

  wireEvents();
  renderLsstClassLegend();
  setActiveTier(state.tier);
  const lsstSortEl = document.getElementById('lsstSortSelect');
  if (lsstSortEl) lsstSortEl.value = state.lsst.sort;

  // Immediately set active tab & panel visibility before any async fetch (zero flash on deep links)
  state.activeView = targetView;
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.view === targetView));
  document.getElementById('view-roman')?.classList.toggle('hidden', targetView !== 'roman');
  document.getElementById('view-stream')?.classList.toggle('hidden', targetView !== 'stream');
  document.getElementById('view-lsst')?.classList.toggle('hidden', targetView !== 'lsst');
  document.getElementById('view-skymap')?.classList.toggle('hidden', targetView !== 'skymap');
  document.getElementById('view-simulator')?.classList.toggle('hidden', targetView !== 'simulator');
  document.getElementById('view-api')?.classList.toggle('hidden', targetView !== 'api');
  document.getElementById('lsstHeaderStatus')?.classList.toggle('hidden', targetView !== 'lsst');

  try {
    const status = refreshStatus().catch(err => showToast(`Status unavailable: ${err.message}`));
    if (targetView === 'lsst') {
      const queue = switchView('lsst', { skipLsstAutoSelect: Boolean(initialOid) });
      if (initialOid) {
        selectLsstObject(initialOid, { throwOnError: true, openDetail: true }).catch(() => runLsstLiveLookup(initialOid));
      }
      await queue;
    } else if (targetView === 'stream') {
      await status;
      if (state.activeView !== 'stream') return;
      await switchView('stream');
      if (initialOid) {
        selectStar(initialOid, { silentMissing: true }).catch(() => {});
      }
    } else {
      await switchView(targetView);
    }
  } catch (err) {
    showToast(`Startup error: ${err.message}`);
  }
}

window.addEventListener('DOMContentLoaded', boot);
