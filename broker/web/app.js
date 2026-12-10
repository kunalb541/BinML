/* Roman·BinML Observatory Dashboard Client (v1.5) */
const CLASS_COLORS = {
  NonPSPL: '#ff6b4a',
  PSPL: '#38bdf8',
  Eruptive: '#34d399',
  PeriodicVar: '#818cf8',
  LongPeriodVar: '#c084fc',
  Flat: '#475569',
};

const TIER_COLORS = {
  ANOMALY_CONFIRMED: '#ff6b4a',
  ANOMALY_CANDIDATE: '#f59e0b',
  OOD_NOVELTY: '#f472b6',
  ERUPTIVE_OUTBURST: '#34d399',
  MICROLENSING: '#38bdf8',
  VARIABLE_ACTIVE: '#c084fc',
  WATCH: '#818cf8',
  NONE: '#475569',
};

const BAND_COLORS = {
  F146: '#38bdf8',
  F087: '#f59e0b',
  F213: '#f43f5e',
};

const LSST_BAND_COLORS = {
  u: '#a78bfa',
  g: '#10b981',
  r: '#f43f5e',
  i: '#f59e0b',
  z: '#38bdf8',
  y: '#cbd5e1',
};

const LSST_CLASS_COLORS = {
  SNIa: '#38bdf8',
  'SNIa-91bg': '#60a5fa',
  SNIax: '#818cf8',
  SNIbc: '#06b6d4',
  SNII: '#34d399',
  'SLSN-I': '#a78bfa',
  TDE: '#f472b6',
  KN: '#fb7185',
  ILOT: '#f97316',
  CART: '#eab308',
  PISN: '#c026d3',
  AGN: '#f59e0b',
  'muLens-Single': '#ff6b4a',
  'uLens-Single': '#ff6b4a',
  'uLens-Binary': '#ec4899',
  'M-dwarf': '#fb923c',
  'Dwarf-Nova': '#fda4af',
  EB: '#94a3b8',
  RRL: '#c084fc',
  Cepheid: '#2dd4bf',
  'Delta-Scuti': '#67e8f9',
  Mira: '#e879f9',
};

/* Approximate 6 Roman WFI Galactic Bulge Field centers (matching broker/ingest/rmdc26_replay.py) */
const ROMAN_WFI_FIELDS = [
  { name: 'F1', ra: 267.25, dec: -29.65, w: 0.72, h: 0.44 },
  { name: 'F2', ra: 268.05, dec: -29.55, w: 0.72, h: 0.44 },
  { name: 'F3', ra: 267.45, dec: -29.15, w: 0.72, h: 0.44 },
  { name: 'F4', ra: 268.25, dec: -29.05, w: 0.72, h: 0.44 },
  { name: 'F5', ra: 267.65, dec: -28.65, w: 0.72, h: 0.44 },
  { name: 'F6', ra: 268.45, dec: -28.55, w: 0.72, h: 0.44 },
];

const state = {
  activeView: 'stream',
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
  aladinRetryCount: 0,
  currentDetail: null,
  currentLc: null,
  inspLcMode: 'time',
  inspMagScale: 'delta',
  inspShowErr: false,
  inspBands: { F146: true, F087: true, F213: true },
  inspPeriod: 1.0,
  inspPeriodogram: null,
  selectedDisp: 'FOLLOW_UP',
  simMode: 'presets',
  simPresets: null,
  simType: 'transit',
  simSeed: 20261210,
  lastSimResult: null,
  simLcMode: 'time',
  simMagScale: 'delta',
  simShowErr: false,
  simBands: { F146: true, F087: true, F213: true },
  simPeriod: 2.4,
  simPeriodogram: null,
  uploadFilename: 'uploaded.csv',
  lsst: {
    loaded: false,
    status: null,
    alerts: [],
    selectedOid: null,
    selectAbort: null,
    currentItem: null,
    currentPhot: null,
    priorMode: 'sky',
    classFilter: '',
    oodOnly: false,
    tnsOnly: false,
    sort: 'latest_mjd',
    search: '',
    showErr: true,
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
      const candidate = tok.trim();
      const retryHeaders = { ...(opts.headers || {}), Authorization: `Bearer ${candidate}` };
      const resp2 = await fetch(url, { ...opts, headers: retryHeaders });
      if (!resp2.ok) {
        const txt2 = await resp2.text();
        throw new Error(`HTTP ${resp2.status}: ${txt2}`);
      }
      // Only cache token after server accepts it!
      sessionStorage.setItem('roman_binml_admin_token', candidate);
      return resp2.json();
    }
  }
  if (!resp.ok) {
    const txt = await resp.text();
    let msg = txt;
    try { const parsed = JSON.parse(txt); if (parsed?.detail) msg = parsed.detail; } catch (_) {}
    throw new Error(`HTTP ${resp.status}: ${msg}`);
  }
  return resp.json();
}

function parseConeSearch(text) {
  const m = text.trim().match(/^(-?\d+(?:\.\d+)?)(?:\s*,\s*|\s+)(-?\d+(?:\.\d+)?)(?:(?:\s*,\s*|\s+)(\d+(?:\.\d+)?))?$/);
  if (!m) return null;
  return { ra: parseFloat(m[1]), dec: parseFloat(m[2]), radius: m[3] ? parseFloat(m[3]) : 0.25 };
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

function setActiveTier(tier) {
  state.tier = tier;
  document.querySelectorAll('#tierPills .filter-pill').forEach((p) => {
    p.classList.toggle('active', p.dataset.tier === tier);
  });
  document.querySelectorAll('#telemetrySection .kpi-tile[data-kpi-tier]').forEach((t) => {
    t.classList.toggle('active', t.dataset.kpiTier === tier);
  });
}

/* Detect Roman F146 observing pauses (dt > 0.12 days ~= 2.9 hours) */
function detectPauseShapes(f146Days) {
  if (!f146Days || f146Days.length < 3) return [];
  const sorted = [...f146Days].sort((a, b) => a - b);
  const shapes = [];
  for (let i = 1; i < sorted.length; i++) {
    const dt = sorted[i] - sorted[i - 1];
    if (dt > 0.12 && dt < 15.0) {
      shapes.push({
        type: 'rect',
        xref: 'x',
        yref: 'paper',
        x0: sorted[i - 1],
        x1: sorted[i],
        y0: 0,
        y1: 1,
        fillcolor: 'rgba(148,163,184,0.09)',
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
    src.removeAllListeners?.('plotly_relayout');
    src.on('plotly_relayout', (ev) => {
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
    });
  };
  link(lcEl, evoEl);
  link(evoEl, lcEl);
}

/* ---------------------------------------------------------------------- Status & Feed */
async function refreshStatus() {
  const s = await apiJson('/api/v1/status');
  state.status = s;
  const prov = s.provenance || {};

  const badge = document.getElementById('modeBadge');
  const label = s.mode === 'live' ? 'LIVE' : `REPLAY · ${(prov.replay_source || 'sim').toUpperCase()}`;
  badge.innerHTML = `<span class="pulse-dot"></span> ${esc(label)}`;
  badge.className = `status-pill ${s.mode === 'live' ? 'is-live' : ''}`;
  const domBadge = document.getElementById('domainBadge');
  if (domBadge && window.location.host && !window.location.host.startsWith('127.')) {
    domBadge.textContent = window.location.host;
  }
  const lsstDot = document.getElementById('lsstOnlineDot');
  if (lsstDot) lsstDot.classList.toggle('hidden', !s.lsst_online);

  document.getElementById('replayControls').classList.toggle('hidden', !s.replay_enabled);
  document.getElementById('truthToggleWrap').classList.toggle('hidden', !s.replay_enabled);
  const injBtn = document.getElementById('btnSimInject');
  if (injBtn) injBtn.classList.toggle('hidden', !s.replay_enabled);

  if (s.season_id) document.getElementById('seasonLabel').textContent = s.season_id.toUpperCase();
  const day = Number(s.current_day || 0);
  document.getElementById('seasonDayLabel').textContent = `Day ${day.toFixed(1)} / 72.0`;
  document.getElementById('seasonProgress').style.width = `${Math.min(100, (day / 72) * 100)}%`;
  document.getElementById('btnStep').disabled = day >= 72.0;

  const c = s.counts || {};
  const total = Number(c.total || 0);
  const nConf = Number(c.anomaly_confirmed || 0);
  const nCand = Number(c.anomaly_candidate || 0);
  const nOod = Number(c.ood_novelty || 0);
  const nPspl = Number(c.microlensing || 0);
  const nErupt = Number(c.eruptive_outburst ?? c.eruptive ?? 0);
  const nPer = Number(c.periodic_var || 0);
  const nLpv = Number(c.long_period_var || 0);
  const nVetted = Number(c.vetted || 0);

  document.getElementById('kpiTotal').textContent = total;
  document.getElementById('kpiVettedSub').textContent = nVetted;
  document.getElementById('kpiConfirmed').textContent = nConf;
  document.getElementById('kpiCandSub').textContent = nCand;
  document.getElementById('kpiOodSub').textContent = nOod;
  document.getElementById('kpiPspl').textContent = nPspl;
  document.getElementById('kpiEruptive').textContent = nErupt;
  document.getElementById('kpiPeriodic').textContent = nPer;
  document.getElementById('kpiLpv').textContent = nLpv;

  const anomThresh = Number(prov.anomaly_threshold || 0.9563);
  document.getElementById('kpiThresh').textContent = anomThresh.toFixed(3);
  const evoLbl = document.getElementById('evoThreshLabel');
  if (evoLbl) evoLbl.textContent = anomThresh.toFixed(4);

  const msPerEv = prov.last_ms_per_event != null ? `${Number(prov.last_ms_per_event).toFixed(2)} ms/star` : 'ready';
  const ensTag = prov.n_ensemble > 1 ? ` · ${prov.n_ensemble}×Ens` : '';
  document.getElementById('kpiLatencyInline').textContent = `${msPerEv} (${(prov.backend || 'cpu').toUpperCase()}${ensTag})`;
  document.getElementById('kpiBackendShort').textContent = (prov.backend || 'CPU').toUpperCase();
  document.getElementById('lastIngestLabel').textContent = prov.last_ingest_utc ? `UTC ${prov.last_ingest_utc.slice(11, 19)}` : '';

  // Exact 6-class population spectrum bar using disjoint label_* counts
  const denom = Math.max(total, 1);
  const segs = [
    ['NonPSPL', Number(c.label_nonpspl ?? (nConf + nCand))],
    ['PSPL', Number(c.label_pspl ?? nPspl)],
    ['Eruptive', Number(c.eruptive ?? nErupt)],
    ['PeriodicVar', nPer],
    ['LongPeriodVar', nLpv],
    ['Flat', Number(c.label_flat ?? 0)],
  ].filter(([, v]) => v > 0);
  document.getElementById('populationSpectrum').innerHTML = segs
    .map(([k, v]) => `<div class="spectrum-seg" style="width:${(v / denom * 100).toFixed(2)}%;background:${CLASS_COLORS[k]}" title="${k}: ${v} stars (${(v / denom * 100).toFixed(1)}%)"></div>`)
    .join('');

  renderProvenanceAndApi(s);
}

async function refreshAlerts() {
  const params = buildFilterQueryParams({ includeLimit: true, includeTruth: true });
  const data = await apiJson(`/api/v1/alerts?${params.toString()}`);
  state.alerts = data.alerts || [];
  document.getElementById('tableCount').textContent = `${data.count} / ${data.total} stars`;

  const csvParams = buildFilterQueryParams({ includeLimit: false, includeTruth: false });
  document.getElementById('btnExportCsv').href = `/api/v1/alerts.csv?${csvParams.toString()}`;

  renderAlertTable();

  if (state.selectedOid && state.alerts.some((a) => a.oid === state.selectedOid)) {
    await selectStar(state.selectedOid, { silentMissing: true });
  } else if (state.alerts.length > 0) {
    const urlOid = new URLSearchParams(window.location.search).get('oid');
    const initial = (urlOid && state.alerts.some((a) => a.oid === urlOid)) ? urlOid : state.alerts[0].oid;
    await selectStar(initial, { silentMissing: true });
  }
}

function renderAlertTable() {
  const tbody = document.getElementById('alertTableBody');
  document.querySelectorAll('.truth-col').forEach((th) => th.classList.toggle('hidden', !state.includeTruth));

  if (!state.alerts.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="empty-cell">No stars match current filters. Switch to <b>All Stars</b> or step <b>+2d</b>.</td></tr>`;
    return;
  }

  const anomThresh = Number(state.status?.provenance?.anomaly_threshold || 0.9563);
  const pReq = state.status?.provenance?.persistence_required || 2;

  tbody.innerHTML = state.alerts.map((ev) => {
    const sel = ev.oid === state.selectedOid ? 'selected' : '';
    const dP = Number(ev.delta_p_nonpspl || 0);
    const dCls = dP >= 0.05 ? 'delta-up' : (dP <= -0.05 ? 'delta-down' : 'muted');
    const dStr = `${dP >= 0 ? '+' : ''}${dP.toFixed(2)}`;
    const pers = Number(ev.persistence_nonpspl || 0);
    const dots = Array.from({ length: pReq }, (_, i) =>
      `<span class="${i < pers ? 'persist-hi' : 'persist-lo'}">●</span>`
    ).join('');

    const xm = String(ev.xmatch_summary || 'UNMATCHED');
    const xmCls = xm.startsWith('VSX') || xm.startsWith('SIMBAD_VAR')
      ? 'xmatch-badge xmatch-var'
      : (xm.startsWith('GAIA') || xm.startsWith('SIMBAD') ? 'xmatch-badge xmatch-gaia' : 'xmatch-badge');
    const vetTag = ev.human_disposition
      ? `<div><span class="vet-tag">${esc(ev.human_disposition)}</span></div>`
      : '';

    const segs = [
      ['NonPSPL', ev.p_nonpspl], ['PSPL', ev.p_pspl], ['Eruptive', ev.p_eruptive],
      ['PeriodicVar', ev.p_periodic], ['LongPeriodVar', ev.p_lpv], ['Flat', ev.p_flat],
    ].map(([k, v]) =>
      `<div class="mix-seg" style="width:${(Number(v) * 100).toFixed(1)}%;background:${CLASS_COLORS[k]}" title="${k}: ${(Number(v) * 100).toFixed(1)}%"></div>`
    ).join('');

    const tierLabel = String(ev.alert_tier || 'NONE')
      .replace('ANOMALY_', '')
      .replace('OOD_NOVELTY', 'OOD')
      .replace('ERUPTIVE_OUTBURST', 'ERUPTIVE')
      .replace('VARIABLE_ACTIVE', ev.latest_label === 'PeriodicVar' ? 'PERIODIC' : 'LONG-PER');

    const truthTd = state.includeTruth
      ? `<td class="truth-col mono" style="font-size:10.5px;color:#fde68a">${esc(ev.sim_truth || '—')}</td>`
      : '';

    return `
      <tr class="${sel}" data-oid="${esc(ev.oid)}">
        <td><span class="tier-badge tier-${esc(ev.alert_tier)}">${esc(tierLabel)}</span></td>
        <td>
          <div class="event-oid mono">${esc(ev.oid)}</div>
          <div class="event-sub mono">${esc(ev.field)} · ${Number(ev.ra_deg).toFixed(2)}°, ${Number(ev.dec_deg).toFixed(2)}°</div>
        </td>
        <td><div class="mix-bar">${segs}</div></td>
        <td class="num mono" style="color:${ev.p_nonpspl >= anomThresh ? 'var(--c-nonpspl)' : '#f8fafc'};font-weight:${ev.p_nonpspl >= 0.5 ? 600 : 400}">${fmtProb(ev.p_nonpspl)}</td>
        <td class="num mono ${dCls}">${dStr}</td>
        <td class="num mono" style="color:var(--c-pspl)">${fmtProb(ev.p_micro)}</td>
        <td class="center persist-dots" title="${pers} time-gated updates ≥ threshold">${dots}</td>
        <td><span class="${xmCls}">${esc(xm)}</span>${vetTag}</td>
        ${truthTd}
      </tr>
    `;
  }).join('');

  tbody.querySelectorAll('tr[data-oid]').forEach((tr) => {
    tr.addEventListener('click', () => selectStar(tr.dataset.oid));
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
      u.searchParams.delete('view');
      u.searchParams.set('oid', oid);
      window.history.replaceState({}, '', u.toString());
    }

    document.querySelectorAll('#alertTableBody tr').forEach((tr) => {
      tr.classList.toggle('selected', tr.dataset.oid === oid);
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
  const safeTier = String(ev.alert_tier || 'QUIET').replace(/[^A-Z0-9_-]/gi, '');
  tierEl.textContent = ev.alert_tier;
  tierEl.className = `tier-badge tier-${safeTier}`;
  const lblEl = document.getElementById('inspLabel');
  lblEl.textContent = ev.latest_label;
  lblEl.style.color = CLASS_COLORS[ev.latest_label] || '#f8fafc';

  const oodEl = document.getElementById('inspOodBadge');
  oodEl.classList.toggle('hidden', !ev.ood_flag);

  document.getElementById('inspCoords').textContent =
    `${raToHms(ev.ra_deg)}  ${decToDms(ev.dec_deg)}  ·  (${Number(ev.ra_deg).toFixed(4)}°, ${Number(ev.dec_deg).toFixed(4)}°)  ·  l=${Number(ev.galactic_l).toFixed(2)}° b=${Number(ev.galactic_b).toFixed(2)}°`;

  document.getElementById('inspBaseline').textContent =
    `F146 Base: ${Number(ev.m_base_ref).toFixed(3)} (${ev.baseline_source})`;

  // Signed max-excursion Peak ΔF146 (captures BOTH brightening spikes ↑ AND transit/eclipse dips ↓!)
  const f146Pts = (lc.bands && lc.bands.F146) || [];
  let peakDeltaStr = 'ΔF146 —';
  if (f146Pts.length) {
    const base = Number(ev.m_base_ref);
    let mn = Infinity, mx = -Infinity;
    for (const p of f146Pts) {
      const mv = Number(p.mag);
      if (Number.isFinite(mv)) { if (mv < mn) mn = mv; if (mv > mx) mx = mv; }
    }
    if (Number.isFinite(mn) && Number.isFinite(mx)) {
      const brightDm = mn - base;
      const dimDm = mx - base;
      const dm = Math.abs(dimDm) > Math.abs(brightDm) ? dimDm : brightDm;
      const arrow = dm <= 0 ? '↑' : '↓';
      peakDeltaStr = `Peak ΔF146: ${arrow} ${dm >= 0 ? '+' : ''}${dm.toFixed(3)} mag`;
    }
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

  const deepLink = String(detail.brahmaand_deep_link || '');
  document.getElementById('btnOpenBrahmaand').href = /^https?:\/\//i.test(deepLink) ? deepLink : '#';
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
  renderInspectorLightcurveView();
  renderXmatchCards(detail.catalogs || []);
  renderAladinCutout(ev.ra_deg, ev.dec_deg);
}

function renderProbBars(classes) {
  const el = document.getElementById('inspProbBars');
  el.innerHTML = classes.map((c) => {
    const pct = (Number(c.prob) * 100).toFixed(1);
    const col = CLASS_COLORS[c.cls] || '#94a3b8';
    return `
      <div class="pbar-row">
        <div class="pbar-top">
          <span style="color:${Number(c.prob) > 0.2 ? '#f8fafc' : '#94a3b8'}">${esc(c.cls)}</span>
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
}) {
  const lcEl = document.getElementById(lcPlotId);
  const evoEl = document.getElementById(evoPlotId);
  if (!window.Plotly || !lcEl) return;

  const f146Days = (bandsObj.F146 || []).map((p) => p.day);
  const pauseShapes = detectPauseShapes(f146Days);

  // Always clear stale click & relayout listeners before re-rendering in a new mode
  lcEl.removeAllListeners?.('plotly_click');
  lcEl.removeAllListeners?.('plotly_relayout');
  evoEl?.removeAllListeners?.('plotly_relayout');

  if (mode === 'periodogram') {
    if (!periodogram || !periodogram.periods || !periodogram.periods.length) {
      Plotly.purge(lcEl);
      const msg = (periodogram && periodogram.n_points !== undefined && periodogram.n_points < 12)
        ? `Need at least 12 F146 epochs to compute a GLS periodogram (currently ${periodogram.n_points}).`
        : 'Computing Generalized Lomb–Scargle periodogram…';
      lcEl.innerHTML = `<div class="muted" style="padding:24px;text-align:center">${esc(msg)}</div>`;
    } else {
      const trace = {
        x: periodogram.periods,
        y: periodogram.powers,
        mode: 'lines',
        type: 'scatter',
        name: 'GLS Power',
        line: { color: '#818cf8', width: 1.7 },
        fill: 'tozeroy',
        fillcolor: 'rgba(129, 140, 248, 0.14)',
        hovertemplate: 'Period <b>%{x:.4f} d</b> · Power <b>%{y:.3f}</b><extra></extra>',
      };
      const peakTrace = {
        x: (periodogram.peaks || []).map((pk) => pk.period_d),
        y: (periodogram.peaks || []).map((pk) => pk.power),
        mode: 'markers+text',
        type: 'scatter',
        text: (periodogram.peaks || []).slice(0, 3).map((pk) => `${pk.period_d.toFixed(3)}d`),
        textposition: 'top center',
        textfont: { size: 9.5, color: '#f8fafc', family: 'JetBrains Mono, monospace' },
        marker: { color: '#ff6b4a', size: 7, symbol: 'diamond' },
        hovertemplate: 'Peak <b>%{x:.4f} d</b> · Power %{y:.3f} (click to phase-fold)<extra></extra>',
      };
      const shapes = [];
      if (periodogram.fap_1pct_power > 0) {
        shapes.push({
          type: 'line', xref: 'paper', x0: 0, x1: 1,
          y0: periodogram.fap_1pct_power, y1: periodogram.fap_1pct_power,
          line: { color: 'rgba(245,158,11,0.65)', width: 1.1, dash: 'dash' },
        });
      }
      if (periodogram.fap_01pct_power > 0) {
        shapes.push({
          type: 'line', xref: 'paper', x0: 0, x1: 1,
          y0: periodogram.fap_01pct_power, y1: periodogram.fap_01pct_power,
          line: { color: 'rgba(255,107,74,0.75)', width: 1.1, dash: 'dot' },
        });
      }
      const maxPw = Math.max(0.25, ...periodogram.powers, periodogram.fap_01pct_power || 0);
      Plotly.react(lcEl, [trace, peakTrace], {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(4,7,15,0.6)',
        font: { color: '#94a3b8', size: 11, family: 'Inter, sans-serif' },
        margin: { l: 56, r: 16, t: 10, b: 36 },
        hovermode: 'closest',
        showlegend: false,
        xaxis: { title: 'Trial Period (days, log scale)', type: 'log', gridcolor: 'rgba(148,163,184,0.08)' },
        yaxis: { title: 'GLS Power', range: [0, Math.min(1.08, maxPw * 1.16)], gridcolor: 'rgba(148,163,184,0.08)' },
        shapes,
        annotations: periodogram.fap_01pct_power > 0 ? [{
          xref: 'paper', x: 0.99, y: periodogram.fap_01pct_power, xanchor: 'right', yanchor: 'bottom',
          text: '0.1% / 1% FAP', showarrow: false, font: { size: 9, color: '#fbbf24', family: 'JetBrains Mono, monospace' },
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
        x: xs, y: ys, mode: 'markers', type: showErr ? 'scatter' : 'scattergl', name: band,
        marker: { color: BAND_COLORS[band], size: band === 'F146' ? 3.8 : 5.5, opacity: band === 'F146' ? 0.58 : 0.88 },
        customdata: errs,
        hovertemplate: `<b>${band}</b> φ=%{x:.3f} · <b>%{y:.4f}</b> (±%{customdata:.4f})<extra></extra>`,
      };
      if (showErr) tr.error_y = { type: 'data', array: errs, visible: true, thickness: 1, width: 0, color: 'rgba(148,163,184,0.35)' };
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
        line: { color: '#f8fafc', width: 2.1 },
        hovertemplate: 'Binned φ=%{x:.3f} · <b>%{y:.4f}</b><extra></extra>',
      });
    }
    Plotly.react(lcEl, traces, {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(4,7,15,0.6)',
      font: { color: '#94a3b8', size: 11, family: 'Inter, sans-serif' },
      margin: { l: 56, r: 16, t: 10, b: 36 },
      hovermode: 'closest',
      showlegend: false,
      xaxis: { title: `Orbital / Pulsation Phase (P = ${P.toFixed(4)} d)`, range: [-0.25, 1.25], gridcolor: 'rgba(148,163,184,0.08)' },
      yaxis: { title: magScale === 'delta' ? 'Δmag (bright ↑)' : 'AB Mag (bright ↑)', autorange: 'reversed', gridcolor: 'rgba(148,163,184,0.08)' },
      shapes: [
        { type: 'line', x0: 0, x1: 0, yref: 'paper', y0: 0, y1: 1, line: { color: 'rgba(148,163,184,0.25)', width: 1, dash: 'dot' } },
        { type: 'line', x0: 1, x1: 1, yref: 'paper', y0: 0, y1: 1, line: { color: 'rgba(148,163,184,0.25)', width: 1, dash: 'dot' } },
        ...(magScale === 'delta' ? [{ type: 'line', x0: -0.25, x1: 1.25, y0: 0, y1: 0, line: { color: 'rgba(148,163,184,0.4)', width: 1, dash: 'dash' } }] : []),
      ],
    }, { displayModeBar: false, responsive: true });
  } else {
    // Time Series Mode (Δmag Aligned OR Raw AB Mag, ±1σ error bars, shaded F146 pauses)
    const traces = [];
    for (const band of ['F146', 'F087', 'F213']) {
      if (!visibleBands[band]) continue;
      const pts = bandsObj[band] || [];
      if (!pts.length) continue;
      const refMag = magScale === 'delta' ? (band === 'F146' ? mBaseRef : medianOf(pts.map((p) => p.mag))) : 0;
      const xs = pts.map((p) => p.day);
      const ys = pts.map((p) => magScale === 'delta' ? +(p.mag - refMag).toFixed(5) : p.mag);
      const errs = pts.map((p) => p.err ?? 0);
      const tr = {
        x: xs, y: ys, mode: 'markers', type: showErr ? 'scatter' : 'scattergl', name: band,
        marker: { color: BAND_COLORS[band], size: band === 'F146' ? 4.0 : 5.8, opacity: band === 'F146' ? 0.86 : 0.95 },
        customdata: errs,
        hovertemplate: magScale === 'delta'
          ? `<b>${band}</b> Day %{x:.2f} · <b>Δ%{y:+.4f}</b> (±%{customdata:.4f})<extra></extra>`
          : `<b>${band}</b> Day %{x:.2f} · <b>%{y:.4f} mag</b> (±%{customdata:.4f})<extra></extra>`,
      };
      if (showErr) tr.error_y = { type: 'data', array: errs, visible: true, thickness: 1, width: 0, color: 'rgba(148,163,184,0.45)' };
      traces.push(tr);
    }
    const baseY = magScale === 'delta' ? 0 : mBaseRef;
    Plotly.react(lcEl, traces, {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(4,7,15,0.6)',
      font: { color: '#94a3b8', size: 11, family: 'Inter, sans-serif' },
      margin: { l: 56, r: 16, t: 8, b: 36 },
      hovermode: 'closest',
      showlegend: false,
      xaxis: { title: 'Season Day', range: [0, xEnd], gridcolor: 'rgba(148,163,184,0.08)', zeroline: false },
      yaxis: { title: magScale === 'delta' ? 'Δmag Aligned (bright ↑)' : 'AB Mag (bright ↑)', autorange: 'reversed', gridcolor: 'rgba(148,163,184,0.08)' },
      shapes: [
        ...pauseShapes,
        { type: 'line', x0: 0, x1: xEnd, y0: baseY, y1: baseY, line: { color: 'rgba(148,163,184,0.45)', width: 1.1, dash: 'dash' } },
      ],
      annotations: [{
        x: xEnd * 0.99, y: baseY, xanchor: 'right', yanchor: 'bottom',
        text: magScale === 'delta' ? `baseline Δm=0 (F146 ${Number(mBaseRef).toFixed(2)})` : `m_base ${Number(mBaseRef).toFixed(2)}`,
        showarrow: false, font: { size: 9.5, color: '#94a3b8', family: 'JetBrains Mono, monospace' },
      }],
    }, { displayModeBar: false, responsive: true });
  }

  // Always render Evolution plot with aligned margins, linear curves (no spline overshoot!), and pause shading
  if (evoEl && evolution) {
    const days = evolution.map((r) => r.day);
    const series = [
      ['NonPSPL', 'p_nonpspl', 2.4],
      ['PSPL', 'p_pspl', 2.0],
      ['Eruptive', 'p_eruptive', 1.8],
      ['PeriodicVar', 'p_periodic', 1.6],
      ['LongPeriodVar', 'p_lpv', 1.6],
      ['Flat', 'p_flat', 1.1],
    ];
    const evoTraces = series.map(([name, key, width]) => ({
      x: days,
      y: evolution.map((r) => r[key]),
      mode: 'lines+markers',
      name,
      line: { color: CLASS_COLORS[name], width, shape: 'linear' },
      marker: { size: 4 },
      hovertemplate: '%{y:.3f}',
    }));
    Plotly.react(evoEl, evoTraces, {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(4,7,15,0.6)',
      font: { color: '#94a3b8', size: 11, family: 'Inter, sans-serif' },
      margin: { l: 56, r: 16, t: 6, b: 34 },
      hovermode: 'x unified',
      xaxis: { title: 'Season Day (2-day cadence)', range: [0, xEnd], gridcolor: 'rgba(148,163,184,0.08)' },
      yaxis: { title: 'Prob', range: [-0.02, 1.05], gridcolor: 'rgba(148,163,184,0.08)' },
      legend: { orientation: 'h', y: 1.19, x: 0, font: { size: 10 } },
      shapes: [
        ...pauseShapes,
        { type: 'line', x0: 0, x1: xEnd, y0: threshold, y1: threshold, line: { color: 'rgba(255,107,74,0.75)', width: 1.2, dash: 'dot' } },
      ],
    }, { displayModeBar: false, responsive: true });

    if (mode === 'time') bindSyncZoom(lcEl, evoEl);
  }
}

async function ensureInspectorPeriodogram() {
  const reqOid = state.selectedOid;
  if (!reqOid || state.inspPeriodogram) return;
  try {
    const pg = await apiJson(`/api/v1/alerts/${encodeURIComponent(reqOid)}/periodogram`);
    // Guard against user switching stars while periodogram was computing
    if (state.selectedOid !== reqOid) return;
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
    if (state.selectedOid === reqOid) showToast(`Periodogram error: ${err.message}`);
  }
}

function renderPeakChips(containerId, peaks, onClick) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = (peaks || []).slice(0, 4).filter((pk) => Number.isFinite(Number(pk.period_d))).map((pk) => {
    const pd = Number(pk.period_d);
    const pw = Number(pk.power || 0);
    const fap = Number(pk.fap || 1);
    return `<button class="peak-chip" data-p="${pd}" title="Power ${pw.toFixed(3)} · FAP ${fap.toExponential(1)}">P=${pd.toFixed(3)}d</button>`;
  }).join('');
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
  state.selectedDisp = currentDisp || 'FOLLOW_UP';
  document.querySelectorAll('#vetDispPills .vet-pill').forEach((p) => {
    p.classList.toggle('active', Boolean(currentDisp) && p.dataset.disp === currentDisp);
  });
  const list = document.getElementById('vetHistoryList');
  if (!records || !records.length) {
    list.innerHTML = `<div class="muted" style="font-size:10.5px">No dispositions yet — select a classification above and click Save.</div>`;
    return;
  }
  list.innerHTML = records.slice(0, 6).map((r) => `
    <div class="vet-entry">
      <span><strong class="vet-tag">${esc(r.disposition)}</strong> <span class="mono" style="color:#cbd5e1">${esc(r.reviewer)}</span> ${r.note ? `— ${esc(r.note)}` : ''}</span>
      <span class="muted mono">${esc((r.created_utc || '').slice(5, 16))}</span>
    </div>`).join('');
}

async function submitVetting() {
  const reqOid = state.selectedOid;
  if (!reqOid) return;
  const disp = state.selectedDisp || 'FOLLOW_UP';
  const reviewer = (document.getElementById('vetReviewerInput').value || 'observer').trim();
  localStorage.setItem('roman_binml_reviewer', reviewer);
  const note = document.getElementById('vetNoteInput').value.trim();
  const btn = document.getElementById('btnSubmitVet');
  btn.disabled = true;
  try {
    const res = await apiJson(`/api/v1/alerts/${encodeURIComponent(reqOid)}/vetting`, {
      method: 'POST',
      headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ reviewer, disposition: disp, note }),
    });
    if (state.selectedOid === reqOid) {
      document.getElementById('vetNoteInput').value = '';
      renderVettingHistory(res.records || [], disp);
    }
    showToast(`Saved ${disp} for ${reqOid}`);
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
    el.innerHTML = `<div class="muted" style="grid-column:1/-1">Not cross-matched yet. Click <b>Run Cross-Match</b> to query SIMBAD TAP, AAVSO VSX, and ESA Gaia DR3 (cached in SQLite).</div>`;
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

function renderAladinCutout(raDeg, decDeg) {
  const box = document.getElementById('aladinContainer');
  const survey = document.getElementById('aladinSurvey').value;
  state.aladinTarget = { raDeg, decDeg, survey, fov: state.aladinFov };
  if (!window.A) {
    if (state.aladinRetryCount < 10) {
      state.aladinRetryCount += 1;
      setTimeout(() => {
        if (state.aladinTarget) renderAladinCutout(state.aladinTarget.raDeg, state.aladinTarget.decDeg);
      }, 450);
    } else {
      box.innerHTML = `<div class="muted" style="padding:18px">Aladin Lite unavailable offline.<br>${Number(raDeg).toFixed(5)}°, ${Number(decDeg).toFixed(5)}°</div>`;
    }
    return;
  }
  if (state.aladinInstance) {
    state.aladinInstance.setImageSurvey(survey);
    state.aladinInstance.setFoV(state.aladinFov);
    state.aladinInstance.gotoRaDec(raDeg, decDeg);
    return;
  }
  if (state.aladinInitializing) return;
  state.aladinInitializing = true;
  window.A.init.then(() => {
    const tgt = state.aladinTarget || { raDeg, decDeg, survey, fov: state.aladinFov };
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
    state.aladinInitializing = false;
  }).catch(() => { state.aladinInitializing = false; });
}

/* ---------------------------------------------------------------------- Sky Map */
async function renderSkymap() {
  const data = await apiJson('/api/v1/skymap');
  const stars = data.stars || [];
  const bgGrid = data.background_grid || [];
  const el = document.getElementById('skymapPlot');
  if (!window.Plotly) return;
  const colorBy = document.getElementById('skymapColorBy').value;

  const traces = [];
  // Optional background density underlay at 10k-100k star scale
  if (bgGrid.length) {
    traces.push({
      x: bgGrid.map((g) => g.ra_bin),
      y: bgGrid.map((g) => g.dec_bin),
      mode: 'markers',
      type: 'scattergl',
      name: `Quiescent Grid (${data.total} total)`,
      marker: {
        color: bgGrid.map((g) => Math.log10(1 + g.n)),
        colorscale: [[0, 'rgba(30,41,59,0.2)'], [1, 'rgba(100,116,139,0.55)']],
        size: 6,
        symbol: 'square',
      },
      hoverinfo: 'skip',
    });
  }

  if (colorBy === 'label' || colorBy === 'tier') {
    const groups = new Map();
    const order = colorBy === 'label'
      ? ['Flat', 'LongPeriodVar', 'PeriodicVar', 'Eruptive', 'PSPL', 'NonPSPL']
      : ['NONE', 'WATCH', 'VARIABLE_ACTIVE', 'MICROLENSING', 'ERUPTIVE_OUTBURST', 'OOD_NOVELTY', 'ANOMALY_CANDIDATE', 'ANOMALY_CONFIRMED'];
    for (const key of order) groups.set(key, []);
    for (const s of stars) {
      const k = colorBy === 'label' ? (s.latest_label || 'Flat') : (s.alert_tier || 'NONE');
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(s);
    }
    const palette = colorBy === 'label' ? CLASS_COLORS : TIER_COLORS;
    for (const [k, arr] of groups.entries()) {
      if (!arr.length) continue;
      traces.push({
        x: arr.map((s) => s.ra_deg),
        y: arr.map((s) => s.dec_deg),
        text: arr.map((s) =>
          `<b>${esc(s.oid)}</b> (${esc(s.field)})<br>Class: <b>${esc(s.latest_label)}</b> · Tier: ${esc(s.alert_tier)}<br>P(NonPSPL): ${fmtProb(s.p_nonpspl)} · P(Micro): ${fmtProb(s.p_micro)}`
        ),
        customdata: arr.map((s) => s.oid),
        mode: 'markers',
        type: 'scattergl',
        name: `${k} (${arr.length})`,
        marker: {
          color: palette[k] || '#94a3b8',
          size: arr.map((s) => (k === 'Flat' || k === 'NONE') ? 6 : (8.5 + Number(s.tier_rank || 0) * 1.4)),
          opacity: (k === 'Flat' || k === 'NONE') ? 0.55 : 0.94,
          line: { width: 0.8, color: 'rgba(255,255,255,0.42)' },
        },
        hovertemplate: '%{text}<extra></extra>',
      });
    }
  } else {
    const vals = stars.map((s) => Number(s[colorBy] || 0));
    traces.push({
      x: stars.map((s) => s.ra_deg),
      y: stars.map((s) => s.dec_deg),
      text: stars.map((s) =>
        `<b>${esc(s.oid)}</b> (${esc(s.field)})<br>Class: <b>${esc(s.latest_label)}</b> · Tier: ${esc(s.alert_tier)}<br>P(NonPSPL): ${fmtProb(s.p_nonpspl)} · P(Micro): ${fmtProb(s.p_micro)}`
      ),
      customdata: stars.map((s) => s.oid),
      mode: 'markers',
      type: 'scattergl',
      name: 'Stars',
      marker: {
        color: vals,
        colorscale: [[0, '#334155'], [0.45, '#38bdf8'], [0.85, '#f59e0b'], [1, '#ff6b4a']],
        cmin: 0, cmax: 1,
        colorbar: { title: colorBy === 'p_nonpspl' ? 'P(NonPSPL)' : 'P(Micro)', thickness: 12 },
        size: vals.map((v) => 6 + v * 11),
        line: { width: 0.7, color: 'rgba(255,255,255,0.35)' },
      },
      hovertemplate: '%{text}<extra></extra>',
    });
  }

  // 6 Roman WFI Bulge Field outlines & labels
  const shapes = ROMAN_WFI_FIELDS.map((f) => ({
    type: 'rect',
    x0: f.ra - f.w / 2, x1: f.ra + f.w / 2,
    y0: f.dec - f.h / 2, y1: f.dec + f.h / 2,
    line: { color: 'rgba(56,189,248,0.28)', width: 1.1, dash: 'dot' },
    fillcolor: 'rgba(56,189,248,0.025)',
    layer: 'below',
  }));
  const annotations = ROMAN_WFI_FIELDS.map((f) => ({
    x: f.ra + f.w / 2 - 0.04, y: f.dec + f.h / 2 - 0.03,
    text: f.name, showarrow: false, xanchor: 'left', yanchor: 'top',
    font: { size: 10, color: 'rgba(125,211,252,0.75)', family: 'JetBrains Mono, monospace' },
  }));

  const cosDec = Math.cos((-29 * Math.PI) / 180);
  await Plotly.react(el, traces, {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(4,7,15,0.72)',
    font: { color: '#cbd5e1', size: 11.5 },
    margin: { l: 58, r: 20, t: 18, b: 46 },
    legend: { orientation: 'h', y: 1.07, x: 0, font: { size: 10.5 } },
    xaxis: {
      title: 'Right Ascension — ICRS (deg, East ←)',
      autorange: 'reversed',
      gridcolor: 'rgba(148,163,184,0.1)',
      scaleanchor: 'y',
      scaleratio: 1 / cosDec,
    },
    yaxis: { title: 'Declination — ICRS (deg)', gridcolor: 'rgba(148,163,184,0.1)' },
    shapes,
    annotations,
  }, { responsive: true });

  el.removeAllListeners?.('plotly_click');
  el.on('plotly_click', (evt) => {
    const oid = evt.points?.[0]?.customdata;
    if (oid) {
      switchView('stream');
      selectStar(oid);
    }
  });
}

/* ---------------------------------------------------------------------- Simulator Lab & CSV Upload */
async function initSimulatorLab() {
  if (!state.simPresets) {
    const data = await apiJson('/api/v1/simulate/presets');
    state.simPresets = data.presets || {};
    renderSimPresetCards();
    selectSimPreset(state.simType);
    await runSimPreview();
  }
}

function renderSimPresetCards() {
  const el = document.getElementById('simPresetCards');
  el.innerHTML = Object.entries(state.simPresets || {}).map(([key, info]) => `
    <button class="preset-card ${key === state.simType ? 'active' : ''}" data-sim-type="${esc(key)}">
      <div class="preset-cat">${esc(info.category)}</div>
      <div class="preset-title">${esc(info.title)}</div>
    </button>`).join('');
  el.querySelectorAll('.preset-card').forEach((btn) => {
    btn.addEventListener('click', () => {
      selectSimPreset(btn.dataset.simType);
      runSimPreview();
    });
  });
}

function selectSimPreset(key) {
  state.simType = key;
  document.querySelectorAll('.preset-card').forEach((c) => c.classList.toggle('active', c.dataset.simType === key));
  const info = state.simPresets[key];
  if (!info) return;
  document.getElementById('simSelectedTitle').textContent = info.title;
  document.getElementById('simSelectedDesc').textContent = info.description;

  const grid = document.getElementById('simParamInputs');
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
  state.simPeriodogram = null;
  if (res.params?.period) {
    state.simPeriod = Number(res.params.period);
    document.getElementById('simPeriodInput').value = state.simPeriod.toFixed(4);
  }

  const lblEl = document.getElementById('simVerdictLabel');
  lblEl.textContent = `BinML: ${res.final_label}`;
  lblEl.style.color = CLASS_COLORS[res.final_label] || '#f8fafc';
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
        <div class="pbar-top"><span>${esc(cls)}</span><strong class="mono">${pct}%</strong></div>
        <div class="pbar-track"><div class="pbar-fill" style="width:${pct}%;background:${CLASS_COLORS[cls] || '#94a3b8'}"></div></div>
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
  } catch (err) {
    showToast(`Simulation error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

async function classifyUploadedCsv() {
  const text = document.getElementById('csvTextarea').value.trim();
  if (!text) { showToast('Paste or drop a CSV/ASCII light curve first'); return; }
  const btn = document.getElementById('btnClassifyUpload');
  btn.disabled = true;
  try {
    const mBaseRaw = parseFloat(document.getElementById('uploadMBase').value);
    const tStartRaw = parseFloat(document.getElementById('uploadTStart').value);
    const payload = { text, filename: state.uploadFilename || 'uploaded.csv', n_steps: 18 };
    if (Number.isFinite(mBaseRaw)) payload.m_base_ref = mBaseRaw;
    if (Number.isFinite(tStartRaw)) payload.t_start = tStartRaw;

    const res = await apiJson('/api/v1/classify/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    renderSimResults(res);
    showToast(`Classified ${payload.filename} → ${res.final_label}`);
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
  state.uploadFilename = 'sample_hot_jupiter.csv';
  document.getElementById('csvTextarea').value = rows.join('\n');
  document.getElementById('uploadFileStatus').textContent = `${rows.length - 1} epochs loaded`;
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
    showToast(`Injected ${res.oid} into live stream at Day ${Number(res.current_day).toFixed(1)}!`);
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
`import requests, pandas as pd

BASE = "${origin}"
# 1. Fetch active 6-class Galactic Bulge alerts (Anomalies, OOD, PSPL, Eruptive, Variables)
alerts = requests.get(f"{BASE}/api/v1/alerts", params={"tier": "ALERTS"}).json()["alerts"]
df = pd.DataFrame(alerts)

# 2. Cone search in Galactic Bulge + Lomb-Scargle periodogram
near = requests.get(f"{BASE}/api/v1/alerts", params={"ra": 267.8, "dec": -29.3, "radius": 0.5}).json()["alerts"]
oid = alerts[0]["oid"] if alerts else near[0]["oid"]
lc = requests.get(f"{BASE}/api/v1/alerts/{oid}/lightcurve").json()
pg = requests.get(f"{BASE}/api/v1/alerts/{oid}/periodogram").json()

# 3. Live Vera C. Rubin / LSST 20-class ELAsTiCC v2 + Class-99 OOD (NOIRLab ANTARES v2 & Fink)
lsst = requests.get(f"{BASE}/api/v1/lsst/alerts", params={"prior_mode": "sky"}).json()["alerts"]
live = requests.post(f"{BASE}/api/v1/lsst/classify/antares-live/ANT2026kwmhflsa73ur").json()

# 4. Universal alert classifier (auto-routes ANY Roman GBTDS/HLTDS/HLWAS or Rubin/LSST packet!)
# requests.post(f"{BASE}/api/v1/classify/alert", json={"packet": your_alert_dict}).json()`;

  const rows = [
    ['BinML Version', esc(prov.binml_version || '1.0.0')],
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
  document.getElementById('runsTableBody').innerHTML = runs.length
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

  const tl = s.roman_timeline || {};
  const tlItems = [
    ['Roman Launch (Falcon Heavy → L2)', tl.launch_date],
    ['First Commissioning Images Released', tl.commissioning_first_images],
    ['Routine Science Operations Begin', tl.science_operations_start],
    ['GBTDS Season 1 (High-Cadence Bulge)', `${tl.gbtds_season1_start} → ${tl.gbtds_season1_end}`],
    ['Earliest Live Bulge Streaming', tl.gbtds_season1_live_alerts_est],
    ['GBTDS Season 2 (Full Prior Baselines)', `${tl.gbtds_season2_start} → ${tl.gbtds_season2_end}`],
    ['SOC L2 Prompt Latency', tl.l2_prompt_latency_hours],
    ['RAPID Kafka Alert Latency after L2', tl.rapid_kafka_latency_after_l2],
  ];
  document.getElementById('timelineBody').innerHTML = tlItems.map(
    ([k, v]) => `<div class="tl-item"><span>${esc(k)}</span><strong class="mono">${esc(v || '—')}</strong></div>`
  ).join('');
}

/* ---------------------------------------------------------------------- Live Rubin / LSST Co-Hosted View */
function buildLsstQueryParams() {
  const L = state.lsst;
  const qp = new URLSearchParams({
    prior_mode: L.priorMode,
    sort: L.sort,
    limit: '200',
  });
  if (L.classFilter) qp.set('top_class', L.classFilter);
  if (L.oodOnly) qp.set('ood_only', 'true');
  if (L.tnsOnly) qp.set('tns_only', 'true');
  if (L.search.trim()) qp.set('search', L.search.trim());
  return qp;
}

function renderLsstClassPills(isV2) {
  const wrap = document.getElementById('lsstClassPills');
  if (!wrap || wrap.dataset.v2Mode === String(Boolean(isV2))) return;
  wrap.dataset.v2Mode = String(Boolean(isV2));
  const pills = isV2
    ? [
        ['', 'All 20', ''],
        ['__OOD__', 'OOD', 'pill-ood'],
        ['__TNS__', 'TNS Only', ''],
        ['SNIa', 'SNIa', ''],
        ['SNII', 'SNII', ''],
        ['TDE', 'TDE', ''],
        ['KN', 'KN', ''],
        ['uLens-Single', 'μLens-1', ''],
        ['uLens-Binary', 'μLens-2', ''],
        ['AGN', 'AGN', ''],
        ['EB', 'EB', ''],
        ['RRL', 'RRL', ''],
      ]
    : [
        ['', 'All 14', ''],
        ['__OOD__', 'Class-99 OOD', 'pill-ood'],
        ['__TNS__', 'TNS Only', ''],
        ['SNIa', 'SNIa', ''],
        ['SNII', 'SNII', ''],
        ['TDE', 'TDE', ''],
        ['muLens-Single', 'μLens', ''],
        ['AGN', 'AGN', ''],
        ['EB', 'EB', ''],
        ['RRL', 'RRL', ''],
      ];
  const curVal = state.lsst.oodOnly ? '__OOD__' : (state.lsst.tnsOnly ? '__TNS__' : state.lsst.classFilter);
  wrap.innerHTML = pills.map(([val, lbl, extra]) =>
    `<button class="filter-pill ${extra} ${val === curVal ? 'active' : ''}" data-lcls="${esc(val)}">${esc(lbl)}</button>`
  ).join('');
}

async function refreshLsstStatus() {
  const st = await apiJson('/api/v1/lsst/status');
  state.lsst.status = st;
  const a = st.alerts || {};
  const m = st.model || {};
  const bs = m.benchmark_summary || {};
  const isV2 = Boolean(m.is_v2);
  renderLsstClassPills(isV2);

  document.getElementById('lsstKpiTotal').textContent = a.total_objects ?? 0;
  document.getElementById('lsstKpiOod').textContent = a.class99_ood_candidates ?? 0;
  document.getElementById('lsstKpiTns').textContent = a.tns_crossmatched ?? 0;
  const ptns = st.prospective_tns || {};
  const tnsSub = document.getElementById('lsstKpiTnsSub');
  if (tnsSub) {
    tnsSub.textContent = ptns.n_classified_tns > 0
      ? `Spec match: ${ptns.top1_match_count}/${ptns.n_classified_tns} top-1 · ${ptns.conformal95_match_count}/${ptns.n_classified_tns} Conf95`
      : 'Confirmed SNe & ATs from Cerro Pachón';
  }
  document.getElementById('lsstLatestMjd').textContent = a.latest_mjd != null ? Number(a.latest_mjd).toFixed(2) : '—';
  const tagEl = document.getElementById('lsstOnlineTag');
  tagEl.textContent = st.online ? (isV2 ? 'v2 · 20-CLASS' : 'v1 · 14-CLASS') : 'NO WEIGHTS';
  tagEl.style.color = st.online ? '#34d399' : '#f59e0b';

  const engLbl = document.getElementById('lsstEngineLabel');
  const engVal = document.getElementById('lsstKpiEngine');
  const engSub = document.getElementById('lsstKpiEngineSub');
  const altBtn = document.getElementById('lsstAltPriorBtn');
  const postHd = document.getElementById('lsstPosteriorHeading');
  const pollTxt = a.last_poll_utc ? `poll ${String(a.last_poll_utc).slice(11, 16)}Z` : 'ready';
  if (isV2) {
    if (engLbl) engLbl.textContent = 'BinML-LSST v2 (ELAsTiCC2)';
    if (engVal) engVal.textContent = bs.elasticc2_20class_sky_acc != null ? `${(bs.elasticc2_20class_sky_acc * 100).toFixed(2)}% 20-Cls` : 'ELAsTiCC v2';
    const b5 = bs.elasticc2_5broad_acc != null ? `5-Broad ${(bs.elasticc2_5broad_acc * 100).toFixed(1)}% · ` : '';
    if (engSub) engSub.innerHTML = `${b5}0-PyTorch · <span class="mono" id="lsstLastPoll">${esc(pollTxt)}</span>`;
    if (altBtn) altBtn.textContent = 'ELAsTiCC Balanced';
    if (postHd) postHd.textContent = '20-Class Calibrated Posterior';
  } else {
    if (engLbl) engLbl.textContent = 'BinML-LSST v1 (PLAsTiCC)';
    if (engVal) engVal.textContent = bs.sky_accuracy != null ? `${(bs.sky_accuracy * 100).toFixed(2)}% Sky` : '94.80% Sky';
    const wll = bs.plasticc_wll_lincc != null ? `WLL ${Number(bs.plasticc_wll_lincc).toFixed(4)} · ` : '';
    if (engSub) engSub.innerHTML = `${wll}0-PyTorch · <span class="mono" id="lsstLastPoll">${esc(pollTxt)}</span>`;
    if (altBtn) altBtn.textContent = 'PLAsTiCC Prior';
    if (postHd) postHd.textContent = '14-Class Calibrated Posterior';
  }
  const dot = document.getElementById('lsstOnlineDot');
  if (dot) dot.classList.toggle('hidden', !st.online);
}

async function refreshLsstAlerts({ skipAutoSelect = false } = {}) {
  const qp = buildLsstQueryParams();
  document.getElementById('btnLsstExportCsv').href = `/api/v1/lsst/alerts.csv?${qp.toString()}`;
  const res = await apiJson(`/api/v1/lsst/alerts?${qp.toString()}`);
  state.lsst.alerts = res.alerts || [];
  document.getElementById('lsstTableCount').textContent = `${state.lsst.alerts.length} / ${res.total ?? state.lsst.alerts.length}`;
  renderLsstTable();
  if (!skipAutoSelect && !state.lsst.currentItem && state.lsst.alerts.length) {
    selectLsstObject(state.lsst.alerts[0].dia_object_id);
  }
}

function renderLsstTable() {
  const tbody = document.getElementById('lsstTableBody');
  const rows = state.lsst.alerts;
  const usePl = state.lsst.priorMode === 'plasticc';
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No stored Rubin/LSST alerts match these filters. Click <b>⟳ Poll ANTARES</b> or paste any live <span class="mono">ANT2026…</span> locus or <span class="mono">diaObjectId</span> in <b>Score Live</b>!</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map((ev) => {
    const cls = usePl ? ev.top_class_plasticc : ev.top_class;
    const prob = Number(usePl ? ev.top_prob_plasticc : ev.top_prob);
    const cset = usePl ? (ev.conformal_set_95_plasticc || []) : (ev.conformal_set_95 || []);
    const col = LSST_CLASS_COLORS[cls] || '#38bdf8';
    const isSel = ev.dia_object_id === state.lsst.selectedOid;
    const catParts = [];
    if (ev.tns_name) catParts.push(`<span class="cat-chip" style="color:#fbbf24">${esc(ev.tns_name)}${ev.tns_type ? ' · ' + esc(ev.tns_type) : ''}</span>`);
    if (ev.simbad_otype) catParts.push(`<span class="cat-chip">SIMBAD:${esc(ev.simbad_otype)}</span>`);
    if (ev.vsx_type) catParts.push(`<span class="cat-chip">VSX:${esc(ev.vsx_type)}</span>`);
    if (!catParts.length && ev.fink_tag) catParts.push(`<span class="muted mono">${esc(ev.fink_tag)}</span>`);
    const csetHtml = cset.length
      ? cset.slice(0, 3).map((c) => `<span class="conformal-chip">${esc(c)}</span>`).join('') + (cset.length > 3 ? `<span class="muted">+${cset.length - 3}</span>` : '')
      : '<span class="ood-badge mono">EMPTY</span>';
    const mahaCol = ev.is_ood_99 ? 'var(--c-ood)' : (ev.is_ood_95 ? 'var(--c-warn)' : 'var(--text)');
    return `
      <tr data-loid="${esc(ev.dia_object_id)}" class="${isSel ? 'selected' : ''}">
        <td>
          <div class="mono" style="font-weight:600;color:var(--text-bright)">${esc(ev.dia_object_id)}</div>
          <div style="margin-top:2px;display:flex;gap:4px;flex-wrap:wrap">${catParts.join('')}</div>
        </td>
        <td>
          <span class="class-badge" style="border-color:${col}55;color:${col};background:${col}18">${esc(cls)}</span>
          ${ev.is_class99_anomaly_candidate ? '<span class="ood-badge mono" style="margin-left:4px">C99</span>' : ''}
        </td>
        <td class="num mono" style="font-weight:600;color:${col}">${(prob * 100).toFixed(1)}%</td>
        <td><div class="conformal-chips">${csetHtml}</div></td>
        <td class="num mono" style="color:${mahaCol}">${Number(ev.mahalanobis_norm_score).toFixed(2)}</td>
        <td class="num mono">${Number(ev.epistemic_jsd).toFixed(3)}</td>
        <td class="num mono muted">${ev.n_valid_obs} · ${ev.latest_mjd != null ? Number(ev.latest_mjd).toFixed(1) : '—'}</td>
      </tr>`;
  }).join('');

  tbody.querySelectorAll('tr[data-loid]').forEach((tr) => {
    tr.addEventListener('click', () => selectLsstObject(tr.dataset.loid));
  });
}

async function selectLsstObject(oid, { throwOnError = false } = {}) {
  if (state.lsst.selectAbort) state.lsst.selectAbort.abort();
  const ctrl = new AbortController();
  state.lsst.selectAbort = ctrl;
  state.lsst.selectedOid = oid;
  document.querySelectorAll('#lsstTableBody tr[data-loid]').forEach((tr) => {
    tr.classList.toggle('selected', tr.dataset.loid === oid);
  });
  try {
    const [detail, lcRes] = await Promise.all([
      apiJson(`/api/v1/lsst/alerts/${encodeURIComponent(oid)}`, { signal: ctrl.signal }),
      apiJson(`/api/v1/lsst/alerts/${encodeURIComponent(oid)}/lightcurve`, { signal: ctrl.signal }),
    ]);
    if (ctrl.signal.aborted) return;
    state.lsst.currentItem = detail;
    state.lsst.currentPhot = lcRes.photometry || {};
    if (state.activeView === 'lsst') {
      const u = new URL(window.location.href);
      u.searchParams.set('view', 'lsst');
      u.searchParams.set('oid', oid);
      window.history.replaceState({}, '', u.toString());
    }
    renderLsstInspector(detail, lcRes.photometry || {});
  } catch (err) {
    if (err.name === 'AbortError') return;
    if (throwOnError) throw err;
    showToast(`Failed to load LSST ${oid}: ${err.message}`);
  }
}

function renderLsstInspector(item, phot) {
  document.getElementById('lsstInspectorEmpty').classList.add('hidden');
  document.getElementById('lsstInspectorContent').classList.remove('hidden');

  const usePl = state.lsst.priorMode === 'plasticc';
  const topCls = usePl ? item.top_class_plasticc : item.top_class;
  const topProb = Number(usePl ? item.top_prob_plasticc : item.top_prob);
  const probs = usePl ? (item.probabilities_plasticc || {}) : (item.probabilities || {});
  const cset = usePl ? (item.conformal_set_95_plasticc || []) : (item.conformal_set_95 || []);
  const col = LSST_CLASS_COLORS[topCls] || '#38bdf8';

  document.getElementById('lsstInspOid').textContent = item.dia_object_id;
  const clsEl = document.getElementById('lsstInspClass');
  clsEl.textContent = `${topCls} (${(topProb * 100).toFixed(1)}%)`;
  clsEl.style.color = col;
  clsEl.style.borderColor = `${col}55`;
  clsEl.style.background = `${col}18`;

  document.getElementById('lsstInspOodBadge').classList.toggle('hidden', !item.is_class99_anomaly_candidate);
  const tnsEl = document.getElementById('lsstInspTnsBadge');
  if (item.tns_name) {
    tnsEl.textContent = `TNS: ${item.tns_name}${item.tns_type ? ' · ' + item.tns_type : ''}`;
    tnsEl.classList.remove('hidden');
  } else {
    tnsEl.classList.add('hidden');
  }

  const ra = item.ra_deg, dec = item.dec_deg;
  document.getElementById('lsstInspCoords').textContent = (ra != null && dec != null)
    ? `RA ${Number(ra).toFixed(5)}° (${raToHms(ra)}) · Dec ${Number(dec).toFixed(5)}° (${decToDms(dec)})`
    : 'Coordinates unavailable';

  const chips = [];
  if (item.hostgal_photoz != null) {
    chips.push(`<span class="meta-chip mono">z_ph ${Number(item.hostgal_photoz).toFixed(3)}${item.hostgal_photoz_err != null ? ' ± ' + Number(item.hostgal_photoz_err).toFixed(3) : ''}</span>`);
  } else {
    chips.push('<span class="meta-chip mono">z_ph none (hostless / pure phot)</span>');
  }
  chips.push(`<span class="meta-chip mono">${item.n_dia_sources ?? 0} det · ${item.n_forced_sources ?? 0} fp</span>`);
  if (item.simbad_otype) chips.push(`<span class="meta-chip">SIMBAD: ${esc(item.simbad_otype)}</span>`);
  if (item.vsx_type) chips.push(`<span class="meta-chip">VSX: ${esc(item.vsx_type)}</span>`);
  if (item.gaia_name) chips.push(`<span class="meta-chip mono">Gaia</span>`);
  if (item.fink_tag) chips.push(`<span class="meta-chip mono">tag:${esc(item.fink_tag)}</span>`);
  document.getElementById('lsstInspMetaChips').innerHTML = chips.join('');

  const isV2 = Boolean(state.lsst.status?.model?.is_v2 || Object.keys(probs).length >= 19);
  const portalBtn = document.getElementById('lsstBtnFinkPortal');
  const antMatch = String(item.fink_main_label || '').startsWith('ANTARES:') ? String(item.fink_main_label).slice(8) : (item.antares_locus_id || '');
  if (antMatch) {
    portalBtn.href = `https://antares.noirlab.edu/loci/${encodeURIComponent(antMatch)}`;
    portalBtn.textContent = 'ANTARES ↗';
  } else {
    portalBtn.href = `https://lsst.fink-portal.org/${encodeURIComponent(item.dia_object_id)}`;
    portalBtn.textContent = 'Fink Portal ↗';
  }
  document.getElementById('lsstInspPriorLabel').textContent = usePl ? (isV2 ? 'ELAsTiCC Balanced' : 'PLAsTiCC Balanced') : 'Rubin-Sky Prior';
  document.getElementById('lsstInspLatency').textContent = item.latency_ms != null ? `${Number(item.latency_ms).toFixed(1)} ms (3×ONNX)` : '3×ONNX CPU';

  // Top 8 sorted probabilities (reusing Roman's crisp .pbar-* classes)
  const sorted = Object.entries(probs).sort((a, b) => Number(b[1]) - Number(a[1])).slice(0, 8);
  document.getElementById('lsstInspProbBars').innerHTML = sorted.map(([name, val]) => {
    const pct = Math.max(0, Math.min(100, Number(val) * 100));
    const c = LSST_CLASS_COLORS[name] || '#38bdf8';
    return `
      <div class="pbar-row">
        <div class="pbar-top">
          <span>${esc(name)}</span>
          <span class="mono" style="color:${c}">${pct.toFixed(1)}%</span>
        </div>
        <div class="pbar-track"><div class="pbar-fill" style="width:${pct.toFixed(1)}%;background:${c}"></div></div>
      </div>`;
  }).join('');

  // Conformal Set & OOD Diagnostics
  const spanDays = (item.latest_mjd != null && item.first_mjd != null) ? (Number(item.latest_mjd) - Number(item.first_mjd)) : null;
  const csetChips = cset.length
    ? cset.map((c) => `<span class="conformal-chip">${esc(c)}</span>`).join('')
    : '<span class="ood-badge mono">EMPTY (OOD)</span>';
  // Compute exact taxonomy hierarchy from active prior's probabilities (5-Way ELAsTiCC v2 OR 4-Way PLAsTiCC v1)
  const scGroups = isV2
    ? {
        'SN-like': ['SNIa', 'SNIa-91bg', 'SNIax', 'SNIbc', 'SNII'],
        Fast: ['KN', 'M-dwarf', 'Dwarf-Nova', 'uLens-Single', 'uLens-Binary'],
        Long: ['SLSN-I', 'TDE', 'ILOT', 'CART', 'PISN'],
        Periodic: ['Cepheid', 'RRL', 'Delta-Scuti', 'EB'],
        AGN: ['AGN'],
      }
    : {
        SN: ['SNIa', 'SNIa-91bg', 'SNIax', 'SNIbc', 'SNII', 'SLSN-I'],
        Exotic: ['TDE', 'KN'],
        AGN: ['AGN'],
        Galactic: ['muLens-Single', 'M-dwarf', 'EB', 'RRL', 'Mira'],
      };
  const sc = {};
  for (const [grp, members] of Object.entries(scGroups)) {
    sc[grp] = members.reduce((acc, m) => acc + Number(probs[m] || 0), 0);
  }
  const scStr = Object.entries(sc).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(' · ');

  let cadenceNote = '';
  if (!isV2 && spanDays !== null && spanDays < 14.0) {
    cadenceNote = `<div class="lsst-cadence-note"><b>Year-1 Rubin Commissioning Cadence:</b> Baseline span is <b>${spanDays.toFixed(1)} d</b> (vs 3-yr PLAsTiCC WFD training). Elevated Mahalanobis distance on rapid multi-night streams honestly reflects this cadence domain shift; verify against the 95% conformal set &amp; TNS/SIMBAD context.</div>`;
  }
  const altLbl = isV2 ? 'Balanced vs Rubin-Sky' : 'PLAsTiCC vs Rubin-Sky';
  document.getElementById('lsstInspDiagnostics').innerHTML = `
    <div>
      <div class="muted" style="margin-bottom:4px">95% Mondrian Conformal Prediction Set (${cset.length} class${cset.length === 1 ? '' : 'es'})</div>
      <div class="conformal-chips">${csetChips}</div>
    </div>
    <div class="lsst-diag-row"><span class="muted">${isV2 ? '5-Way ELAsTiCC Hierarchy' : '4-Way Superclass'}</span><span class="mono" style="font-size:11px">${esc(scStr || '—')}</span></div>
    <div class="lsst-diag-row"><span class="muted">Mahalanobis OOD (norm)</span><strong class="mono" style="color:${item.is_ood_99 ? 'var(--c-ood)' : (item.is_ood_95 ? 'var(--c-warn)' : '#34d399')}">${Number(item.mahalanobis_norm_score).toFixed(3)} ${item.is_ood_99 ? '(>99%)' : (item.is_ood_95 ? '(>95%)' : '(ID)')}</strong></div>
    <div class="lsst-diag-row"><span class="muted">3-Seed Epistemic JSD</span><strong class="mono">${Number(item.epistemic_jsd).toFixed(4)}</strong></div>
    <div class="lsst-diag-row"><span class="muted">${altLbl}</span><span class="mono">${esc(item.top_class_plasticc)} (${(Number(item.top_prob_plasticc) * 100).toFixed(0)}%) vs ${esc(item.top_class)} (${(Number(item.top_prob) * 100).toFixed(0)}%)</span></div>
    ${cadenceNote}
  `;

  renderLsstLightcurve(phot);
}

function renderLsstLightcurve(phot) {
  const el = document.getElementById('lsstLcPlot');
  if (!el || typeof Plotly === 'undefined') return;
  const mjds = phot?.mjd || [];
  const bands = phot?.band || [];
  const fluxes = phot?.flux_fluxcal || phot?.flux || [];
  const errs = phot?.flux_err_fluxcal || phot?.flux_err || [];
  const dets = phot?.detected || [];
  if (!mjds.length) {
    Plotly.react(el, [], { paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', annotations: [{ text: 'No photometry stored', showarrow: false, font: { color: '#94a3b8' } }] });
    return;
  }
  const t0 = Math.min(...mjds);
  const traces = [];
  for (const b of ['u', 'g', 'r', 'i', 'z', 'y']) {
    const dx = [], dy = [], de = [], fx = [], fy = [], fe = [];
    for (let i = 0; i < mjds.length; i++) {
      if (String(bands[i]).toLowerCase() !== b) continue;
      const dt = mjds[i] - t0;
      const fl = fluxes[i];
      const er = errs[i];
      if (dets[i]) { dx.push(dt); dy.push(fl); de.push(er); }
      else { fx.push(dt); fy.push(fl); fe.push(er); }
    }
    const col = LSST_BAND_COLORS[b] || '#38bdf8';
    if (dx.length) {
      traces.push({
        type: 'scatter', mode: 'markers', name: `${b}-band (det)`,
        x: dx, y: dy,
        error_y: state.lsst.showErr ? { type: 'data', array: de, visible: true, thickness: 1, color: `${col}88` } : undefined,
        marker: { color: col, size: 7, line: { color: '#04070f', width: 0.7 } },
        hovertemplate: `<b>${b}</b> det<br>Δt=%{x:.2f} d<br>Flux=%{y:.1f} FLUXCAL<extra></extra>`,
      });
    }
    if (fx.length) {
      traces.push({
        type: 'scatter', mode: 'markers', name: `${b}-band (fp)`, showlegend: !dx.length,
        x: fx, y: fy,
        error_y: state.lsst.showErr ? { type: 'data', array: fe, visible: true, thickness: 0.8, color: `${col}55` } : undefined,
        marker: { color: 'rgba(0,0,0,0)', size: 6, symbol: 'circle-open', line: { color: col, width: 1.5 } },
        hovertemplate: `<b>${b}</b> forced<br>Δt=%{x:.2f} d<br>Flux=%{y:.1f} FLUXCAL<extra></extra>`,
      });
    }
  }
  Plotly.react(el, traces, {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'rgba(4,7,15,0.45)',
    margin: { l: 56, r: 16, t: 10, b: 38 },
    font: { family: 'Inter, sans-serif', size: 11, color: '#cbd5e1' },
    xaxis: { title: `Days since MJD ${t0.toFixed(2)}`, gridcolor: 'rgba(148,163,184,0.12)', zeroline: false },
    yaxis: { title: 'Signed DIA Flux (FLUXCAL, ZP=27.5)', gridcolor: 'rgba(148,163,184,0.12)', zeroline: true, zerolinecolor: 'rgba(148,163,184,0.35)' },
    legend: { orientation: 'h', y: 1.14, x: 0, font: { size: 10 } },
    hovermode: 'closest',
  }, { responsive: true, displaylogo: false });
}

async function runLsstLiveLookup(explicitOid = null) {
  const inp = document.getElementById('lsstLiveOidInput');
  const oid = (explicitOid || inp.value || '').trim();
  if (!oid) { showToast('Enter an ANTARES locus (ANT2026…) or Rubin diaObjectId'); return; }
  const btn = document.getElementById('btnLsstLiveLookup');
  btn.disabled = true;
  btn.textContent = 'Fetching…';
  try {
    const isAntares = /^ANT/i.test(oid);
    const ep = isAntares
      ? `/api/v1/lsst/classify/antares-live/${encodeURIComponent(oid)}`
      : `/api/v1/lsst/classify/fink-live/${encodeURIComponent(oid)}`;
    const res = await apiJson(ep, { method: 'POST' });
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
    state.lsst.selectedOid = res.dia_object_id;
    state.lsst.currentItem = merged;
    state.lsst.currentPhot = res.photometry || {};
    renderLsstInspector(merged, res.photometry || {});
    showToast(`Scored live Rubin ${res.dia_object_id}: ${sc.top_class} (${(Number(sc.top_prob) * 100).toFixed(1)}%) in ${sc.latency_ms} ms!`);
  } catch (err) {
    showToast(`Live Rubin lookup failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = '⚡ Score Live';
  }
}

async function pollLsstFink() {
  const btn = document.getElementById('btnLsstPoll');
  btn.disabled = true;
  btn.textContent = 'Polling…';
  try {
    const res = await apiJson('/api/v1/lsst/ingest/poll', {
      method: 'POST',
      headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ source: 'both', per_tag: 30, max_total: 40, include_fp: true }),
    });
    showToast(`Polled ANTARES v2 + Fink: scored ${res.scored} live Rubin objects (${res.errors} skipped)`);
    await refreshLsstStatus();
    await refreshLsstAlerts();
  } catch (err) {
    showToast(`Live poll failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = '⟳ Poll ANTARES';
  }
}

async function initLsstView({ skipAutoSelect = false } = {}) {
  try {
    await refreshLsstStatus();
    await refreshLsstAlerts({ skipAutoSelect });
    state.lsst.loaded = true;
  } catch (err) {
    showToast(`LSST load error: ${err.message}`);
  }
}

function switchView(name, { skipLsstAutoSelect = false } = {}) {
  state.activeView = name;
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.view === name));
  document.getElementById('view-stream').classList.toggle('hidden', name !== 'stream');
  document.getElementById('view-lsst').classList.toggle('hidden', name !== 'lsst');
  document.getElementById('view-skymap').classList.toggle('hidden', name !== 'skymap');
  document.getElementById('view-simulator').classList.toggle('hidden', name !== 'simulator');
  document.getElementById('view-api').classList.toggle('hidden', name !== 'api');
  document.getElementById('streamFilters').classList.toggle('hidden', name !== 'stream');
  document.getElementById('telemetrySection').classList.toggle('hidden', name !== 'stream');
  if (name === 'lsst') return initLsstView({ skipAutoSelect: skipLsstAutoSelect });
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
    if (state.activeView === 'skymap') renderSkymap().catch(() => {});
    if (res.season_complete) {
      stopAutoPlay();
      showToast('72-day GBTDS season complete!');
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
  b.textContent = '▶ Play';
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
  b.textContent = '⏸ Pause';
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
  document.querySelectorAll('.tab').forEach((t) => t.addEventListener('click', () => switchView(t.dataset.view)));

  document.querySelectorAll('#tierPills .filter-pill').forEach((p) => {
    p.addEventListener('click', () => { setActiveTier(p.dataset.tier); refreshAlerts(); });
  });
  document.querySelectorAll('#telemetrySection .kpi-tile[data-kpi-tier]').forEach((tile) => {
    tile.addEventListener('click', () => { switchView('stream'); setActiveTier(tile.dataset.kpiTier); refreshAlerts(); });
  });

  document.getElementById('btnUnvettedOnly').addEventListener('click', (e) => {
    state.vettingFilter = state.vettingFilter === 'UNVETTED' ? 'ALL' : 'UNVETTED';
    e.currentTarget.classList.toggle('active', state.vettingFilter === 'UNVETTED');
    refreshAlerts();
  });

  document.getElementById('sortSelect').addEventListener('change', (e) => { state.sort = e.target.value; refreshAlerts(); });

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

  // Inspector plot controls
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

  // Aladin FOV + Survey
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
    renderSimLightcurveView();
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
  document.getElementById('btnLoadSampleCsv').addEventListener('click', loadSampleTransitCsv);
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
  document.getElementById('skymapColorBy').addEventListener('change', renderSkymap);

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
      document.querySelectorAll('#lsstPriorMode .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.prior === state.lsst.priorMode));
      refreshLsstAlerts();
      if (state.lsst.currentItem) renderLsstInspector(state.lsst.currentItem, state.lsst.currentPhot || {});
    });
  });
  document.getElementById('lsstClassPills').addEventListener('click', (e) => {
    const p = e.target.closest('.filter-pill');
    if (!p) return;
    const v = p.dataset.lcls;
    document.querySelectorAll('#lsstClassPills .filter-pill').forEach((x) => x.classList.toggle('active', x === p));
    state.lsst.oodOnly = (v === '__OOD__');
    state.lsst.tnsOnly = (v === '__TNS__');
    state.lsst.classFilter = (v && !v.startsWith('__')) ? v : '';
    refreshLsstAlerts();
  });
  document.getElementById('lsstTileTotal').addEventListener('click', () => {
    document.querySelector('#lsstClassPills .filter-pill[data-lcls=""]')?.click();
  });
  document.getElementById('lsstTileOod').addEventListener('click', () => {
    document.querySelector('#lsstClassPills .filter-pill[data-lcls="__OOD__"]')?.click();
  });
  document.getElementById('lsstTileTns').addEventListener('click', () => {
    document.querySelector('#lsstClassPills .filter-pill[data-lcls="__TNS__"]')?.click();
  });
  let lsstSearchTimer = null;
  document.getElementById('lsstSearchInput').addEventListener('input', (e) => {
    state.lsst.search = e.target.value;
    clearTimeout(lsstSearchTimer);
    lsstSearchTimer = setTimeout(refreshLsstAlerts, 200);
  });
  document.getElementById('lsstSortSelect').addEventListener('change', (e) => {
    state.lsst.sort = e.target.value;
    refreshLsstAlerts();
  });
  document.getElementById('btnLsstLiveLookup').addEventListener('click', () => runLsstLiveLookup());
  document.getElementById('lsstLiveOidInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') runLsstLiveLookup();
  });
  document.getElementById('btnLsstPoll').addEventListener('click', pollLsstFink);
  document.getElementById('btnLsstErrBars').addEventListener('click', (e) => {
    state.lsst.showErr = !state.lsst.showErr;
    e.currentTarget.classList.toggle('active', state.lsst.showErr);
    if (state.lsst.currentPhot) renderLsstLightcurve(state.lsst.currentPhot);
  });

  // Modals + Escape handling
  const tlModal = document.getElementById('timelineModal');
  const subModal = document.getElementById('subscribeModal');
  document.getElementById('btnTimeline').addEventListener('click', () => tlModal.classList.remove('hidden'));
  document.getElementById('btnCloseModal').addEventListener('click', () => tlModal.classList.add('hidden'));
  tlModal.addEventListener('click', (e) => { if (e.target === tlModal) tlModal.classList.add('hidden'); });

  document.getElementById('btnSubscribe').addEventListener('click', openSubscribeModal);
  document.getElementById('btnCloseSubModal').addEventListener('click', () => subModal.classList.add('hidden'));
  subModal.addEventListener('click', (e) => { if (e.target === subModal) subModal.classList.add('hidden'); });

  // Scoped keyboard shortcuts (stream view only + global Escape for modals)
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      tlModal.classList.add('hidden');
      subModal.classList.add('hidden');
      return;
    }
    if (state.activeView !== 'stream') return;
    if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
    if (e.key === '/') {
      e.preventDefault();
      document.getElementById('searchInput').focus();
    } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (!state.alerts.length) return;
      e.preventDefault();
      const idx = state.alerts.findIndex((a) => a.oid === state.selectedOid);
      const next = e.key === 'ArrowDown'
        ? Math.min(state.alerts.length - 1, idx + 1)
        : Math.max(0, idx <= 0 ? 0 : idx - 1);
      selectStar(state.alerts[next].oid);
      const tr = document.querySelector(`#alertTableBody tr[data-oid="${CSS.escape(state.alerts[next].oid)}"]`);
      tr?.scrollIntoView({ block: 'nearest' });
    } else if (e.key === 'ArrowRight' && state.status?.replay_enabled) {
      stepReplay();
    }
  });
}

async function boot() {
  // Capture URL deep-link parameters BEFORE Roman refreshAlerts() mutates history state!
  const initParams = new URLSearchParams(window.location.search);
  const initialView = initParams.get('view');
  const initialOid = initParams.get('oid');

  wireEvents();
  setActiveTier(state.tier); // Ensures unified pill + KPI active highlight on boot (no dual active state!)
  try {
    if (initialView === 'lsst') {
      state.activeView = 'lsst';
    }
    await refreshStatus();
    if (initialView === 'lsst') {
      await switchView('lsst', { skipLsstAutoSelect: Boolean(initialOid) });
      if (initialOid) {
        document.getElementById('lsstLiveOidInput').value = initialOid;
        selectLsstObject(initialOid, { throwOnError: true }).catch(() => runLsstLiveLookup(initialOid));
      }
      refreshAlerts().catch(() => {});
    } else {
      await refreshAlerts();
    }
  } catch (err) {
    showToast(`Startup error: ${err.message}`);
  }
}

window.addEventListener('DOMContentLoaded', boot);
