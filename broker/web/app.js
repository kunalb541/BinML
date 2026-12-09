/* Roman·BinML Observatory Dashboard client */
const CLASS_COLORS = {
  NonPSPL: '#ff6b4a',
  PSPL: '#38bdf8',
  PeriodicVar: '#818cf8',
  LongPeriodVar: '#c084fc',
  Eruptive: '#34d399',
  Flat: '#64748b',
};

const BAND_COLORS = {
  F146: '#38bdf8',
  F087: '#f59e0b',
  F213: '#f43f5e',
};

const state = {
  status: null,
  alerts: [],
  selectedOid: null,
  tier: 'ALERTS',
  sort: 'priority',
  minPNonpspl: 0,
  search: '',
  includeTruth: false,
  autoPlayActive: false,
  autoPlayTimer: null,
  stepping: false,
  aladinInstance: null,
  aladinInitializing: false,
  aladinTarget: null,
  currentDetail: null,
};

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtProb(v) {
  return Number(v ?? 0).toFixed(3);
}

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add('hidden'), 2800);
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, opts);
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${txt}`);
  }
  return resp.json();
}

function parseConeSearch(text) {
  const m = text.trim().match(/^(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)(?:\s*,\s*(\d+(?:\.\d+)?))?$/);
  if (!m) return null;
  return { ra: parseFloat(m[1]), dec: parseFloat(m[2]), radius: m[3] ? parseFloat(m[3]) : 0.25 };
}

async function refreshStatus() {
  const s = await apiJson('/api/v1/status');
  state.status = s;
  const prov = s.provenance || {};

  const badge = document.getElementById('modeBadge');
  badge.textContent = s.mode === 'live' ? 'LIVE' : `REPLAY · ${(prov.replay_source || 'sim').toUpperCase()}`;
  badge.className = `pill ${s.mode === 'live' ? 'pill-live' : 'pill-mode'}`;

  document.getElementById('replayControls').classList.toggle('hidden', !s.replay_enabled);
  document.getElementById('truthToggleWrap').classList.toggle('hidden', !s.replay_enabled);

  const day = Number(s.current_day || 0);
  document.getElementById('seasonDayLabel').textContent = `Day ${day.toFixed(1)} / 72.0`;
  document.getElementById('seasonProgress').style.width = `${Math.min(100, (day / 72) * 100)}%`;
  document.getElementById('btnStep').disabled = day >= 72.0;

  const c = s.counts || {};
  document.getElementById('kpiTotal').textContent = c.total ?? 0;
  document.getElementById('kpiConfirmed').textContent = c.anomaly_confirmed ?? 0;
  document.getElementById('kpiEruptive').textContent = c.eruptive_outburst ?? c.eruptive ?? 0;
  const nMicro = (c.microlensing ?? 0) + (c.anomaly_confirmed ?? 0) + (c.anomaly_candidate ?? 0);
  const nVars = (c.periodic_var ?? 0) + (c.long_period_var ?? 0);
  document.getElementById('kpiMicro').textContent = `${nMicro} · ${nVars}`;
  document.getElementById('kpiVarBreakdown').textContent =
    `ML: ${nMicro} · Periodic: ${c.periodic_var ?? 0} · LPV: ${c.long_period_var ?? 0}`;
  const anomThresh = Number(prov.anomaly_threshold || 0.9563);
  document.getElementById('kpiThresh').textContent = anomThresh.toFixed(3);
  const evoLbl = document.getElementById('evoThreshLabel');
  if (evoLbl) evoLbl.textContent = anomThresh.toFixed(4);

  const msPerEv = prov.last_ms_per_event != null ? `${Number(prov.last_ms_per_event).toFixed(2)} ms/star` : '—';
  document.getElementById('kpiLatency').textContent = msPerEv;
  document.getElementById('kpiBackend').textContent =
    `${(prov.backend || 'cpu').toUpperCase()} · ${prov.weights_name || 'gapaware'} · SHA ${(prov.weights_sha256 || '').slice(0, 8)}`;

  document.getElementById('lastIngestLabel').textContent = prov.last_ingest_utc
    ? `Last ingest: ${prov.last_ingest_utc}`
    : '';

  renderProvenanceAndApi(s);
}

async function refreshAlerts() {
  const params = new URLSearchParams({
    tier: state.tier,
    sort: state.sort,
    min_p_nonpspl: String(state.minPNonpspl),
    limit: '300',
    include_truth: state.includeTruth ? 'true' : 'false',
  });
  const cone = parseConeSearch(state.search);
  if (cone) {
    params.set('ra', String(cone.ra));
    params.set('dec', String(cone.dec));
    params.set('radius', String(cone.radius));
  } else if (state.search.trim()) {
    params.set('search', state.search.trim());
  }

  const data = await apiJson(`/api/v1/alerts?${params.toString()}`);
  state.alerts = data.alerts || [];
  document.getElementById('tableCount').textContent =
    `Showing ${data.count} of ${data.total} matching stars · Season Day ${Number(data.current_day || 0).toFixed(1)}`;
  document.getElementById('btnExportCsv').href =
    `/api/v1/alerts.csv?tier=${encodeURIComponent(state.tier)}&min_p_nonpspl=${state.minPNonpspl}`;

  renderAlertTable();

  if (state.selectedOid) {
    await selectStar(state.selectedOid, { silentMissing: true });
  } else if (state.alerts.length > 0) {
    const urlOid = new URLSearchParams(window.location.search).get('oid');
    const initial = urlOid || state.alerts[0].oid;
    await selectStar(initial, { silentMissing: true });
  }
}

function renderAlertTable() {
  const tbody = document.getElementById('alertTableBody');
  const truthHeaders = document.querySelectorAll('.truth-col');
  truthHeaders.forEach((th) => th.classList.toggle('hidden', !state.includeTruth));

  if (!state.alerts.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="empty-cell">No stars match current filters. Try switching to <b>All Stars</b> or stepping <b>+2 Days</b>.</td></tr>`;
    return;
  }

  const rowsHtml = state.alerts.map((ev) => {
    const sel = ev.oid === state.selectedOid ? 'selected' : '';
    const dP = Number(ev.delta_p_nonpspl || 0);
    const dCls = dP >= 0.05 ? 'delta-up' : (dP <= -0.05 ? 'delta-down' : 'muted');
    const dStr = `${dP >= 0 ? '+' : ''}${dP.toFixed(3)}`;
    const pReq = state.status?.provenance?.persistence_required || 2;
    const pers = Number(ev.persistence_nonpspl || 0);
    const dots = Array.from({ length: pReq }, (_, i) =>
      `<span class="${i < pers ? 'persist-hi' : 'persist-lo'}">●</span>`
    ).join('');

    const xm = String(ev.xmatch_summary || 'UNMATCHED');
    const xmCls = xm.startsWith('VSX') || xm.startsWith('SIMBAD_VAR')
      ? 'xmatch-badge xmatch-var'
      : (xm.startsWith('GAIA') || xm.startsWith('SIMBAD') ? 'xmatch-badge xmatch-gaia' : 'xmatch-badge');

    const segs = [
      ['NonPSPL', ev.p_nonpspl],
      ['PSPL', ev.p_pspl],
      ['PeriodicVar', ev.p_periodic],
      ['LongPeriodVar', ev.p_lpv],
      ['Eruptive', ev.p_eruptive],
      ['Flat', ev.p_flat],
    ].map(([k, v]) => `<div class="mix-seg" style="width:${(Number(v) * 100).toFixed(1)}%;background:${CLASS_COLORS[k]}" title="${k}: ${(Number(v) * 100).toFixed(1)}%"></div>`).join('');

    const tierLabel = String(ev.alert_tier || 'NONE')
      .replace('ANOMALY_', '')
      .replace('ERUPTIVE_OUTBURST', 'ERUPTIVE')
      .replace('VARIABLE_ACTIVE', ev.latest_label === 'PeriodicVar' ? 'PERIODIC' : 'LONG-PER');
    const truthTd = state.includeTruth
      ? `<td class="truth-col mono" style="font-size:11px;color:#cbd5e1">${esc(ev.sim_truth || '—')}</td>`
      : '';

    const anomThresh = Number(state.status?.provenance?.anomaly_threshold || 0.9563);
    return `
      <tr class="${sel}" data-oid="${esc(ev.oid)}">
        <td><span class="tier-badge tier-${esc(ev.alert_tier)}">${esc(tierLabel)}</span></td>
        <td>
          <div class="event-oid mono">${esc(ev.oid)}</div>
          <div class="event-sub mono">${esc(ev.field)} · ${Number(ev.ra_deg).toFixed(3)}°, ${Number(ev.dec_deg).toFixed(3)}°</div>
        </td>
        <td><div class="mix-bar">${segs}</div></td>
        <td class="num mono" style="color:${ev.p_nonpspl >= anomThresh ? 'var(--c-nonpspl)' : '#f8fafc'};font-weight:${ev.p_nonpspl >= 0.5 ? 600 : 400}">${fmtProb(ev.p_nonpspl)}</td>
        <td class="num mono ${dCls}">${dStr}</td>
        <td class="num mono" style="color:var(--c-pspl)">${fmtProb(ev.p_micro)}</td>
        <td class="center persist-dots" title="${pers} consecutive updates above threshold">${dots}</td>
        <td><span class="${xmCls}">${esc(xm)}</span></td>
        ${truthTd}
      </tr>
    `;
  }).join('');

  tbody.innerHTML = rowsHtml;
  tbody.querySelectorAll('tr[data-oid]').forEach((tr) => {
    tr.addEventListener('click', () => selectStar(tr.dataset.oid));
  });
}

async function selectStar(oid, { silentMissing = false } = {}) {
  try {
    const truthQ = state.includeTruth ? '?include_truth=true' : '';
    const [detail, lc] = await Promise.all([
      apiJson(`/api/v1/alerts/${encodeURIComponent(oid)}${truthQ}`),
      apiJson(`/api/v1/alerts/${encodeURIComponent(oid)}/lightcurve`),
    ]);
    state.selectedOid = oid;
    state.currentDetail = detail;

    // Update URL deep link without page reload
    const u = new URL(window.location.href);
    u.searchParams.set('oid', oid);
    window.history.replaceState({}, '', u.toString());

    document.querySelectorAll('#alertTableBody tr').forEach((tr) => {
      tr.classList.toggle('selected', tr.dataset.oid === oid);
    });

    renderInspector(detail, lc);
  } catch (err) {
    if (!silentMissing) showToast(`Failed to load ${oid}: ${err.message}`);
  }
}

function renderInspector(detail, lc) {
  const ev = detail.event;
  document.getElementById('inspectorEmpty').classList.add('hidden');
  document.getElementById('inspectorContent').classList.remove('hidden');

  document.getElementById('inspOid').textContent = ev.oid;
  const tierEl = document.getElementById('inspTier');
  tierEl.textContent = ev.alert_tier;
  tierEl.className = `tier-badge tier-${ev.alert_tier}`;
  document.getElementById('inspLabel').textContent = ev.latest_label;

  document.getElementById('inspCoords').textContent =
    `ICRS ${Number(ev.ra_deg).toFixed(5)}°, ${Number(ev.dec_deg).toFixed(5)}°  ·  Gal (l=${Number(ev.galactic_l).toFixed(3)}°, b=${Number(ev.galactic_b).toFixed(3)}°)  ·  ${ev.field}`;
  document.getElementById('inspBaseline').textContent =
    `F146 Quiescent Baseline: ${Number(ev.m_base_ref).toFixed(3)} mag (${ev.baseline_source})`;

  document.getElementById('inspNdet').textContent =
    `F146: ${ev.n_f146} · F087: ${ev.n_f087} · F213: ${ev.n_f213} epochs`;
  document.getElementById('btnOpenBrahmaand').href = detail.brahmaand_deep_link || '#';
  document.getElementById('btnEventCsv').href = `/api/v1/alerts/${encodeURIComponent(ev.oid)}/export.csv`;

  const truthBadge = document.getElementById('inspTruthBadge');
  truthBadge.textContent = ev.sim_truth ? `Sim truth: ${ev.sim_truth}` : '';

  renderProbBars(detail.probabilities || []);
  renderLightcurvePlot(ev, lc);
  renderEvolutionPlot(detail.evolution || []);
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
          <span>${esc(c.cls)}</span>
          <strong class="mono">${pct}%</strong>
        </div>
        <div class="pbar-track">
          <div class="pbar-fill" style="width:${pct}%;background:${col}"></div>
        </div>
      </div>
    `;
  }).join('');
}

function renderLightcurvePlot(ev, lc) {
  const el = document.getElementById('lcPlot');
  if (!window.Plotly) {
    el.innerHTML = '<div class="muted" style="padding:20px">Plotly.js unavailable offline.</div>';
    return;
  }
  const t0 = Number(lc.t_start_mjd || 0);
  const traces = [];
  for (const band of ['F146', 'F087', 'F213']) {
    const pts = (lc.bands && lc.bands[band]) || [];
    if (!pts.length) continue;
    traces.push({
      x: pts.map((p) => +(p.mjd - t0).toFixed(4)),
      y: pts.map((p) => p.mag),
      mode: 'markers',
      type: 'scattergl',
      name: `${band} (${pts.length})`,
      marker: {
        color: BAND_COLORS[band],
        size: band === 'F146' ? 4 : 6,
        opacity: band === 'F146' ? 0.8 : 0.95,
      },
      hovertemplate: `<b>${band}</b><br>Day %{x:.2f}<br>Mag %{y:.3f}<extra></extra>`,
    });
  }

  const maxDay = Math.max(Number(state.status?.current_day || 2), 4);
  const layout = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(3,6,14,0.65)',
    font: { color: '#cbd5e1', size: 11, family: 'Inter, sans-serif' },
    margin: { l: 48, r: 12, t: 8, b: 36 },
    xaxis: {
      title: 'Days Since GBTDS Season Start',
      range: [0, Math.min(72, maxDay + 1)],
      gridcolor: 'rgba(148,163,184,0.1)',
      zeroline: false,
    },
    yaxis: {
      title: 'AB Mag (bright ↑)',
      autorange: 'reversed',
      gridcolor: 'rgba(148,163,184,0.1)',
    },
    legend: { orientation: 'h', y: 1.14, x: 0, font: { size: 10.5 } },
    shapes: [{
      type: 'line',
      x0: 0, x1: Math.min(72, maxDay + 1),
      y0: ev.m_base_ref, y1: ev.m_base_ref,
      line: { color: 'rgba(148,163,184,0.55)', width: 1, dash: 'dash' },
    }],
  };
  Plotly.react(el, traces, layout, { displayModeBar: false, responsive: true });
}

function renderEvolutionPlot(evo) {
  const el = document.getElementById('evoPlot');
  if (!window.Plotly) return;
  const days = evo.map((r) => r.day);
  const thresh = Number(state.status?.provenance?.anomaly_threshold || 0.9563);

  const series = [
    ['NonPSPL', 'p_nonpspl', 2.6],
    ['PSPL', 'p_pspl', 2.0],
    ['PeriodicVar', 'p_periodic', 1.4],
    ['LongPeriodVar', 'p_lpv', 1.4],
    ['Eruptive', 'p_eruptive', 1.4],
    ['Flat', 'p_flat', 1.2],
  ];

  const traces = series.map(([name, key, width]) => ({
    x: days,
    y: evo.map((r) => r[key]),
    mode: 'lines+markers',
    name,
    line: { color: CLASS_COLORS[name], width },
    marker: { size: 4 },
    hovertemplate: `<b>${name}</b> Day %{x:.1f}: %{y:.3f}<extra></extra>`,
  }));

  const layout = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(3,6,14,0.65)',
    font: { color: '#cbd5e1', size: 11, family: 'Inter, sans-serif' },
    margin: { l: 44, r: 12, t: 8, b: 36 },
    xaxis: {
      title: 'Season Day (2-day updates)',
      range: [0, Math.max(10, Math.min(72, (days[days.length - 1] || 2) + 2))],
      gridcolor: 'rgba(148,163,184,0.1)',
    },
    yaxis: {
      title: 'Probability',
      range: [-0.03, 1.05],
      gridcolor: 'rgba(148,163,184,0.1)',
    },
    legend: { orientation: 'h', y: 1.16, x: 0, font: { size: 10 } },
    shapes: [{
      type: 'line',
      x0: 0, x1: 72, y0: thresh, y1: thresh,
      line: { color: '#ff6b4a', width: 1.2, dash: 'dot' },
    }],
  };
  Plotly.react(el, traces, layout, { displayModeBar: false, responsive: true });
}

function renderXmatchCards(matches) {
  const el = document.getElementById('inspXmatchGrid');
  if (!matches || !matches.length) {
    el.innerHTML = `<div class="muted" style="grid-column:1/-1">Not cross-matched yet. Click <b>Run Live Cross-Match</b> to query SIMBAD TAP, AAVSO VSX, and ESA Gaia DR3 (cached in SQLite).</div>`;
    return;
  }
  el.innerHTML = matches.map((m) => {
    const isHit = Boolean(m.matched);
    const isVar = isHit && (m.catalog === 'VSX' || String(m.otype || '').includes('V'));
    const cardCls = isVar ? 'xm-card xm-var' : (isHit ? 'xm-card xm-hit' : 'xm-card');
    let main = 'No match within cone';
    let sub = m.status === 'error' ? `Error: ${m.raw?.error || 'timeout'}` : 'Uncatalogued at position';
    if (isHit) {
      main = m.match_name || 'Matched source';
      const parts = [];
      if (m.otype) parts.push(`Type: ${m.otype}`);
      if (m.sep_arcsec != null) parts.push(`Sep: ${Number(m.sep_arcsec).toFixed(2)}"`);
      if (m.period_days != null) parts.push(`P=${Number(m.period_days).toFixed(3)} d`);
      if (m.mag_g != null) parts.push(`G=${Number(m.mag_g).toFixed(2)}`);
      if (m.bp_rp != null) parts.push(`BP-RP=${Number(m.bp_rp).toFixed(2)}`);
      if (m.parallax_mas != null) parts.push(`ϖ=${Number(m.parallax_mas).toFixed(2)} mas`);
      sub = parts.join(' · ');
    }
    return `
      <div class="${cardCls}">
        <div class="xm-cat">${esc(m.catalog)}</div>
        <div class="xm-main">${esc(main)}</div>
        <div class="xm-sub mono">${esc(sub)}</div>
      </div>
    `;
  }).join('');
}

function renderAladinCutout(raDeg, decDeg) {
  const box = document.getElementById('aladinContainer');
  if (!window.A) {
    box.innerHTML = `<div class="muted" style="padding:20px">Aladin Lite unavailable offline. Coordinates: ${Number(raDeg).toFixed(5)}°, ${Number(decDeg).toFixed(5)}°</div>`;
    return;
  }
  const survey = document.getElementById('aladinSurvey').value;
  state.aladinTarget = { raDeg, decDeg, survey };
  if (state.aladinInstance) {
    state.aladinInstance.setImageSurvey(survey);
    state.aladinInstance.gotoRaDec(raDeg, decDeg);
    return;
  }
  if (state.aladinInitializing) return;
  state.aladinInitializing = true;
  window.A.init.then(() => {
    const tgt = state.aladinTarget || { raDeg, decDeg, survey };
    state.aladinInstance = window.A.aladin('#aladinContainer', {
      survey: tgt.survey,
      fov: 0.08,
      target: `${tgt.raDeg} ${tgt.decDeg}`,
      showReticle: true,
      showZoomControl: true,
      showFullscreenControl: false,
      showLayersControl: false,
      showGotoControl: false,
    });
    state.aladinInitializing = false;
  }).catch(() => {
    state.aladinInitializing = false;
  });
}

async function renderSkymap() {
  const data = await apiJson('/api/v1/skymap');
  const stars = data.stars || [];
  const el = document.getElementById('skymapPlot');
  if (!window.Plotly) return;
  const colorBy = document.getElementById('skymapColorBy').value;

  const tierColors = {
    ANOMALY_CONFIRMED: '#ff6b4a',
    ANOMALY_CANDIDATE: '#f59e0b',
    ERUPTIVE_OUTBURST: '#34d399',
    MICROLENSING: '#38bdf8',
    VARIABLE_ACTIVE: '#c084fc',
    WATCH: '#818cf8',
    NONE: '#475569',
  };

  let marker;
  if (colorBy === 'tier') {
    marker = {
      color: stars.map((s) => tierColors[s.alert_tier] || '#475569'),
      size: stars.map((s) => 6 + Number(s.tier_rank || 0) * 3.2),
      line: { width: 0.8, color: 'rgba(255,255,255,0.4)' },
    };
  } else {
    const vals = stars.map((s) => Number(s[colorBy] || 0));
    marker = {
      color: vals,
      colorscale: [[0, '#334155'], [0.45, '#38bdf8'], [0.85, '#f59e0b'], [1, '#ff6b4a']],
      cmin: 0, cmax: 1,
      colorbar: { title: colorBy === 'p_nonpspl' ? 'P(NonPSPL)' : 'P(Micro)', thickness: 12 },
      size: vals.map((v) => 6 + v * 11),
      line: { width: 0.7, color: 'rgba(255,255,255,0.35)' },
    };
  }

  const trace = {
    x: stars.map((s) => s.ra_deg),
    y: stars.map((s) => s.dec_deg),
    text: stars.map((s) =>
      `<b>${esc(s.oid)}</b> (${esc(s.field)})<br>Tier: ${esc(s.alert_tier)}<br>Label: ${esc(s.latest_label)}<br>P(NonPSPL): ${fmtProb(s.p_nonpspl)} · P(Micro): ${fmtProb(s.p_micro)}`
    ),
    customdata: stars.map((s) => s.oid),
    mode: 'markers',
    type: 'scattergl',
    marker,
    hovertemplate: '%{text}<extra></extra>',
  };

  const layout = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(3,6,14,0.72)',
    font: { color: '#cbd5e1', size: 12 },
    margin: { l: 60, r: 24, t: 16, b: 48 },
    xaxis: { title: 'Right Ascension — ICRS (deg, East ←)', autorange: 'reversed', gridcolor: 'rgba(148,163,184,0.12)' },
    yaxis: { title: 'Declination — ICRS (deg)', gridcolor: 'rgba(148,163,184,0.12)' },
  };
  await Plotly.react(el, [trace], layout, { responsive: true });
  el.removeAllListeners?.('plotly_click');
  el.on('plotly_click', (evt) => {
    const oid = evt.points?.[0]?.customdata;
    if (oid) {
      switchView('stream');
      selectStar(oid);
    }
  });
}

function renderProvenanceAndApi(s) {
  const prov = s.provenance || {};
  const origin = window.location.origin;

  document.getElementById('pythonSnippet').textContent =
`import requests, pandas as pd

BASE = "${origin}"
# 1. Fetch confirmed binary/planetary microlensing alerts
alerts = requests.get(f"{BASE}/api/v1/alerts", params={"tier": "ANOMALY_CONFIRMED"}).json()["alerts"]
df = pd.DataFrame(alerts)

# 2. Cone search near Galactic Bulge (RA, Dec, radius in deg)
near = requests.get(f"{BASE}/api/v1/alerts", params={"ra": 267.8, "dec": -29.3, "radius": 0.5}).json()["transients"]

# 3. Pull multi-band light curve + streaming probability evolution
oid = alerts[0]["oid"] if alerts else near[0]["oid"]
lc = requests.get(f"{BASE}/api/v1/alerts/{oid}/lightcurve").json()
evo = requests.get(f"{BASE}/api/v1/alerts/{oid}/probabilities").json()["evolution"]`;

  const rows = [
    ['BinML Version', esc(prov.binml_version || '1.0.0')],
    ['Checkpoint', `${esc(prov.weights_name)} (${esc(prov.backend)})`],
    ['Weights SHA-256', `<span class="mono">${esc((prov.weights_sha256 || '').slice(0, 24))}…</span>`],
    ['Anomaly Threshold (90% purity)', `<span class="mono">${Number(prov.anomaly_threshold || 0).toFixed(6)}</span>`],
    ['Persistence Policy', `${esc(prov.persistence_required)} consecutive ${esc(s.step_days)}d updates`],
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
    ['Earliest Live Bulge Alert Stream', tl.gbtds_season1_live_alerts_est],
    ['GBTDS Season 2 (Full Prior Baselines)', `${tl.gbtds_season2_start} → ${tl.gbtds_season2_end}`],
    ['SOC L2 Prompt Latency', tl.l2_prompt_latency_hours],
    ['RAPID Kafka Alert Latency after L2', tl.rapid_kafka_latency_after_l2],
  ];
  document.getElementById('timelineBody').innerHTML = tlItems.map(
    ([k, v]) => `<div class="tl-item"><span>${esc(k)}</span><strong class="mono">${esc(v || '—')}</strong></div>`
  ).join('');
}

function switchView(name) {
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.view === name));
  document.getElementById('view-stream').classList.toggle('hidden', name !== 'stream');
  document.getElementById('view-skymap').classList.toggle('hidden', name !== 'skymap');
  document.getElementById('view-api').classList.toggle('hidden', name !== 'api');
  document.getElementById('streamFilters').classList.toggle('hidden', name !== 'stream');
  if (name === 'skymap') renderSkymap();
}

async function stepReplay() {
  if (state.stepping) return;
  state.stepping = true;
  const btn = document.getElementById('btnStep');
  btn.disabled = true;
  try {
    const res = await apiJson('/api/v1/replay/step', { method: 'POST' });
    await refreshStatus();
    await refreshAlerts();
    if (res.season_complete) {
      stopAutoPlay();
      showToast('72-day GBTDS season complete!');
    } else {
      showToast(`Day ${Number(res.day_hi).toFixed(1)}: scored ${res.n_events_updated} stars in ${Number(res.inference_ms).toFixed(0)} ms (${res.n_confirmed} confirmed anomalies)`);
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
  if (state.autoPlayTimer) {
    clearTimeout(state.autoPlayTimer);
    state.autoPlayTimer = null;
  }
  const b = document.getElementById('btnAutoPlay');
  b.textContent = '▶ Auto';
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
  if (state.autoPlayActive) {
    stopAutoPlay();
    return;
  }
  state.autoPlayActive = true;
  const b = document.getElementById('btnAutoPlay');
  b.textContent = '⏸ Pause';
  b.classList.add('btn-active');
  autoPlayLoop();
}

async function runLiveXmatch() {
  if (!state.selectedOid) return;
  const btn = document.getElementById('btnRunXmatch');
  btn.disabled = true;
  btn.textContent = 'Querying TAP…';
  try {
    const res = await apiJson(`/api/v1/alerts/${encodeURIComponent(state.selectedOid)}/xmatch`, { method: 'POST' });
    renderXmatchCards(res.matches || []);
    showToast(`Cross-match ${res.cached ? '(cached)' : 'complete'}: ${res.summary}`);
    await refreshAlerts();
  } catch (err) {
    showToast(`Cross-match failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Run Live Cross-Match';
  }
}

function wireEvents() {
  document.querySelectorAll('.tab').forEach((t) => {
    t.addEventListener('click', () => switchView(t.dataset.view));
  });

  document.querySelectorAll('#tierPills .filter-pill').forEach((p) => {
    p.addEventListener('click', () => {
      document.querySelectorAll('#tierPills .filter-pill').forEach((x) => x.classList.remove('active'));
      p.classList.add('active');
      state.tier = p.dataset.tier;
      refreshAlerts();
    });
  });

  document.getElementById('sortSelect').addEventListener('change', (e) => {
    state.sort = e.target.value;
    refreshAlerts();
  });

  let searchDebounce = null;
  document.getElementById('searchInput').addEventListener('input', (e) => {
    state.search = e.target.value;
    clearTimeout(searchDebounce);
    searchDebounce = setTimeout(refreshAlerts, 220);
  });

  let sliderDebounce = null;
  document.getElementById('minPSlider').addEventListener('input', (e) => {
    state.minPNonpspl = parseFloat(e.target.value);
    document.getElementById('minPVal').textContent = state.minPNonpspl.toFixed(2);
    clearTimeout(sliderDebounce);
    sliderDebounce = setTimeout(refreshAlerts, 150);
  });

  document.getElementById('truthToggle').addEventListener('change', (e) => {
    state.includeTruth = e.target.checked;
    refreshAlerts();
  });

  document.getElementById('btnStep').addEventListener('click', stepReplay);
  document.getElementById('btnAutoPlay').addEventListener('click', toggleAutoPlay);
  document.getElementById('btnReset').addEventListener('click', async () => {
    stopAutoPlay();
    const btn = document.getElementById('btnReset');
    btn.disabled = true;
    try {
      showToast('Resetting 72-day season to Day 16…');
      await apiJson('/api/v1/replay/reset?bootstrap_days=16', { method: 'POST' });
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
  document.getElementById('aladinSurvey').addEventListener('change', () => {
    if (state.currentDetail) {
      const ev = state.currentDetail.event;
      renderAladinCutout(ev.ra_deg, ev.dec_deg);
    }
  });
  document.getElementById('skymapColorBy').addEventListener('change', renderSkymap);

  document.getElementById('btnShareLink').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      showToast('Shareable star link copied to clipboard!');
    } catch {
      showToast(window.location.href);
    }
  });

  const modal = document.getElementById('timelineModal');
  document.getElementById('btnTimeline').addEventListener('click', () => modal.classList.remove('hidden'));
  document.getElementById('btnCloseModal').addEventListener('click', () => modal.classList.add('hidden'));
  modal.addEventListener('click', (e) => { if (e.target === modal) modal.classList.add('hidden'); });
}

async function boot() {
  wireEvents();
  try {
    await refreshStatus();
    await refreshAlerts();
  } catch (err) {
    showToast(`Startup error: ${err.message}`);
  }
}

window.addEventListener('DOMContentLoaded', boot);
