/* Roman·BinML Observatory Dashboard Client */
const CLASS_COLORS = {
  NonPSPL: '#ff6b4a',
  PSPL: '#38bdf8',
  Eruptive: '#34d399',
  PeriodicVar: '#818cf8',
  LongPeriodVar: '#c084fc',
  Flat: '#475569',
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
  simPresets: null,
  simType: 'transit',
  simSeed: 20261210,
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

function raToHms(raDeg) {
  const hrs = ((Number(raDeg) % 360) + 360) % 360 / 15;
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

function setActiveTier(tier) {
  state.tier = tier;
  document.querySelectorAll('#tierPills .filter-pill').forEach((p) => {
    p.classList.toggle('active', p.dataset.tier === tier);
  });
  document.querySelectorAll('.kpi-tile').forEach((t) => {
    t.classList.toggle('active', t.dataset.kpiTier === tier);
  });
}

async function refreshStatus() {
  const s = await apiJson('/api/v1/status');
  state.status = s;
  const prov = s.provenance || {};

  const badge = document.getElementById('modeBadge');
  const label = s.mode === 'live' ? 'LIVE' : `REPLAY · ${(prov.replay_source || 'sim').toUpperCase()}`;
  badge.innerHTML = `<span class="pulse-dot"></span> ${esc(label)}`;
  badge.className = `status-pill ${s.mode === 'live' ? 'is-live' : ''}`;

  document.getElementById('replayControls').classList.toggle('hidden', !s.replay_enabled);
  document.getElementById('truthToggleWrap').classList.toggle('hidden', !s.replay_enabled);
  const injBtn = document.getElementById('btnSimInject');
  if (injBtn) injBtn.classList.toggle('hidden', !s.replay_enabled);

  const day = Number(s.current_day || 0);
  document.getElementById('seasonDayLabel').textContent = `Day ${day.toFixed(1)} / 72.0`;
  document.getElementById('seasonProgress').style.width = `${Math.min(100, (day / 72) * 100)}%`;
  document.getElementById('btnStep').disabled = day >= 72.0;

  const c = s.counts || {};
  const total = Number(c.total || 0);
  const nConf = Number(c.anomaly_confirmed || 0);
  const nCand = Number(c.anomaly_candidate || 0);
  const nPspl = Number(c.microlensing || 0);
  const nErupt = Number(c.eruptive_outburst ?? c.eruptive ?? 0);
  const nPer = Number(c.periodic_var || 0);
  const nLpv = Number(c.long_period_var || 0);
  const nFlat = Math.max(0, total - (nConf + nCand + nPspl + nErupt + nPer + nLpv));

  document.getElementById('kpiTotal').textContent = total;
  document.getElementById('kpiConfirmed').textContent = nConf;
  document.getElementById('kpiCandSub').textContent = nCand;
  document.getElementById('kpiPspl').textContent = nPspl;
  document.getElementById('kpiEruptive').textContent = nErupt;
  document.getElementById('kpiPeriodic').textContent = nPer;
  document.getElementById('kpiLpv').textContent = nLpv;

  const anomThresh = Number(prov.anomaly_threshold || 0.9563);
  document.getElementById('kpiThresh').textContent = anomThresh.toFixed(3);
  const evoLbl = document.getElementById('evoThreshLabel');
  if (evoLbl) evoLbl.textContent = anomThresh.toFixed(4);

  const msPerEv = prov.last_ms_per_event != null ? `${Number(prov.last_ms_per_event).toFixed(2)} ms/star` : 'ready';
  document.getElementById('kpiLatencyInline').textContent = `${msPerEv} (${(prov.backend || 'cpu').toUpperCase()})`;
  document.getElementById('kpiBackendShort').textContent = (prov.backend || 'CPU').toUpperCase();

  document.getElementById('lastIngestLabel').textContent = prov.last_ingest_utc
    ? `UTC ${prov.last_ingest_utc.slice(11, 19)}`
    : '';

  // Render live 6-class population spectrum bar
  const denom = Math.max(total, 1);
  const segs = [
    ['NonPSPL', nConf + nCand],
    ['PSPL', nPspl],
    ['Eruptive', nErupt],
    ['PeriodicVar', nPer],
    ['LongPeriodVar', nLpv],
    ['Flat', nFlat],
  ].filter(([, v]) => v > 0);
  document.getElementById('populationSpectrum').innerHTML = segs
    .map(([k, v]) => `<div class="spectrum-seg" style="width:${(v / denom * 100).toFixed(2)}%;background:${CLASS_COLORS[k]}" title="${k}: ${v} stars (${(v / denom * 100).toFixed(1)}%)"></div>`)
    .join('');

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
  document.getElementById('tableCount').textContent = `${data.count} / ${data.total} stars`;
  document.getElementById('btnExportCsv').href =
    `/api/v1/alerts.csv?tier=${encodeURIComponent(state.tier)}&min_p_nonpspl=${state.minPNonpspl}`;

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

    const segs = [
      ['NonPSPL', ev.p_nonpspl],
      ['PSPL', ev.p_pspl],
      ['Eruptive', ev.p_eruptive],
      ['PeriodicVar', ev.p_periodic],
      ['LongPeriodVar', ev.p_lpv],
      ['Flat', ev.p_flat],
    ].map(([k, v]) =>
      `<div class="mix-seg" style="width:${(Number(v) * 100).toFixed(1)}%;background:${CLASS_COLORS[k]}" title="${k}: ${(Number(v) * 100).toFixed(1)}%"></div>`
    ).join('');

    const tierLabel = String(ev.alert_tier || 'NONE')
      .replace('ANOMALY_', '')
      .replace('ERUPTIVE_OUTBURST', 'ERUPTIVE')
      .replace('VARIABLE_ACTIVE', ev.latest_label === 'PeriodicVar' ? 'PERIODIC' : 'LONG-PER');

    const truthTd = state.includeTruth
      ? `<td class="truth-col mono" style="font-size:11px;color:#fde68a">${esc(ev.sim_truth || '—')}</td>`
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
        <td class="center persist-dots" title="${pers} consecutive updates ≥ threshold">${dots}</td>
        <td><span class="${xmCls}">${esc(xm)}</span></td>
        ${truthTd}
      </tr>
    `;
  }).join('');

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
  const lblEl = document.getElementById('inspLabel');
  lblEl.textContent = ev.latest_label;
  lblEl.style.color = CLASS_COLORS[ev.latest_label] || '#f8fafc';

  document.getElementById('inspCoords').textContent =
    `${raToHms(ev.ra_deg)}  ${decToDms(ev.dec_deg)}  ·  (${Number(ev.ra_deg).toFixed(4)}°, ${Number(ev.dec_deg).toFixed(4)}°)  ·  l=${Number(ev.galactic_l).toFixed(2)}° b=${Number(ev.galactic_b).toFixed(2)}°`;

  document.getElementById('inspBaseline').textContent =
    `F146 Base: ${Number(ev.m_base_ref).toFixed(3)} mag (${ev.baseline_source})`;

  // Compute observed F146 peak brightening relative to baseline
  const f146Pts = (lc.bands && lc.bands.F146) || [];
  let peakDeltaStr = 'Δm —';
  if (f146Pts.length) {
    const brightest = Math.min(...f146Pts.map((p) => Number(p.mag)));
    const dm = brightest - Number(ev.m_base_ref);
    peakDeltaStr = `Peak ΔF146: ${dm >= 0 ? '+' : ''}${dm.toFixed(2)} mag`;
  }
  document.getElementById('inspPeakDelta').textContent = peakDeltaStr;
  document.getElementById('inspNdet').textContent =
    `Epochs F146:${ev.n_f146} · F087:${ev.n_f087} · F213:${ev.n_f213}`;

  document.getElementById('btnOpenBrahmaand').href = detail.brahmaand_deep_link || '#';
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
          <span style="color:${Number(c.prob) > 0.2 ? '#f8fafc' : '#94a3b8'}">${esc(c.cls)}</span>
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
      name: band,
      marker: {
        color: BAND_COLORS[band],
        size: band === 'F146' ? 4.2 : 6,
        opacity: band === 'F146' ? 0.85 : 0.95,
      },
      hovertemplate: `<b>${band}</b> Day %{x:.2f} · <b>%{y:.3f} mag</b><extra></extra>`,
    });
  }

  const maxDay = Math.max(Number(state.status?.current_day || 2), 4);
  const xEnd = Math.min(72, maxDay + 1.5);
  const layout = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(4,7,15,0.6)',
    font: { color: '#94a3b8', size: 11, family: 'Inter, sans-serif' },
    margin: { l: 50, r: 14, t: 8, b: 36 },
    hovermode: 'closest',
    xaxis: {
      title: 'Season Day',
      range: [0, xEnd],
      gridcolor: 'rgba(148,163,184,0.08)',
      zeroline: false,
    },
    yaxis: {
      title: 'AB Mag (bright ↑)',
      autorange: 'reversed',
      gridcolor: 'rgba(148,163,184,0.08)',
    },
    showlegend: false,
    shapes: [{
      type: 'line',
      x0: 0, x1: xEnd,
      y0: ev.m_base_ref, y1: ev.m_base_ref,
      line: { color: 'rgba(148,163,184,0.45)', width: 1.1, dash: 'dash' },
    }],
    annotations: [{
      x: xEnd * 0.98,
      y: ev.m_base_ref,
      xanchor: 'right',
      yanchor: 'bottom',
      text: `m_base ${Number(ev.m_base_ref).toFixed(2)}`,
      showarrow: false,
      font: { size: 9.5, color: '#94a3b8', family: 'JetBrains Mono, monospace' },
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
    ['NonPSPL', 'p_nonpspl', 2.5],
    ['PSPL', 'p_pspl', 2.0],
    ['Eruptive', 'p_eruptive', 1.8],
    ['PeriodicVar', 'p_periodic', 1.5],
    ['LongPeriodVar', 'p_lpv', 1.5],
    ['Flat', 'p_flat', 1.1],
  ];

  const traces = series.map(([name, key, width]) => ({
    x: days,
    y: evo.map((r) => r[key]),
    mode: 'lines+markers',
    name,
    line: { color: CLASS_COLORS[name], width, shape: 'spline', smoothing: 0.4 },
    marker: { size: 4 },
    hovertemplate: `%{y:.3f}`,
  }));

  const xMax = Math.max(10, Math.min(72, (days[days.length - 1] || 2) + 2));
  const layout = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(4,7,15,0.6)',
    font: { color: '#94a3b8', size: 11, family: 'Inter, sans-serif' },
    margin: { l: 44, r: 14, t: 6, b: 34 },
    hovermode: 'x unified',
    xaxis: {
      title: 'Season Day (2-day cadence)',
      range: [0, xMax],
      gridcolor: 'rgba(148,163,184,0.08)',
    },
    yaxis: {
      title: 'Prob',
      range: [-0.03, 1.06],
      gridcolor: 'rgba(148,163,184,0.08)',
    },
    legend: { orientation: 'h', y: 1.18, x: 0, font: { size: 10 } },
    shapes: [{
      type: 'line',
      x0: 0, x1: xMax, y0: thresh, y1: thresh,
      line: { color: 'rgba(255,107,74,0.75)', width: 1.2, dash: 'dot' },
    }],
  };
  Plotly.react(el, traces, layout, { displayModeBar: false, responsive: true });
}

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
      </div>
    `;
  }).join('');
}

function renderAladinCutout(raDeg, decDeg) {
  const box = document.getElementById('aladinContainer');
  if (!window.A) {
    box.innerHTML = `<div class="muted" style="padding:20px">Aladin Lite unavailable offline.<br>${Number(raDeg).toFixed(5)}°, ${Number(decDeg).toFixed(5)}°</div>`;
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
  if (colorBy === 'label') {
    marker = {
      color: stars.map((s) => CLASS_COLORS[s.latest_label] || '#64748b'),
      size: stars.map((s) => s.latest_label === 'Flat' ? 6 : (8.5 + Number(s.tier_rank || 0) * 1.4)),
      line: { width: 0.9, color: 'rgba(255,255,255,0.45)' },
    };
  } else if (colorBy === 'tier') {
    marker = {
      color: stars.map((s) => tierColors[s.alert_tier] || '#475569'),
      size: stars.map((s) => 6.5 + Number(s.tier_rank || 0) * 2.2),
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
      `<b>${esc(s.oid)}</b> (${esc(s.field)})<br>Class: <b>${esc(s.latest_label)}</b> · Tier: ${esc(s.alert_tier)}<br>P(NonPSPL): ${fmtProb(s.p_nonpspl)} · P(Micro): ${fmtProb(s.p_micro)}`
    ),
    customdata: stars.map((s) => s.oid),
    mode: 'markers',
    type: 'scattergl',
    marker,
    hovertemplate: '%{text}<extra></extra>',
  };

  const layout = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(4,7,15,0.72)',
    font: { color: '#cbd5e1', size: 12 },
    margin: { l: 60, r: 24, t: 18, b: 48 },
    xaxis: { title: 'Right Ascension — ICRS (deg, East ←)', autorange: 'reversed', gridcolor: 'rgba(148,163,184,0.1)' },
    yaxis: { title: 'Declination — ICRS (deg)', gridcolor: 'rgba(148,163,184,0.1)' },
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
# 1. Fetch active 6-class Galactic Bulge alerts (Anomalies, PSPL, Eruptive, Variables)
alerts = requests.get(f"{BASE}/api/v1/alerts", params={"tier": "ALERTS"}).json()["alerts"]
df = pd.DataFrame(alerts)

# 2. Cone search in Galactic Bulge (RA, Dec, radius in deg)
near = requests.get(f"{BASE}/api/v1/alerts", params={"ra": 267.8, "dec": -29.3, "radius": 0.5}).json()["transients"]

# 3. Pull multi-band photometry + streaming 6-class probability history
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
    ['Earliest Live Bulge Streaming', tl.gbtds_season1_live_alerts_est],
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
  document.getElementById('view-simulator').classList.toggle('hidden', name !== 'simulator');
  document.getElementById('view-api').classList.toggle('hidden', name !== 'api');
  document.getElementById('streamFilters').classList.toggle('hidden', name !== 'stream');
  if (name === 'skymap') renderSkymap();
  if (name === 'simulator') initSimulatorLab();
}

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
    </button>
  `).join('');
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
  const entries = Object.entries(info.defaults || {});
  grid.innerHTML = entries.map(([k, v]) => {
    if (typeof v === 'boolean') {
      return `
        <div class="sim-field">
          <label>${esc(k)}</label>
          <label class="toggle-chip" style="justify-content:space-between">
            <span>Enabled</span>
            <input type="checkbox" data-sim-param="${esc(k)}" ${v ? 'checked' : ''} />
          </label>
        </div>
      `;
    }
    const step = Number.isInteger(v) ? '1' : '0.01';
    return `
      <div class="sim-field">
        <label>${esc(k)}</label>
        <input type="number" step="${step}" value="${esc(v)}" data-sim-param="${esc(k)}" />
      </div>
    `;
  }).join('');
}

function collectSimParams() {
  const params = {};
  document.querySelectorAll('[data-sim-param]').forEach((inp) => {
    const k = inp.dataset.simParam;
    if (inp.type === 'checkbox') {
      params[k] = inp.checked;
    } else {
      const val = parseFloat(inp.value);
      if (Number.isFinite(val)) params[k] = val;
    }
  });
  return params;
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
    const lblEl = document.getElementById('simVerdictLabel');
    lblEl.textContent = `BinML: ${res.final_label}`;
    lblEl.style.color = CLASS_COLORS[res.final_label] || '#f8fafc';
    const topP = Number(res.final_probabilities?.[res.final_label] || 0);
    document.getElementById('simVerdictMeta').textContent =
      `Simulated: ${res.label_hint} · Confidence ${(topP * 100).toFixed(1)}% · m_base ${Number(res.m_base_ref).toFixed(2)}`;

    // Plot simulated multi-band light curve
    if (window.Plotly) {
      const traces = [];
      for (const band of ['F146', 'F087', 'F213']) {
        const pts = (res.bands && res.bands[band]) || [];
        if (!pts.length) continue;
        traces.push({
          x: pts.map((p) => p.day),
          y: pts.map((p) => p.mag),
          mode: 'markers',
          type: 'scattergl',
          name: band,
          marker: { color: BAND_COLORS[band], size: band === 'F146' ? 4 : 5.8, opacity: 0.88 },
          hovertemplate: `<b>${band}</b> Day %{x:.2f} · %{y:.3f} mag<extra></extra>`,
        });
      }
      Plotly.react('simLcPlot', traces, {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(4,7,15,0.6)',
        font: { color: '#94a3b8', size: 11 },
        margin: { l: 50, r: 14, t: 8, b: 36 },
        xaxis: { title: 'Season Day (0–72 d)', range: [0, 72], gridcolor: 'rgba(148,163,184,0.08)' },
        yaxis: { title: 'AB Mag (bright ↑)', autorange: 'reversed', gridcolor: 'rgba(148,163,184,0.08)' },
        showlegend: false,
        shapes: [{
          type: 'line', x0: 0, x1: 72, y0: res.m_base_ref, y1: res.m_base_ref,
          line: { color: 'rgba(148,163,184,0.45)', width: 1.1, dash: 'dash' },
        }],
      }, { displayModeBar: false, responsive: true });

      const evo = res.evolution || [];
      const days = evo.map((r) => r.day);
      const series = [
        ['NonPSPL', 'p_nonpspl', 2.4],
        ['PSPL', 'p_pspl', 2.0],
        ['Eruptive', 'p_eruptive', 1.8],
        ['PeriodicVar', 'p_periodic', 1.6],
        ['LongPeriodVar', 'p_lpv', 1.6],
        ['Flat', 'p_flat', 1.1],
      ];
      const evoTraces = series.map(([name, key, width]) => ({
        x: days, y: evo.map((r) => r[key]), mode: 'lines+markers', name,
        line: { color: CLASS_COLORS[name], width, shape: 'spline', smoothing: 0.35 },
        marker: { size: 4 },
      }));
      Plotly.react('simEvoPlot', evoTraces, {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(4,7,15,0.6)',
        font: { color: '#94a3b8', size: 11 },
        margin: { l: 44, r: 14, t: 6, b: 34 },
        hovermode: 'x unified',
        xaxis: { title: 'Season Day Revealed', range: [0, 72], gridcolor: 'rgba(148,163,184,0.08)' },
        yaxis: { title: 'Prob', range: [-0.03, 1.06], gridcolor: 'rgba(148,163,184,0.08)' },
        legend: { orientation: 'h', y: 1.18, x: 0, font: { size: 10 } },
        shapes: [{
          type: 'line', x0: 0, x1: 72, y0: Number(res.threshold || 0.9563), y1: Number(res.threshold || 0.9563),
          line: { color: 'rgba(255,107,74,0.75)', width: 1.2, dash: 'dot' },
        }],
      }, { displayModeBar: false, responsive: true });
    }

    const pairs = Object.entries(res.final_probabilities || {}).sort((a, b) => b[1] - a[1]);
    document.getElementById('simProbBars').innerHTML = pairs.map(([cls, p]) => {
      const pct = (Number(p) * 100).toFixed(1);
      return `
        <div class="pbar-row">
          <div class="pbar-top"><span>${esc(cls)}</span><strong class="mono">${pct}%</strong></div>
          <div class="pbar-track"><div class="pbar-fill" style="width:${pct}%;background:${CLASS_COLORS[cls] || '#94a3b8'}"></div></div>
        </div>
      `;
    }).join('');
  } catch (err) {
    showToast(`Simulation error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

async function injectSimulatedStar() {
  const btn = document.getElementById('btnSimInject');
  btn.disabled = true;
  try {
    const res = await apiJson('/api/v1/simulate/inject', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        event_type: state.simType,
        params: collectSimParams(),
        seed: state.simSeed,
      }),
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
  if (state.autoPlayTimer) {
    clearTimeout(state.autoPlayTimer);
    state.autoPlayTimer = null;
  }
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
    btn.textContent = 'Run Cross-Match';
  }
}

function wireEvents() {
  document.querySelectorAll('.tab').forEach((t) => {
    t.addEventListener('click', () => switchView(t.dataset.view));
  });

  document.querySelectorAll('#tierPills .filter-pill').forEach((p) => {
    p.addEventListener('click', () => {
      setActiveTier(p.dataset.tier);
      refreshAlerts();
    });
  });

  // Clicking any of the 6-class KPI tiles filters the stream directly
  document.querySelectorAll('.kpi-tile').forEach((tile) => {
    tile.addEventListener('click', () => {
      switchView('stream');
      setActiveTier(tile.dataset.kpiTier);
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
    searchDebounce = setTimeout(refreshAlerts, 200);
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
      showToast('Shareable star link copied!');
    } catch {
      showToast(window.location.href);
    }
  });

  document.getElementById('btnCopySnippet').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(document.getElementById('pythonSnippet').textContent);
      showToast('Python API snippet copied!');
    } catch {
      showToast('Copy failed — select code manually');
    }
  });

  document.getElementById('btnSimPreview').addEventListener('click', runSimPreview);
  document.getElementById('btnSimInject').addEventListener('click', injectSimulatedStar);
  document.getElementById('btnSimRandomSeed').addEventListener('click', () => {
    state.simSeed = Math.floor(Math.random() * 900000) + 100000;
    runSimPreview();
  });

  // Keyboard shortcuts for high-speed astronomer vetting (↑/↓ navigate stars, → step +2d, / search)
  window.addEventListener('keydown', (e) => {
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
