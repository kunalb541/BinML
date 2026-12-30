// Run offline with node --test tests/test_rubin_cutouts.cjs (Node 18+).
const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFileSync } = require('node:fs');
const app = readFileSync(require.resolve('../broker/web/app.js'), 'utf8');

const oid = '313976545432567829';
const point = { dsid: '3835945178796313728', band: 'g', mjd: 61001.1 };

function fixture() {
  const classList = { add() {}, remove() {}, toggle() {} };
  const link = { querySelector: () => ({ classList }), removeAttribute(k) { delete this[k]; } };
  const img = { parentElement: link, classList, src: '', removeAttribute() { this.src = ''; }, async decode() {} };
  const caption = {};
  const requests = [];
  const headers = { 'Content-Type': 'image/png', 'X-Cutout-Kind': 'science', 'X-DiaSourceId': point.dsid,
                    'X-Band': point.band, 'X-Mjd-Tai': String(point.mjd) };
  const ctx = {
    window: { addEventListener() {}, matchMedia: () => ({ matches: false }) },
    document: { getElementById: id => id === 'lsstCutoutImg' ? img : caption, querySelectorAll: () => [] },
    URL, AbortController,
    fetch: async url => {
      requests.push(url);
      return new Response('PNG fixture', { headers });
    },
  };
  vm.runInNewContext(app, ctx);
  return { ctx, headers, requests, img, link, caption };
}

test('missing or rounded epoch IDs never request the latest image', async () => {
  const { ctx, requests, img, link } = fixture();
  for (const dsid of [null, '', Number(point.dsid)]) {
    await ctx.loadLsstStamp(img, 'science', oid, {}, { ...point, dsid });
  }
  assert.equal(requests.length, 0);
  assert.equal(link.href, undefined);
});

test('epoch links keep the exact clicked source and requested image kind', async () => {
  const { ctx, headers, img, link } = fixture();
  for (const kind of ['science', 'template', 'difference']) {
    headers['X-Cutout-Kind'] = kind;
    await ctx.loadLsstStamp(img, kind, oid, {}, point);
    assert.equal(link.href, `/api/v1/lsst/alerts/${oid}/cutout?kind=${kind}&dia_source_id=${point.dsid}`);
  }
  URL.revokeObjectURL(img.src);
});

test('all returned metadata must agree with the selected cutout', async () => {
  for (const mismatch of [{ 'X-DiaSourceId': '123' }, { 'X-Band': 'r' }, { 'X-Mjd-Tai': '61002' },
                           { 'X-Cutout-Kind': 'template' }]) {
    const { ctx, headers, img, link, requests } = fixture();
    Object.assign(headers, mismatch);
    await ctx.loadLsstStamp(img, 'science', oid, {}, point);
    assert.equal(requests[0], `/api/v1/lsst/alerts/${oid}/cutout?kind=science&dia_source_id=${point.dsid}`);
    assert.equal(link.href, undefined);
    assert.equal(img.src, '');
  }
});

test('switching preview kind during decoding keeps the newer image and its pinned source', async () => {
  const { ctx, headers, img, link, caption } = fixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  let release;
  const decoding = new Promise(start => {
    img.decode = () => new Promise(resolve => { release = resolve; start(); });
  });
  lsst.cutoutMode = 'science';
  const slow = ctx.renderLsstCutout({ dia_object_id: oid });
  await decoding;
  img.decode = async () => {};
  lsst.cutoutMode = headers['X-Cutout-Kind'] = 'difference';
  headers['X-DiaSourceId'] = '124';
  await ctx.renderLsstCutout({ dia_object_id: oid });
  release();
  await slow;
  assert.match(link.href, /kind=difference&dia_source_id=124$/);
  assert.match(caption.textContent, /Latest Difference.*g band/);
  URL.revokeObjectURL(img.src);
});

function curveFixture() {
  const { ctx, requests } = fixture();
  const fields = {};
  const lsst = vm.runInNewContext('state.lsst', ctx);
  lsst.selectedOid = oid;
  ctx.document.getElementById = id => (fields[id] ??= {
    classList: { add() {}, remove() {}, toggle() {} }, on() {},
  });
  ctx.resetLsstEpochCutout = ctx.renderLsstProbCurve = () => {};
  ctx.Plotly = ctx.window.Plotly = { react(el, traces, layout) { Object.assign(el, { traces, layout }); } };
  const item = { dia_object_id: oid, latest_mjd: point.mjd, n_valid_obs: 1, updated_at: '2026-12-25T15:00:00Z' };
  const revised = { ...item, updated_at: '2026-12-25T15:12:00Z' };
  const curve = { dia_object_id: oid, mjd: [point.mjd], band: ['i'], mag: [20], dia_source_id: [point.dsid] };
  return { ctx, fields, lsst, requests, item, revised, curve };
}

test('a repaired Rubin history invalidates cached IDs even with unchanged observation time and count', async () => {
  const { ctx, lsst, requests, item, revised, curve } = curveFixture();
  ctx.apiJson = async url => {
    requests.push(url);
    return requests.length === 1 ? { ...curve, dia_source_id: [null] } : curve;
  };
  await ctx.renderLsstAntaresGraph(item);
  await ctx.renderLsstAntaresGraph({ ...item });
  assert.equal(requests.length, 1);
  assert.equal(lsst.epochPoints[0].dsid, '');
  await ctx.renderLsstAntaresGraph(revised);
  assert.equal(requests.length, 2);
  assert.equal(lsst.epochPoints[0].dsid, point.dsid);
  assert.equal(lsst.antaresCache[oid].itemUpdatedAt, revised.updated_at);
});

test('stale ANTARES responses and errors cannot overwrite a newer refresh for the same Rubin ID', async () => {
  const { ctx, lsst, fields, requests, item, revised, curve } = curveFixture();
  ctx.apiJson = () => new Promise((resolve, reject) => requests.push({ resolve, reject }));
  const first = ctx.renderLsstAntaresGraph(item);
  const second = ctx.renderLsstAntaresGraph(item, { forceRefresh: true });
  const latest = ctx.renderLsstAntaresGraph(revised, { forceRefresh: true });
  requests[0].reject(Error('stale'));
  await first;
  assert.equal(fields.btnLsstGraphRefresh.disabled, true);
  assert.match(fields.lsstLcPlot.layout.annotations[0].text, /Refreshing/);
  requests[2].resolve(curve);
  await latest;
  requests[1].resolve({ ...curve, dia_source_id: ['123'] });
  await second;
  assert.equal(fields.btnLsstGraphRefresh.disabled, false);
  assert.equal(lsst.epochPoints[0].dsid, point.dsid);
  assert.equal(lsst.antaresCache[oid].payload, curve);
});

test('only show a model cutout when the selected result used it', () => {
  const { ctx, caption } = fixture();
  const model = { top_class: 'EB', dia_source_id: point.dsid, stamp_meta: { psf_flux_njy: -27 } };
  ctx.renderLsstXmatchCards({ v91_physics_refined: model, v5_cutout_refined: { ...model } });
  assert.doesNotMatch(caption.innerHTML, /diaSourceId/);
  for (const result of [{ v5_cutout_refined: model },
                        { v91_physics_refined: { ...model, modalities_used: ['Cutout'] } }]) {
    ctx.renderLsstXmatchCards(result);
    assert.match(caption.innerHTML, /highest .SNR. cutout.*3835945178796313728.*-27.00 nJy/);
  }
});

test('the Rubin queue starts with the object list directly below its title and count', () => {
  const html = readFileSync(require.resolve('../broker/web/index.html'), 'utf8');
  const queue = html.match(/<section [^>]*aria-label="Rubin alert queue">([\s\S]*?)<\/section>/)[1];
  assert.match(queue, /id="lsstTableCount"[^>]*>[^<]*<\/span>\s*<\/div>\s*<div class="queue-list-wrap">\s*<div [^>]*id="lsstTableBody"/);
  assert.doesNotMatch(queue, /<details|Stream health|Catalog review|Earlier Rubin detections/i);
  assert.match(html, /id="lsstLocalTns"/);
  assert.match(html, /id="lsstXmatchGrid"/);
});

test('the selected object still shows its VSX review alongside the catalog match', () => {
  const { ctx, caption } = fixture();
  ctx.renderLsstXmatchCards({
    matches: [{ catalog: 'VSX', matched: true, match_name: 'Example RR Lyrae' }],
    catalog_review: { catalog: 'VSX', catalog_class: 'RRL', catalog_type: 'RRAB',
      sep_arcsec: 0.175, model_class: 'EB', model_prob: 0.82 },
  });
  assert.match(caption.innerHTML, /Review suggested.*EB \(82\.0%\).*RR Lyrae star \(RRAB\) 0\.175″.*score is unchanged/s);
  assert.match(caption.innerHTML, /Example RR Lyrae/);
});

const locus = 'ANT2026mixed';
const sibling = '313976545432567830';
const choices = { antares_locus_id: locus, dia_object_ids: [oid, sibling] };
const classified = { antares_locus_id: locus, dia_object_id: sibling, score: { top_class: 'EB', top_prob: .9 } };

function lookupFixture() {
  const { ctx, requests } = fixture();
  const fields = {}, renders = [], notices = [];
  ctx.document.getElementById = id => (fields[id] ??= {
    addEventListener(name, handler) { this[name] = handler; },
    classList: new Set(), focus() { this.focused = true; },
  });
  ctx.localStorage = { getItem() {} };
  ctx.setTimeout = ctx.clearTimeout = () => {};
  ctx.showToast = text => notices.push(text);
  ctx.renderLsstInspector = item => renders.push(item.dia_object_id);
  ctx.apiJson = async (url, opts) => {
    requests.push([opts.method, url]);
    return url.includes('?') ? classified : choices;
  };
  ctx.wireEvents();
  const banner = fields.lsstLiveLookupBanner;
  banner.classList.remove = banner.classList.delete;
  const input = fields.globalLookupInput;
  const type = value => {
    input.value = value;
    input.input({ target: input });
  };
  const submit = (form = fields.globalLookupForm) => form.submit({ preventDefault() {} });
  type(locus);
  return { ctx, requests, renders, fields, notices, banner, picker: ctx.document.getElementById('lsstLiveObjectId'), type, submit };
}

test('Rubin coordinates keep both formats paired and copy full precision for the current object', async () => {
  const { ctx, fields } = lookupFixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  lsst.currentItem = { dia_object_id: '313963405651214357', ra_deg: 150.371618, dec_deg: 1.287729 };
  const copied = [];
  ctx.navigator = { clipboard: { writeText: value => copied.push(value) } };
  ctx.renderLsstCoordinates(lsst.currentItem.ra_deg, lsst.currentItem.dec_deg);
  assert.equal(fields.lsstInspCoords.textContent, '10h 01m 29.2s +01° 17′ 16″');
  assert.equal(fields.lsstInspDegrees.textContent, '(150.3716°, 1.2877°)');
  assert.equal(fields.btnLsstCopyCoords.hidden, false);
  await fields.btnLsstCopyCoords.click();
  assert.deepEqual(copied, ['150.371618, 1.287729']);
  ctx.renderLsstCoordinates(0, -0.5);
  assert.equal(fields.lsstInspDegrees.textContent, '(0.0000°, -0.5000°)');
  ctx.renderLsstCoordinates(null, -0.5);
  assert.equal(fields.lsstInspCoords.textContent, 'Coordinates unavailable');
  assert.equal(fields.lsstInspDegrees.textContent, '');
  assert.equal(fields.btnLsstCopyCoords.hidden, true);
});

test('global lookup requests an explicit Rubin ID before classifying a mixed ANTARES locus', async () => {
  const { requests, renders, fields, banner, picker, submit } = lookupFixture();
  const endpoint = '/api/v1/lsst/classify/antares-live/' + locus;
  await submit();
  assert.deepEqual(requests, [['POST', endpoint]]);
  assert.deepEqual(renders, []);
  assert.equal(picker.hidden, false);
  assert.ok(picker.focused && !picker.disabled && !banner.classList.has('hidden'));
  assert.match(fields.lsstLiveLookupHint.textContent, /Choose one of 2 Rubin objects in ANT2026mixed/);
  for (const id of [oid, sibling]) assert.ok(picker.innerHTML.includes(`value="${id}"`));
  picker.value = '';
  await submit(banner);
  assert.equal(requests.length, 1);
  picker.value = sibling;
  await submit(banner);
  assert.deepEqual(requests[1], ['POST', `${endpoint}?dia_object_id=${sibling}`]);
  assert.deepEqual(renders, [sibling]);
  assert.ok(picker.hidden && picker.disabled && banner.classList.has('hidden'));
  assert.equal(picker.innerHTML, '');
});

test('changing the global lookup clears choices and discards late responses', async () => {
  const { ctx, type, submit, picker, banner, renders, fields } = lookupFixture();
  await submit();
  let resolve;
  ctx.apiJson = () => new Promise(done => { resolve = done; });
  picker.value = sibling;
  const pending = submit(banner);
  type(oid);
  assert.ok(picker.hidden && picker.disabled && !fields.btnLsstLiveLookup.disabled);
  assert.equal(picker.innerHTML, '');
  resolve(classified);
  await pending;
  assert.deepEqual(renders, []);
  assert.match(fields.lsstLiveLookupHint.textContent, /from Fink/);
  type(locus);
  const staleChoices = submit();
  type('');
  resolve(choices);
  await staleChoices;
  assert.ok(picker.hidden && banner.classList.has('hidden'));
});

test('lookup rejects imprecise IDs, mismatched loci and classifications for a sibling', async () => {
  const { ctx, picker, submit, banner, renders, notices } = lookupFixture();
  for (const bad of [{ ...choices, dia_object_ids: [oid, Number(sibling)] },
                     { ...choices, antares_locus_id: locus + 'other' }, { ...choices, dia_object_ids: [oid, oid] }]) {
    ctx.apiJson = async () => bad;
    await submit();
    assert.ok(picker.hidden);
    assert.match(notices.at(-1), /Cannot verify/);
  }
  ctx.apiJson = async () => choices;
  await submit();
  picker.value = oid;
  ctx.apiJson = async () => classified;
  await submit(banner);
  assert.deepEqual(renders, []);
  assert.match(notices.at(-1), /does not match/);
  assert.ok(!picker.hidden && !picker.disabled);
});

const tnsMatch = {
  dia_object_id: oid, name_prefix: 'AT', name: '2026aiha', type: null,
  reporting_group: 'Team A', source_group: 'Survey B', discoverydate: '2026-12-19',
  first_detection_utc: '2026-12-20T12:00:00Z', time_received: '2026-12-22 18:00:00',
  days_before_report: 2.25, separation_arcsec: 0.1234, ambiguous: false, candidate_count: 1,
};
const tnsCatalog = {
  state: 'ready', through_utc: '2026-12-25T06:00:00+05:30', objects: 600, checked: 514,
  matched: 16, ambiguous: 2, earlier: 8, broker_earlier: 1, candidates: [tnsMatch],
};

test('local TNS detail labels positional evidence, protects attribution text and handles unknown or later dates', () => {
  const { ctx, fields } = lookupFixture();
  function detail(match) {
    ctx.renderLsstLocalTns({ dia_object_id: oid, tns_name: 'Upstream label', tns_local: match });
    return fields.lsstLocalTns.innerHTML;
  }
  const legacy = detail({ ...tnsMatch, detection_verified: false, broker_before_report: true });
  assert.match(legacy, /Timing withheld/);
  assert.doesNotMatch(legacy, /before receipt|before TNS|Earliest stored/);
  const initial = detail({ ...tnsMatch, source_group: '<img src=x>' });
  assert.match(initial, /Local TNS · positional candidate.*0\.123″.*href="https:\/\/www\.wis-tns\.org\/object\/2026aiha".*AT 2026aiha/s);
  assert.match(initial, /Reported by Team A · Source group &lt;img src=x&gt;/);
  assert.match(initial, /Earliest stored Rubin detection · 2026-12-20 12:00:00 UTC.*TNS receipt · 2026-12-22 18:00:00 UTC.*Observation timing only/s);
  assert.doesNotMatch(initial, /<img|Upstream label|2026-12-19|lead|Recorded locally/);
  assert.match(detail({ ...tnsMatch, broker_before_report: true }), /Recorded locally before receipt/);
  assert.match(detail({ ...tnsMatch, name: '2026a+1.2' }), /object\/2026a%2B1\.2"/);
  const later = detail({ ...tnsMatch, time_received: '2026-12-20T00:00:00Z', days_before_report: -.5 });
  assert.match(later, /12\.0 h after TNS receipt/);
  assert.doesNotMatch(later, /before receipt|Observation timing only/);
  const undated = detail({ ...tnsMatch, first_detection_mjd: 63001, first_detection_utc: null, time_received: '2026-12-20' });
  assert.match(undated, /MJD 63001\.000000 TAI.*TNS receipt · —/s);
  assert.doesNotMatch(undated, /before TNS|after TNS|2026-12-20/);
});

test('a nearby ambiguous or unverified TNS record cannot supply an identification or a receipt time', () => {
  const { ctx, fields } = lookupFixture();
  vm.runInNewContext('state.lsst', ctx).status = { alerts: { tns_catalog: tnsCatalog } };
  for (const [match, reason] of [[{ ...tnsMatch, ambiguous: true, candidate_count: 2 }, /Ambiguous/],
    [{ ...tnsMatch, dia_object_id: sibling }, /Could not verify/], [{ ...tnsMatch, name: '../wrong' }, /Could not verify/],
    [null, /No positional match recorded/], [undefined, /No local check/]]) {
    ctx.renderLsstLocalTns({ dia_object_id: oid, tns_local: match });
    assert.match(fields.lsstLocalTns.textContent, reason);
    assert.doesNotMatch(fields.lsstLocalTns.textContent, /aiha|before|after/);
    assert.equal(fields.lsstLocalTns.innerHTML, undefined);
  }
});

test('historical scores and ANTARES metadata cannot establish a classification lead or a missing report', async () => {
  const { ctx, fields } = lookupFixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  lsst.selectedOid = oid;
  let chart, traces;
  ctx.Plotly = ctx.window.Plotly = { react(_el, series, layout) { chart = layout; traces = series; } };
  const replay = {
    points: [{ mjd: 60001, probs: { EB: .78 } }], tracked_classes: ['EB'],
    milestones: { first_obs_utc: '2023-02-26T00:00:00Z', first_obs_mjd: 60001,
      first_call_utc: '2023-02-26T00:00:00Z', first_call_mjd: 60001, first_call_class: 'EB', first_call_prob: .78 },
    tns_report: { name: 'AT example', added_mjd: 60005, added_utc: '2023-03-02T00:00:00Z',
      type: 'SN', lastmodified_utc: '2023-03-04T00:00:00Z', lastmodified_mjd: 60007, lead_days: 4, typed_lead_days: 6 },
  };
  lsst.probCurveCache = { [oid]: replay };
  await ctx.renderLsstProbCurve({ dia_object_id: oid });
  assert.equal(chart.xaxis.title.text, 'Date (TAI) · MJD (TAI)');
  assert.equal(chart.xaxis.ticktext[0], '26 Feb 2023<br>60001.00');
  assert.equal(traces[0].customdata[0][3], '2023-02-26 00:00:00 TAI');
  assert.equal(traces[0].x[0], 60001);
  assert.match(fields.lsstProbTimeline.innerHTML, /Replay ≥50%.*TNS receipt via ANTARES.*TNS record updated/s);
  assert.doesNotMatch(fields.lsstProbTimeline.innerHTML + fields.lsstProbCurveMeta.textContent +
    JSON.stringify(chart.annotations), /confirmed|typed|first call|lead/i);
  replay.points[0].utc = '2023-02-25T23:59:23Z';
  Object.assign(replay.tns_report, { added_mjd: 60001.5, added_utc: '2023-02-26T11:59:23Z',
    lastmodified_mjd: 60002.5, lastmodified_utc: '2023-02-27T11:59:23Z' });
  await ctx.renderLsstProbCurve({ dia_object_id: oid });
  assert.equal(traces[0].x[0], replay.points[0].utc);
  assert.equal(chart.xaxis.type, 'date');
  assert.equal(chart.xaxis.title.text, 'Date (UTC) · MJD (TAI)');
  assert.equal(chart.xaxis.tickvals[0], replay.points[0].utc);
  assert.equal(chart.xaxis.ticktext[0], '25 Feb 2023<br>60001.00');
  assert.deepEqual([...traces[0].customdata[0]].slice(2), ['60001.00000', '2023-02-25 23:59:23 UTC']);
  assert.equal(chart.shapes[1].x0, replay.tns_report.added_utc);
  assert.equal(chart.shapes[2].x0, replay.tns_report.lastmodified_utc);
  assert.match(fields.lsstProbTimeline.innerHTML, /TNS receipt via ANTARES/);
  assert.match(fields.lsstProbCurveMeta.textContent, /1 of 1 samples scored/);
  replay.tns_report = null;
  await ctx.renderLsstProbCurve({ dia_object_id: oid });
  assert.doesNotMatch(fields.lsstProbTimeline.innerHTML, /not yet reported|no TNS|AT example/i);
});

test('probability labels thin on small panels and follow the actual visits when zoomed', () => {
  const { ctx } = fixture();
  const dates = ['2025-12-24T06:39:31Z', '2026-02-19T04:56:17Z', '2026-02-20T04:05:51Z',
    '2026-02-20T04:31:00Z', '2026-12-21T07:02:33Z'];
  const mjds = [61033.27787, 61090.20619, 61091.17116, 61091.18862, 61395.29387];
  const listeners = new Set();
  const el = { clientWidth: 320, on(k, cb) { if (k === 'plotly_relayout') listeners.add(cb); },
    removeListener(k, cb) { listeners.delete(cb); } };
  let update;
  ctx.Plotly = {
    react(el, data, layout) { Object.assign(el, { data, layout }); },
    relayout(el, options) { update = options; },
  };
  for (let i = 0; i < 2; i++) {
    ctx.renderProbabilityChart(el, [{ x: dates }], { margin: {}, xaxis: { type: 'date' } }, mjds);
  }
  assert.equal(listeners.size, 1);
  assert.deepEqual([...el.layout.xaxis.ticktext], ['24 Dec 2025<br>61033.28', '21 Dec 2026<br>61395.29']);
  const [change] = listeners;
  el.layout.xaxis.range = ['2026-02-20 04:00:00', '2026-02-20 04:40:00'];
  change({ 'xaxis.range': el.layout.xaxis.range });
  assert.deepEqual([...update['xaxis.tickvals']], dates.slice(2, 4));
  assert.deepEqual([...update['xaxis.ticktext']], ['20 Feb 04:05<br>61091.17116', '20 Feb 04:31<br>61091.18862']);
  update = null;
  change({ 'xaxis.tickvals': [] });
  assert.equal(update, null);
  el.layout.xaxis.range = [dates[0], dates.at(-1)];
  el.clientWidth = 1000;
  change({ autosize: true });
  assert.deepEqual([...update['xaxis.tickvals']], [dates[0], dates[1], dates[4]]);
});

test('Roman probability dates and MJDs use the same custom origin as the light curve', () => {
  const { ctx } = fixture();
  const { EventEmitter } = require('node:events');
  const lc = new EventEmitter(), evo = new EventEmitter();
  evo.clientWidth = 660;
  ctx.document.getElementById = id => id === 'lc' ? lc : evo;
  ctx.Plotly = ctx.window.Plotly = {
    react(el, data, layout) { Object.assign(el, { data, layout }); },
    restyle(el, changes) { changes.hovertemplate.forEach((v, i) => { el.data[i].hovertemplate = v; }); },
  };
  ctx.renderLightcurveShared({ lcPlotId: 'lc', evoPlotId: 'evo', mode: 'time',
    bandsObj: {}, visibleBands: {}, mBaseRef: 20, xEnd: 4, threshold: .9, originMjd: 61033.25,
    evolution: [{ day: 0, p_pspl: .1 }, { day: 2, p_pspl: .7 }] });
  assert.deepEqual([...evo.layout.xaxis.ticktext], ['24 Dec 2025<br>61033.25', '26 Dec 2025<br>61035.25']);
  assert.deepEqual([...evo.data[1].customdata], [61033.25, 61035.25]);
  assert.equal(evo.data[1].x[0], lc.layout.xaxis.range[0]);
  assert.match(evo.data[0].hovertemplate, /MJD/);
  assert.doesNotMatch(evo.data[1].hovertemplate, /MJD/);
  evo.data[0].visible = 'legendonly';
  evo.emit('plotly_restyle', [{ visible: ['legendonly'] }, [0]]);
  assert.match(evo.data[1].hovertemplate, /MJD/);
  assert.equal(lc.listenerCount('plotly_relayout'), 1);
  ctx.renderLightcurveShared({ lcPlotId: 'lc', evoPlotId: 'evo', mode: 'phase', period: 2,
    bandsObj: {}, visibleBands: {}, mBaseRef: 20, xEnd: 4, threshold: .9, originMjd: 61033.25,
    evolution: [{ day: 0, p_pspl: .1 }, { day: 2, p_pspl: .7 }] });
  assert.equal(lc.listenerCount('plotly_relayout'), 0);
  assert.equal(evo.listenerCount('plotly_relayout'), 1);
});

test('Rubin status refreshes update the header and filters without rendering diagnostics or review lists', async () => {
  const html = readFileSync(require.resolve('../broker/web/index.html'), 'utf8');
  assert.doesNotMatch(html, /lsstEnrichment|Unresolved at scoring|scored with v9\.1/);
  const { ctx, fields, requests } = lookupFixture();
  ctx.document.getElementById('lsstOnlineDot').classList.toggle = () => {};
  ctx.apiJson = async url => {
    requests.push(url);
    return { online: true, alerts: {
      total_objects: 41669, last_poll_utc: '2026-12-25T21:10:04+05:30', galactic_count: 350,
      catalog_review: { total: 1, items: [{ dia_object_id: oid }] }, tns_catalog: tnsCatalog,
      enrichment: { v91_current: 9095, fallback: 2861, pending: 12036, waiting_for_data: 17677 },
      last_sync_cycle: { stage_b: { catalog_unavailable: { SIMBAD: 20, VSX: 12 } } },
    } };
  };
  await ctx.refreshLsstStatus();
  await ctx.refreshLsstStatus();
  assert.deepEqual(requests, ['/api/v1/lsst/status', '/api/v1/lsst/status']);
  assert.deepEqual(Object.keys(fields).filter(id =>
    /^lsst(Enrichment|StreamHealth|Health|CatalogReview|Review|Tns(Review|Hint|Count|List))/.test(id)), []);
  assert.equal(fields.lsstKpiGal.textContent, '350');
  assert.equal(fields.lsstKpiTotal.textContent, (41669).toLocaleString());
  assert.match(fields.lsstHeaderSync.textContent, /live · (?:2026-12-25 )?15:40 UTC/);
});

test('the highlighted Rubin row stays paired with its inspector until both replacement IDs verify', async () => {
  const { ctx, renders, notices } = lookupFixture();
  ctx.window.location = { href: 'https://example.test/?view=lsst' };
  ctx.window.history = { replaceState() {} };
  const lsst = vm.runInNewContext('state.lsst', ctx);
  const rows = [oid, sibling].map(loid => ({
    dataset: { loid }, classList: { toggle() {} },
    setAttribute(k, v) { this[k] = v; },
  }));
  ctx.document.querySelectorAll = () => rows;
  const current = () => [lsst.selectedOid, lsst.currentItem.dia_object_id, ...rows.map(r => r['aria-selected'])];
  const original = [oid, oid, 'true', 'false'];
  ctx.apiJson = async () => ({ dia_object_id: oid });
  await ctx.selectLsstObject(oid);
  const pending = [];
  ctx.apiJson = () => new Promise((resolve, reject) => pending.push({ resolve, reject }));
  const first = ctx.selectLsstObject(sibling);
  assert.deepEqual(current(), original);
  pending[0].resolve({ dia_object_id: sibling });
  pending[1].reject(Error('offline'));
  await first;
  assert.deepEqual(current(), original);
  assert.match(notices.pop(), /offline/);

  const stale = ctx.selectLsstObject(sibling);
  ctx.apiJson = async url => ({ dia_object_id: url.endsWith('/lightcurve') ? oid : sibling });
  await ctx.selectLsstObject(sibling);
  assert.deepEqual(current(), original);
  assert.match(notices.pop(), /does not match/);
  pending[2].resolve({ dia_object_id: sibling });
  pending[3].resolve({ dia_object_id: sibling });
  await stale;
  assert.deepEqual(current(), original);
  ctx.apiJson = async () => ({ dia_object_id: sibling });
  await ctx.selectLsstObject(sibling);
  assert.deepEqual(current(), [sibling, sibling, 'false', 'true']);
  assert.deepEqual(renders, [oid, sibling]);
  assert.equal(lsst.pendingOid, null);
});

function epochRedrawFixture() {
  const { ctx } = fixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  const fields = {}, stamps = [];
  ctx.document.getElementById = id => (fields[id] ??= {
    classList: { add() {}, remove() {}, toggle() {} }, style: {},
    on(event, cb) { this[event] = cb; },
  });
  ctx.clearLsstImage = ctx.renderLsstProbCurve = () => {};
  ctx.loadLsstStamp = async (_img, kind, id, _signal, pt) => {
    stamps.push([id, pt.dsid, kind]);
    return true;
  };
  ctx.Plotly = ctx.window.Plotly = {
    react(el, traces, layout) { Object.assign(el, { traces, layout }); },
    relayout(el, layout) { Object.assign(el.layout, layout); },
  };
  lsst.selectedOid = oid;
  lsst.currentItem = { dia_object_id: oid, latest_mjd: point.mjd + 1, n_valid_obs: 3 };
  const curve = { dia_object_id: oid, mjd: [point.mjd - 50, point.mjd, point.mjd + 1],
    band: ['g', 'g', 'g'], mag: [19, 20, 21], dia_source_id: ['123', point.dsid, '234'] };
  ctx.apiJson = async () => curve;
  const draw = opts => ctx.renderLsstAntaresGraph(lsst.currentItem, opts);
  const click = index => {
    const plot = fields.lsstLcPlot;
    plot.plotly_click({ points: [{ customdata: plot.traces[0].customdata[index] }] });
  };
  return { ctx, lsst, fields, stamps, draw, click, curve };
}

test('Rubin redraws retain the exact detection, cursor and images when its array index changes', async () => {
  const { lsst, fields, stamps, draw, click } = epochRedrawFixture();
  await draw();
  click(1);
  assert.equal(lsst.selectedEpochIdx, 1);
  const original = lsst.epochAbort;
  lsst.antaresShowErr = !lsst.antaresShowErr;
  await draw();
  lsst.rangeMode = '30d';
  await draw();
  assert.equal(lsst.selectedEpochIdx, 0);
  assert.equal(lsst.epochPoints[0].dsid, point.dsid);
  assert.equal(fields.btnLsstEpochPrev.disabled, true);
  assert.equal(fields.btnLsstEpochNext.disabled, false);
  assert.ok(fields.lsstLcPlot.layout.shapes.some(shape => shape.x0 === point.mjd));
  assert.equal(stamps.length, 3);
  assert.ok(stamps.every(([id, sid]) => id === oid && sid === point.dsid));
  assert.equal(original.signal.aborted, false);
  await draw({ forceRefresh: true });
  assert.equal(original.signal.aborted, true);
  assert.equal(lsst.selectedEpochIdx, 0);
  assert.equal(stamps.length, 6);
});

test('a hidden, repaired, closed or different-object epoch cannot silently reopen', async () => {
  for (const change of ['range', 'source', 'band', 'time', 'object', 'close']) {
    const { ctx, lsst, stamps, draw, click, curve } = epochRedrawFixture();
    await draw();
    click(0);
    const original = lsst.epochAbort;
    if (change === 'range') lsst.rangeMode = '30d';
    if (change === 'source') curve.dia_source_id[0] = '321';
    if (change === 'band') curve.band[0] = 'z';
    if (change === 'time') curve.mjd[0] += 1;
    if (change === 'object') lsst.selectedOid = lsst.currentItem.dia_object_id = curve.dia_object_id = sibling;
    if (change === 'close') ctx.resetLsstEpochCutout();
    await draw({ forceRefresh: change !== 'range' });
    lsst.rangeMode = 'full';
    await draw();
    assert.equal(original.signal.aborted, true, change);
    assert.equal(lsst.selectedEpochIdx, -1, change);
    assert.equal(lsst.selectedEpoch, null, change);
    assert.equal(stamps.length, 3, change);
  }
});

test('Rubin preview reuses the verified visit across image types, never across objects', async () => {
  const { ctx, requests, headers, img, link } = fixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  lsst.cutoutMode = 'science';
  await ctx.renderLsstCutout({ dia_object_id: oid });
  assert.ok(!requests[0].includes('dia_source_id'));
  lsst.cutoutMode = headers['X-Cutout-Kind'] = 'template';
  await ctx.renderLsstCutout({ dia_object_id: oid });
  assert.ok(requests[1].endsWith('kind=template&dia_source_id=' + point.dsid));
  assert.ok(link.href.endsWith(point.dsid));
  headers['X-DiaSourceId'] = '123';
  lsst.cutoutMode = headers['X-Cutout-Kind'] = 'difference';
  await ctx.renderLsstCutout({ dia_object_id: oid });
  assert.equal(link.href, undefined);
  await ctx.renderLsstCutout({ dia_object_id: sibling });
  assert.ok(!requests[3].includes('dia_source_id'));
  assert.ok(link.href.endsWith('dia_source_id=123'));
  URL.revokeObjectURL(img.src);
});

test('one image notice per visit, partial images retained, stale responses ignored', async () => {
  const { ctx } = fixture();
  const images = Object.fromEntries(['Sci','Tmp','Diff'].map(k => ['lsstEpochImg'+k, fixture().img]));
  function panel() {
    const names = new Set();
    return { classList: { toggle(k,on) { if (on) names.add(k); else names.delete(k); },
      add(k) { names.add(k); }, remove(k) { names.delete(k); } }, hidden: () => names.has('hidden') };
  }
  const row = panel(), status = panel();
  ctx.document.getElementById = id => ({ lsstEpochImages: row, lsstEpochImageStatus: status, ...images })[id];
  const pending = [];
  ctx.fetch = url => new Promise(resolve => pending.push({url,resolve}));
  await ctx.showEpochImages(oid, {...point, dsid: ''}, {});
  assert.equal(pending.length, 0);
  assert.ok(row.hidden() && !status.hidden());
  assert.match(status.textContent, /no source ID/);
  const ctrl = new AbortController();
  const old = ctx.showEpochImages(oid, point, ctrl.signal);
  ctrl.abort();
  const recent = ctx.showEpochImages(oid, {...point, dsid:'42'}, {});
  for (const {url,resolve} of pending.slice(3)) {
    assert.ok(url.endsWith('dia_source_id=42'));
    if (url.includes('kind=science')) {
      resolve(new Response('PNG', { headers: {...fixture().headers, 'X-DiaSourceId':'42'} }));
    } else resolve(new Response('', { status: 404 }));
  }
  await recent;
  for (const r of pending.slice(0,3)) r.resolve(new Response('', { status:404 }));
  await old;
  assert.ok(!row.hidden() && status.hidden());
  assert.ok(images.lsstEpochImgSci.parentElement.href.endsWith('dia_source_id=42'));
  assert.equal(images.lsstEpochImgTmp.parentElement.href, undefined);
  for (const code of [404, 502]) {
    ctx.fetch = async () => new Response('', { status:code });
    await ctx.showEpochImages(oid, point, {});
    assert.ok(row.hidden() && !status.hidden());
    assert.match(status.textContent, code === 404 ? /No verified images/ : /Try again/);
    for (const img of Object.values(images)) assert.equal(img.parentElement.href, undefined);
  }
});

test('Rubin queue counts distinguish reported alerts from the base sequence', () => {
  const { ctx } = fixture();
  const item = { n_dia_sources: 746, n_forced_sources: 14, n_valid_obs: 384 };
  assert.equal(ctx.rubinQueueCount(item, 'n_alerts'), '746 alerts');
  assert.equal(ctx.rubinQueueCount(item, 'n_obs'), '384 inputs');
  assert.equal(ctx.rubinQueueCount({ n_dia_sources: 1 }, 'n_alerts'), '1 alert');
  assert.equal(ctx.rubinQueueCount({ n_dia_sources: 1400 }, 'n_alerts'), '1,400 alerts');
  assert.equal(ctx.rubinQueueCount({}, 'n_alerts'), '—');
  assert.equal(ctx.rubinScoreLabel(.99935, 0), '>99.9%');
  assert.equal(ctx.rubinScoreLabel(.99999), '>99.9%');
  assert.equal(ctx.rubinScoreLabel(1), '>99.9%');
  assert.equal(ctx.rubinScoreLabel(.875), '87.5%');
  assert.equal(ctx.rubinScoreLabel(NaN), '—');
  const html = readFileSync(require.resolve('../broker/web/index.html'), 'utf8');
  assert.match(html, /id="lsstSortSelect"[^>]*>[^]*?<option value="n_alerts" selected>Most alerts<\/option>/);
  assert.equal(vm.runInNewContext('state.lsst.sort', ctx), 'n_alerts');
  assert.match(html, /id="btnLsstFreshSNe"[^>]*aria-pressed="false"/);
});

test('Rubin count sort and CSV agree even if an earlier response arrives late', async () => {
  const { ctx } = fixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  const queue = { querySelectorAll() { return []; } };
  const csv = {}, sort = {}, pill = { setAttribute(k, v) { this[k] = v; } };
  const elements = { lsstTableBody: queue, btnLsstExportCsv: csv, lsstSortSelect: sort, btnLsstFreshSNe: pill };
  ctx.document.getElementById = id => elements[id] || null;
  ctx.URLSearchParams = URLSearchParams;
  ctx.setText = () => {};
  const calls = [];
  ctx.apiJson = url => new Promise(resolve => calls.push({ url, resolve }));
  lsst.sort = 'n_obs';
  const old = ctx.refreshLsstAlerts({ skipAutoSelect: true });
  assert.equal(pill['aria-pressed'], 'false');
  lsst.sort = 'n_alerts';
  lsst.freshSnOnly = true;
  const recent = ctx.refreshLsstAlerts({ skipAutoSelect: true });
  assert.equal(pill['aria-pressed'], 'true');
  for (const url of [csv.href, calls[1].url]) {
    const params = new URL(url, 'https://example.org').searchParams;
    assert.equal(params.get('sort'), 'n_alerts');
    assert.equal(params.get('uncatalogued_only'), 'true');
  }
  calls[1].resolve({ alerts: [{ dia_object_id: oid, n_dia_sources: 746, n_valid_obs: 384,
                               top_class: 'SLSN-I', top_prob: .99935, latest_mjd: 61400 }] });
  await recent;
  calls[0].resolve({ alerts: [] });
  await old;
  assert.equal(lsst.alerts[0].dia_object_id, oid);
  assert.match(queue.innerHTML, /746 alerts<\/span>/);
  assert.match(queue.innerHTML, /SLSN-I &gt;99\.9%/);
  assert.doesNotMatch(queue.innerHTML, /100%/);
});

test('spectroscopic SLSN-II and the restricted model prediction remain distinct', () => {
  const { ctx } = fixture();
  const values = {};
  ctx.document.getElementById = () => null;
  ctx.renderLsstCoordinates = () => {};
  ctx.setText = (id, value) => { values[id] = value; };
  const stop = new Error('stop before fetching cutouts');
  ctx.renderLsstKnownCatalogs = () => { throw stop; };
  const item = { dia_object_id: '313761043604045880', tns_name: '2025agpz', tns_type: 'SLSN-II',
    top_class: 'SLSN-I', top_prob: .99935, probabilities: { 'SLSN-I': .99935, SNII: .0006 },
    conformal_set_95: ['SNII', 'SLSN-I'] };
  assert.throws(() => ctx.renderLsstInspector(item, {}), err => err === stop);
  assert.match(values.lsstVerdictHeadline, /TNS classification · SLSN-II/);
  assert.match(values.lsstVerdictDetail, /outside the model.*SLSN-I \(>99.9%\)/);
  item.tns_type = null;
  assert.throws(() => ctx.renderLsstInspector(item, {}), err => err === stop);
  assert.doesNotMatch(values.lsstVerdictHeadline, /SLSN-II/);
});

test('one through three inputs display Flat under either prior and preserve catalog evidence', async () => {
  const { ctx } = fixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  const queue = { querySelectorAll() { return []; } };
  const csv = {};
  const menu = { options: [], value: 'Flat' };
  const fields = { lsstTableBody: queue, btnLsstExportCsv: csv, lsstClassSelect: menu };
  ctx.document.getElementById = id => fields[id] || null;
  ctx.URLSearchParams = URLSearchParams;
  const text = {};
  ctx.setText = (id, value) => { text[id] = value; };
  const rows = [
    { n_valid_obs: 1, simbad_otype: 'RR*' },
    { n_valid_obs: 2, tns_name: 'AT 2026aqck' },
    { n_valid_obs: 2, vsx_type: 'E' },
    { n_valid_obs: 3, fink_tag: 'antares:rubin_quality' },
  ].map((item, i) => Object.freeze({ dia_object_id: String(i + 10), latest_mjd: 61400,
    top_class: 'Dwarf-Nova', top_prob: .9999, top_class_plasticc: 'RRL', top_prob_plasticc: .95, ...item }));
  ctx.apiJson = async url => {
    if (url.endsWith('/status')) return { classes: ['RRL', 'Dwarf-Nova'], alerts: {
      galactic_count: 500, dashboard_counts: { sky: { galactic_count: 8 } },
    }};
    const params = new URL(url, 'https://example.org').searchParams;
    assert.equal(params.get('dashboard'), 'true');
    assert.equal(params.get('top_class'), 'Flat');
    return { alerts: rows };
  };
  lsst.priorMode = 'sky';
  lsst.classFilter = 'Flat';
  await ctx.refreshLsstStatus();
  assert.match(menu.innerHTML, /value="Flat"/);
  assert.equal(menu.value, 'Flat');
  assert.equal(text.lsstKpiGal, '8');
  for (const prior of ['sky', 'plasticc']) {
    lsst.priorMode = prior;
    await ctx.refreshLsstAlerts({ skipAutoSelect: true });
    assert.match(csv.href, /dashboard=true/);
    assert.equal((queue.innerHTML.match(/>Flat<\/span>/g) || []).length, 4);
    assert.match(queue.innerHTML, /VSX: E/);
    assert.match(queue.innerHTML, /SIMBAD: RR\*/);
    assert.match(queue.innerHTML, /AT 2026aqck/);
    assert.doesNotMatch(queue.innerHTML, /Dwarf-Nova|RRL|%|rubin.quality/);
    assert.equal(rows[0].top_prob, .9999);
  }
});

test('a Flat display has no probability bars or confidence claims and clears when sufficient data arrive', () => {
  const { ctx } = fixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  const fields = {}, text = {};
  const block = () => {
    const f = { innerHTML: '', classList: { toggle(k, value) { f[k] = value; } } };
    return f;
  };
  for (const id of ['lsstPredictionSection', 'lsstInspProbBars', 'lsstProbCurveSection',
                    'lsstInspDiagnostics', 'lsstGraphDomainBadge', 'lsstXmatchGrid']) {
    fields[id] = block();
    fields[id].classList.add = k => { fields[id][k] = true; };
  }
  ctx.document.getElementById = id => fields[id] || null;
  ctx.setText = (id, value) => { text[id] = value; };
  ctx.renderLsstCoordinates = ctx.renderLsstKnownCatalogs = ctx.renderLsstLocalTns =
    ctx.renderLsstCutout = ctx.renderLsstActiveGraph = () => {};
  const active = { dia_object_id: oid, top_class: 'RRL', top_prob: .53364,
    probabilities: { RRL: .53364, EB: .32214 }, conformal_set_95: ['RRL', 'EB'], n_valid_obs: 4 };
  const crossMatch = { matches: [{ catalog: 'VSX', otype: 'E', matched: true, match_name: 'Target' }],
    v91_physics_refined: { top_class: 'Dwarf-Nova', top_prob: .86 },
    catalog_review: { catalog: 'VSX', catalog_class: 'EB', model_class: 'Dwarf-Nova', model_prob: .95 } };
  for (const item of [{ ...active, n_valid_obs: 3 }, { ...active, top_class: 'Flat', n_valid_obs: 8 }]) {
    lsst.currentItem = item;
    ctx.renderLsstInspector(item, {});
    ctx.renderLsstXmatchCards(crossMatch);
    assert.match(text.lsstVerdictHeadline, /^Flat/);
    assert.doesNotMatch(text.lsstVerdictDetail, /%|Dwarf-Nova|RRL/);
    assert.match(fields.lsstXmatchGrid.innerHTML, /VSX/);
    assert.doesNotMatch(fields.lsstXmatchGrid.innerHTML, /Dwarf-Nova|86\.0%/);
    assert.equal(fields.lsstPredictionSection.hidden, true);
    assert.equal(fields.lsstProbCurveSection.hidden, true);
    assert.equal(fields.lsstInspProbBars.innerHTML, '');
    assert.equal(fields.lsstInspDiagnostics.innerHTML, '');
    assert.match(ctx.rubinReportScore(item), /^Flat/);
    assert.doesNotMatch(ctx.rubinReportScore(item), /%|RRL/);
  }
  lsst.currentItem = active;
  ctx.renderLsstInspector(active, {});
  assert.equal(fields.lsstPredictionSection.hidden, false);
  assert.equal(fields.lsstProbCurveSection.hidden, false);
  assert.match(fields.lsstInspProbBars.innerHTML, /RRL/);
  assert.match(text.lsstVerdictHeadline, /RRL/);
  const newer = { ...active, enriched_mjd: 61399, latest_mjd: 61400 };
  ctx.renderLsstInspector(newer, {});
  assert.match(text.lsstVerdictHeadline, /earlier score withheld/);
  assert.equal(fields.lsstInspProbBars.innerHTML, '');
  assert.doesNotMatch(ctx.rubinReportScore(newer), /RRL/);
});

function predictionFixture() {
  const { ctx } = fixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  const fields = { lsstVerdictCard: {}, lsstInspDiagnostics: {} };
  const text = {};
  ctx.document.getElementById = id => fields[id] ?? null;
  ctx.setText = (id, value) => { text[id] = value; };
  ctx.renderLsstCoordinates = ctx.renderLsstKnownCatalogs = ctx.renderLsstLocalTns =
    ctx.renderLsstCutout = ctx.renderLsstActiveGraph = () => {};
  lsst.status = { model: { is_v2: true, ens_maha_thresholds: [.96684579, 1.24233166] } };
  const item = { dia_object_id: oid, model_stage: 'v9.1', n_valid_obs: 20, top_class: 'AGN',
    top_prob: .93844, conformal_set_95: ['SNII'], probabilities: { AGN: .93844, SNII: .06156 },
    top_class_plasticc: 'SNII', top_prob_plasticc: .99995, conformal_set_95_plasticc: ['SNII'],
    probabilities_plasticc: { SNII: .99995, AGN: .00005 }, is_ood_95: false, is_ood_99: false };
  return { ctx, lsst, fields, text, item };
}

test('a top class excluded by its prediction set always requires review, even with one alternative', () => {
  const { ctx, fields, text, item } = predictionFixture();
  for (const cset of [['SNII'], ['SNII', 'SNIa']]) {
    const row = { ...item, conformal_set_95: cset };
    ctx.renderLsstInspector(row);
    assert.match(fields.lsstVerdictCard.className, /verdict-ambiguous/);
    assert.match(text.lsstVerdictHeadline, /Review.*AGN.*93\.8%/);
    assert.match(text.lsstVerdictDetail, /Nominal 95% set.*SNII.*AGN is outside/);
    assert.match(ctx.rubinReportScore(row), /sky-rate.*AGN.*93\.8%.*SNII.*AGN is outside/);
  }
});

test('switching prior keeps the headline, report and selected prediction set together', () => {
  const { ctx, lsst, fields, text, item } = predictionFixture();
  lsst.priorMode = 'plasticc';
  ctx.renderLsstInspector(item);
  assert.match(text.lsstInspPriorLabel, /v9\.1.*Balanced/);
  assert.match(text.lsstVerdictHeadline, /SNII.*>99\.9%/);
  assert.match(ctx.rubinReportScore(item), /v9\.1.*Balanced.*SNII.*>99\.9%.*Nominal 95% set · SNII/);
  assert.doesNotMatch(ctx.rubinReportScore(item), /AGN|Review/);
  assert.doesNotMatch(fields.lsstInspDiagnostics.innerHTML, /100%/);
});

test('empty and missing prediction sets are distinct and neither implies a distance outlier', () => {
  const { ctx, fields, text, item, lsst } = predictionFixture();
  lsst.status = null;
  for (const value of [[], undefined]) {
    const row = { ...item, conformal_set_95: value };
    ctx.renderLsstInspector(row);
    assert.match(text.lsstVerdictDetail, value ? /set is empty/ : /set unavailable/);
    assert.doesNotMatch(fields.lsstVerdictCard.className, /confident|unusual/);
    assert.doesNotMatch(fields.lsstInspDiagnostics.innerHTML, /current 95th|in-dist|NaN|0\.0000/);
    assert.doesNotMatch(text.lsstVerdictDetail, /99th|rarer|training data/);
  }
});

test('base distance cutoffs come from model metadata while saved flags determine the warning', () => {
  const { ctx, fields, text, item } = predictionFixture();
  const row = { ...item, is_class99_anomaly_candidate: true, is_ood_95: true, is_ood_99: false,
    mahalanobis_norm_score: 1.2423, epistemic_jsd: .09, conformal_set_95: ['AGN'] };
  ctx.renderLsstInspector(row);
  assert.match(fields.lsstInspDiagnostics.innerHTML, /0\.967 \/ 1\.242.*1\.242 · above 95th/);
  assert.match(text.lsstVerdictDetail, /flagged.*review/);
  assert.doesNotMatch(text.lsstVerdictDetail, /99th/);
  ctx.renderLsstInspector({ ...row, is_ood_99: true });
  assert.match(text.lsstVerdictDetail, /99th percentile cutoff/);
  assert.match(fields.lsstVerdictCard.className, /verdict-unusual/);
  assert.doesNotMatch(fields.lsstInspDiagnostics.innerHTML, /1\.38|1\.40/);
});

test('Rubin previews and uploads label the base model and omit sparse or deferred scores', () => {
  const { ctx } = fixture();
  const fields = {};
  const section = { classList: { toggle(k, value) { section[k] = value; } } };
  ctx.document.getElementById = id => fields[id] ??= {
    style: {}, classList: { add() {}, remove() {}, toggle() {} }, closest: () => section,
  };
  ctx.Plotly = ctx.window.Plotly = { react(el, traces, layout) { Object.assign(el, { traces, layout }); } };
  const score = { top_class: 'AGN', top_prob: .99999, probabilities: { AGN: .99999 },
    conformal_set_95: ['AGN'], n_valid_obs: 3 };
  ctx.renderSimLsstResults({ score });
  assert.equal(fields.simVerdictLabel.textContent, 'Flat');
  assert.equal(fields.simProbBars.innerHTML, '');
  assert.equal(section.hidden, true);
  const evolution = [3, 4, 5, 6].map(n => ({ mjd: 61000 + n, n_valid_obs: n,
    top_class: n === 5 ? 'Flat' : 'AGN', probs: { AGN: n === 5 ? 0 : .9 } }));
  ctx.renderSimLsstResults({ score: { ...score, n_valid_obs: 6 }, evolution });
  assert.match(fields.simVerdictLabel.textContent, /Base model.*AGN >99\.9%/);
  assert.match(fields.simProbBars.innerHTML, /&gt;99\.9%/);
  assert.equal(section.hidden, false);
  assert.deepEqual([...fields.simEvoPlot.traces[0].y], [null, .9, null, .9]);
  assert.equal(fields.simEvoPlot.traces[0].connectgaps, false);
  assert.equal(fields.simEvoPlot.layout.xaxis.type, 'linear');
  assert.equal(fields.simEvoPlot.layout.xaxis.ticktext[0], '24 Nov 2025<br>61003.00');
  assert.equal(fields.simEvoPlot.traces[0].customdata[0], '2025-11-24 00:00:00');
});

test('UTC milestones place an earlier TNS receipt first and never conflate two distinct replay samples', () => {
  const { ctx } = fixture();
  const ms = { first_obs_utc: '2026-02-19T02:00:00Z', first_obs_mjd: 61090.084,
    first_call_utc: '2026-02-19T02:02:00Z', first_call_mjd: 61090.085, first_call_class: 'AGN', first_call_prob: .73,
    high_conf_utc: '2026-02-19T02:12:00Z', high_conf_mjd: 61090.092, high_conf_class: 'AGN', high_conf_prob: .9998 };
  const report = { name: 'AT 2026elw', added_utc: '2026-02-19T03:24:00+02:00',
                   reporting_group: '<unsafe>', type: 'SN Ia', lastmodified_utc: 'bad-date' };
  const html = ctx.rubinTimeline(ms, report);
  assert.match(html, /TNS receipt via ANTARES.*01:24 UTC.*First stored observation.*Replay ≥50%.*Replay ≥85%/s);
  assert.match(html, /href="https:\/\/www.wis-tns.org\/object\/2026elw"/);
  assert.match(html, /&lt;unsafe&gt;/);
  assert.doesNotMatch(html, /<unsafe>|100\.0%|NaN|TNS record updated/);
  assert.doesNotMatch(ctx.rubinTimeline(ms, { name: 'AT 2026elw', discovery_utc: report.added_utc }), /2026elw/);
  assert.equal(ctx.rubinTimeline({}, null), '');
});

test('Flat and sparse prefixes leave gaps and cannot trigger a replay milestone', async () => {
  const { ctx, fields } = lookupFixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  lsst.selectedOid = oid;
  let traces;
  ctx.Plotly = ctx.window.Plotly = { react(_el, series) { traces = series; } };
  const points = [1, 3, 4, 5, 6].map(n => ({ mjd: 61000 + n, n_obs: n, top_class: n === 5 ? 'Flat' : 'AGN',
    utc: '2026-01-0' + n + 'T10:00:00Z', top_prob: .9, probs: { AGN: n === 5 ? 0 : .9 } }));
  lsst.probCurveCache = { [oid]: { points, tracked_classes: ['AGN'],
    milestones: { first_obs_mjd: 61001, first_obs_utc: points[0].utc, first_call_utc: points[0].utc } } };
  await ctx.renderLsstProbCurve({ dia_object_id: oid, n_valid_obs: 6 });
  assert.deepEqual([...traces[0].y], [null, null, 90, null, 90]);
  assert.equal(traces[0].connectgaps, false);
  assert.match(fields.lsstProbTimeline.innerHTML, /Replay ≥50% and ≥85%.*4 Jan 2026/s);
  assert.match(fields.lsstProbCurveMeta.textContent, /2 of 5 samples scored/);
});

test('Rubin LC CSV submits signed native rows after trimming, including sparse histories', async () => {
  const { ctx, fields } = curveFixture();
  const head = 'mjd,utc,band,flux_fluxcal,flux_err_fluxcal,ab_mag,ab_mag_err,detected';
  const rows = ['61000,2025-11-20T23:59:23Z,u,-8.2,0.4,,,1', '61001,,g,1.2,0.3,,,0'];
  const csv = ['# Bramhaand / BinML-LSST', head, '60500,,r,17,1,22,0.1,1', ...rows].join('\n');
  ctx.document.getElementById('csvTextarea').value = csv;
  let sent, notice;
  ctx.apiJson = async (url, params) => {
    sent = [url, JSON.parse(params.body).text];
    return { n_valid_obs: 2, top_class: 'RRL', top_prob: .99 };
  };
  ctx.renderSimLsstResults = () => {};
  ctx.showToast = msg => { notice = msg; };
  await ctx.classifyUploadedCsv();
  assert.deepEqual(sent, ['/api/v1/lsst/classify/upload', [head, ...rows].join('\n')]);
  assert.match(notice, /Flat/);
  assert.doesNotMatch(notice, /RRL/);
  assert.match(fields.uploadFileStatus.textContent, /2 epochs.*trimmed 1/);
});

test('Rubin CSV retains all six bands, native units and explicit day convention', () => {
  const { ctx } = fixture();
  const raw = ['mjd,band,psfFlux,psfFluxErr', ...Array.from('ugrizy', b => '61000,' + b + ',-5,2')].join('\n');
  assert.equal(ctx.validateAndPrepareRomanLsstCsv(raw).text, raw);
  const jd = ctx.validateAndPrepareRomanLsstCsv('jd,band,mag,mag_err\n2461000.5,r,20,.1');
  assert.equal(jd.text, 'mjd,band,mag,mag_err\n61000,r,20,.1');
  assert.equal(ctx.validateAndPrepareRomanLsstCsv('bjd,band,mag\n2461000.5,r,20').ok, false);
  assert.equal(ctx.validateAndPrepareRomanLsstCsv('mjd,band,mag\n60800,g,20').ok, false);
  assert.equal(ctx.validateAndPrepareRomanLsstCsv('day,band,mag\n1,F146,20').ok, false);
});

test('Rubin domain review follows the prior and ignores withheld results', () => {
  const { ctx, lsst, fields, text, item } = predictionFixture();
  const badge = fields.lsstGraphDomainBadge = { classList: { add(value) { badge.className = value; } } };
  const row = { ...item, top_class_plasticc: 'RRL', probabilities_plasticc: { RRL: 1 }, conformal_set_95_plasticc: ['RRL'],
    domain_evidence: { sky: { leader: 'extragalactic', galactic: .06156, extragalactic: .93844, split: false },
      balanced: { leader: 'galactic', galactic: 1, extragalactic: 0, split: false }, prior_flip: true,
      nearby: [{ domain: 'galactic', catalog: 'GAIA_DR3', sep_arcsec: .138, plx_snr: 23.46 }] } };
  ctx.renderLsstInspector(row);
  assert.match(text.lsstVerdictDetail, /Gaia.*0.138″.*23.5σ.*balanced prior favors RRL/);
  assert.match(ctx.rubinReportScore(row), /Check the association/);
  assert.equal(badge.textContent, 'Extragalactic');
  assert.match(badge.title, /Galactic 6.2%.*Extragalactic 93.8%/);
  lsst.priorMode = 'plasticc';
  ctx.renderLsstInspector(row);
  assert.doesNotMatch(text.lsstVerdictDetail, /Gaia/);
  assert.match(text.lsstVerdictDetail, /sky prior favors AGN/);
  assert.equal(badge.textContent, 'Galactic');
  ctx.renderLsstInspector({ ...row, n_valid_obs: 2 });
  assert.equal(badge.textContent, '');
  assert.doesNotMatch(text.lsstVerdictDetail, /prior|Gaia/);
});

test('a class can lead while the grouped scores favor the other domain', () => {
  const { ctx, fields, text, item } = predictionFixture();
  fields.lsstGraphDomainBadge = {};
  const row = { ...item, top_prob: .4, probabilities: { AGN: .4, EB: .31, RRL: .29 }, conformal_set_95: ['AGN'],
    domain_evidence: { sky: { leader: 'extragalactic', galactic: .6, extragalactic: .4, split: true }, nearby: [] } };
  ctx.renderLsstInspector(row);
  assert.equal(fields.lsstGraphDomainBadge.textContent, 'Split scores');
  assert.match(text.lsstVerdictHeadline, /Review.*AGN.*40.0%/);
  assert.match(text.lsstVerdictDetail, /Galactic 60.0%.*Extragalactic 40.0%/);
  assert.equal(row.top_class, 'AGN');
  row.domain_evidence.nearby.push({ catalog: 'VSX', catalog_type: 'UG', expected_class: 'Dwarf-Nova',
    domain: 'galactic', sep_arcsec: .144 });
  assert.match(ctx.rubinReportScore(row), /VSX lists UG \(Dwarf-Nova\) 0.144″ away/);
});

test('prior change review is a filter, never a class label', () => {
  const { ctx } = fixture();
  ctx.URLSearchParams = URLSearchParams;
  const lsst = vm.runInNewContext('state.lsst', ctx);
  lsst.classFilter = '__PRIOR_FLIP__';
  const q = ctx.buildLsstQueryParams();
  assert.equal(q.get('prior_flip'), 'true');
  assert.equal(q.has('top_class'), false);
  const html = readFileSync(require.resolve('../broker/web/index.html'), 'utf8');
  assert.match(html, /value="__PRIOR_FLIP__">Domain changes with prior/);
});

test('host comparison never exposes sparse or deferred scores', () => {
  const { ctx } = fixture();
  const sc = { n_valid_obs: 9, top_class: 'AGN', without_host: { top_class: 'EB', top_prob: .675, domain_changed: true } };
  assert.match(ctx.rubinHostNote(sc), /Without host data.*EB.*67.5%.*Check the host/);
  assert.equal(ctx.rubinHostNote({ ...sc, n_valid_obs: 3 }), '');
  assert.doesNotMatch(ctx.rubinHostNote({ ...sc, without_host: { deferred: true } }), /%/);
});

function visitFixture() {
  const env = curveFixture();
  const { ctx, lsst, item } = env;
  const time = 61095.10417082596, id = '170050489379455040', id2 = '170050489509478420';
  lsst.currentItem = item;
  const curve = {
    dia_object_id: oid, mjd: [time, 61095.1046373645, time + 1, time + 100],
    band: ['i', 'i', 'r', 'g'], dia_source_id: [id, id2, '99', '100'],
    mag: [21, 22, null, 24], mag_err: [.12, .2, null, .04], mag_lim: [null, null, 23, null],
    is_negative: [true, false, false, false], is_upper_limit: [false, false, true, false],
    flux_njy: [-805, 516, null, null], flux_err_njy: [100, 100, null, null],
  };
  ctx.apiJson = async () => curve;
  return { ...env, curve };
}

test('signed flux uses raw measurements, preserves sign and uncertainties, and never invents limits', async () => {
  const { ctx, item, lsst, fields } = visitFixture();
  lsst.graphUnit = 'flux';
  await ctx.renderLsstAntaresGraph(item);
  const { layout, traces } = fields.lsstLcPlot;
  assert.equal(layout.yaxis.autorange, true);
  assert.equal(layout.yaxis.zeroline, true);
  assert.match(layout.yaxis.title.text, /nJy/);
  assert.equal(traces.length, 1);
  assert.deepEqual([...traces[0].y], [-805, 516]);
  assert.deepEqual([...traces[0].error_y.array], [100, 100]);
  assert.equal(lsst.epochPoints[0].dsid, '170050489379455040');
  assert.match(fields.lsstNegativeFluxNote.textContent, /2 limits/);
  lsst.graphUnit = 'mag';
  await ctx.renderLsstAntaresGraph(item);
  assert.equal(fields.lsstLcPlot.layout.yaxis.autorange, 'reversed');
  assert.equal(fields.lsstLcPlot.traces.reduce((n, t) => n + t.x.length, 0), 4);
});

test('comparison requires unique exact IDs, distinct times and measured same-band 5 sigma detections', () => {
  const { ctx } = fixture();
  const a = { ...point, flux: 10, fluxErr: 2 };
  const b = { ...a, flux: -15, mjd: a.mjd + 60 / 86400, dsid: '999' };
  const pair = ctx.lsstReviewPairs([b, a])[0];
  assert.equal(pair.first.idx, 1);
  assert.equal(pair.second.idx, 0);
  assert.equal(pair.strength, 5);
  for (const changes of [{ band: 'i' }, { flux: -9.99 }, { flux: 15 }, { flux: null },
    { fluxErr: 0 }, { fluxErr: NaN }, { mjd: a.mjd }, { mjd: a.mjd + 60.001 / 86400 },
    { dsid: null }, { dsid: a.dsid }, { dsid: Number(a.dsid) }]) {
    assert.equal(ctx.lsstReviewPairs([a, { ...b, ...changes }]).length, 0);
  }
  assert.equal(ctx.lsstReviewPairs([a, b, { ...b, band: 'z' }]).length, 0);
});

test('pair images load only on request, link to the right points and clear on range changes', async () => {
  const { ctx, item, fields, lsst } = visitFixture();
  const calls = [];
  ctx.loadLsstStamp = (img, kind, id, signal, p) => calls.push({ id, kind, signal, p });
  let selected;
  ctx.renderLsstEpochCutout = i => { selected = i; };
  await ctx.renderLsstAntaresGraph(item);
  assert.equal(calls.length, 0);
  assert.match(fields.lsstPairSummary.textContent, /40.3 s apart/);
  fields.lsstPairReview.open = true;
  fields.lsstPairReview.ontoggle();
  assert.equal(calls.length, 2);
  assert.equal(calls[0].kind, 'difference');
  assert.equal(calls[0].id, oid);
  assert.equal(calls[1].p.dsid, '170050489509478420');
  fields.lsstPairOpenSecond.onclick();
  assert.equal(selected, 1);
  lsst.rangeMode = '30d';
  await ctx.renderLsstAntaresGraph(item);
  assert.equal(calls[0].signal.aborted, true);
  assert.equal(fields.lsstPairReview.open, false);
  assert.equal(fields.lsstPairReview.ontoggle, null);
  assert.equal(fields.lsstPairOpenSecond.onclick, null);
});

test('a nearby visit cannot substitute for the requested difference image', async () => {
  const { ctx, headers, img, link } = fixture();
  headers['X-Cutout-Kind'] = 'difference';
  headers['X-Mjd-Tai'] = String(point.mjd + 40 / 86400);
  await ctx.loadLsstStamp(img, 'difference', oid, {}, point);
  assert.equal(link.href, undefined);
  assert.equal(img.src, '');
});

function replayFixture() {
  const { ctx, fields } = lookupFixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  lsst.selectedOid = oid;
  const point = (epoch, cls = 'AGN') => ({
    epoch, mjd: 61000 + epoch, n_obs: epoch + 1, n_model: Math.min(384, epoch + 1),
    top_class: cls, top_prob: epoch < 3 ? .96 : cls === 'AGN' ? .49 : .9,
    probs: { AGN: cls === 'AGN' ? .49 : .02, EB: .3, RRL: .15, SNIa: cls === 'SNIa' ? .9 : .06 },
  });
  const first = { dia_object_id: oid, page: 0, total_epochs: 26, next_page: 1, revision: 'abc',
    points: [...Array.from({length: 21}, (_, i) => point(i)), point(25, 'EB')],
    milestones: { first_obs_mjd: 61000 }, tns_report: { name: '2026abc' } };
  const last = { ...first, page: 1, next_page: null, tns_report: null,
    points: [point(21), point(22, 'SNIa'), point(23, 'RRL'), point(24)] };
  const renders = [];
  ctx.Plotly = ctx.window.Plotly = {
    react(el, series) { el.data = series; if (series.length) renders.push(series); },
  };
  return { ctx, fields, lsst, first, last, renders };
}

test('replay fills the preview once, keeps brief leaders, Flat ticks and first-page context', async () => {
  const { ctx, fields, lsst, first, last, renders } = replayFixture();
  const paths = [];
  ctx.apiJson = async url => {
    paths.push(url);
    if (paths.length === 1) return first;
    assert.match(fields.lsstProbCurveMeta.textContent, /22 of 26/);
    assert.doesNotMatch(fields.lsstProbTimeline.innerHTML, /Replay ≥/);
    return last;
  };
  const item = { dia_object_id: oid, n_valid_obs: 26, updated_at: 'a' };
  await ctx.renderLsstProbCurve(item);
  assert.match(paths[1], /prob-curve\?page=1&revision=abc$/);
  assert.equal(renders.length, 2);
  assert.equal(renders[0][0].x.at(-2), null);
  assert.equal(renders[0][0].y.at(-2), null);
  assert.deepEqual([...renders[1][0].x], Array.from({ length: 26 }, (_, i) => 61000 + i));
  assert.equal(renders[1].find(t => t.name === 'SNIa').y[22], 90);
  assert.deepEqual([...renders[1][0].y.slice(0, 4)], [null, null, null, 49]);
  const deferred = renders[1].at(-1);
  assert.equal(deferred.yaxis, 'y2');
  assert.equal(deferred.y.filter(y => y != null).length, 3);
  assert.equal(lsst.probCurveCache[oid].tns_report.name, '2026abc');
  assert.match(fields.lsstProbCurveMeta.textContent, /26 epochs · 23 scored/);
  fields.btnLsstReplayEarly.onclick();
  assert.deepEqual([...renders.at(-1)[0].x], Array.from({ length: 20 }, (_, i) => i + 1));
  assert.equal(renders.at(-1)[0].customdata[3][2], '61003.00000');
  fields.btnLsstReplayEarly.onclick();
  assert.equal(renders.at(-1)[0].x.length, 26);
  await ctx.renderLsstProbCurve(item);
  assert.equal(paths.length, 2);
  assert.throws(() => ctx.mergeReplayPage(first, { ...last, revision: 'other' }));
  assert.throws(() => ctx.mergeReplayPage(first, { ...last, points: last.points.slice(1) }));
});

test('an updated replay starts over and never appends an earlier revision', async () => {
  const { ctx, lsst, first, last } = replayFixture();
  let calls = 0;
  ctx.apiJson = async () => {
    if (++calls === 1) return first;
    if (calls === 2) throw Object.assign(Error('Restart the replay'), { status: 409 });
    return { ...(calls === 3 ? first : last), revision: 'b' };
  };
  await ctx.renderLsstProbCurve({ dia_object_id: oid, n_valid_obs: 26 });
  assert.equal(calls, 4);
  assert.equal(lsst.probCurveCache[oid].revision, 'b');
  assert.equal(lsst.probCurveCache[oid].points.length, 26);
});

test('a late replay page cannot repaint a different Rubin object', async () => {
  const { ctx, lsst, first, last, renders } = replayFixture();
  ctx.apiJson = async url => {
    if (!url.includes('?')) return first;
    lsst.selectedOid = 'another';
    return last;
  };
  await ctx.renderLsstProbCurve({ dia_object_id: oid, n_valid_obs: 26 });
  assert.equal(renders.length, 1);
  assert.equal(lsst.probCurveCache[oid].next_page, 1);
});

test('a cached empty replay clears the previous object', async () => {
  const { ctx, lsst, fields } = replayFixture();
  ctx.document.getElementById('lsstProbCurvePlot').data = [{ name: 'SNIa' }];
  lsst.probCurveCache = { [oid]: { points: [] } };
  await ctx.renderLsstProbCurve({ dia_object_id: oid, n_valid_obs: 26 });
  assert.equal(fields.lsstProbCurvePlot.data.length, 0);
  assert.equal(fields.lsstProbCurveMeta.textContent, 'No class scores yet');
});

test('a throttled replay waits for the requested pause and resumes the same page', async () => {
  const { ctx, first, last, lsst } = replayFixture();
  const calls = [];
  ctx.setTimeout = (done, ms) => { assert.equal(ms, 3000); Promise.resolve().then(done); };
  ctx.apiJson = async url => {
    calls.push(url);
    if (calls.length === 1) return first;
    if (calls.length === 2) throw Object.assign(Error('busy'), { status: 429, retryAfter: 3 });
    return last;
  };
  await ctx.renderLsstProbCurve({ dia_object_id: oid, n_valid_obs: 26 });
  assert.equal(calls.length, 3);
  assert.equal(calls[1], calls[2]);
  assert.equal(lsst.probCurveCache[oid].points.length, 26);
});

// Every call creates a new document. Only the browser's storage survives.
function replayStorage() {
  const records = new Map();
  return {
    getItem(key) { return records.get(key) ?? null; },
    setItem(key, value) { records.set(key, String(value)); },
    removeItem(key) { records.delete(key); },
  };
}

async function openReplay(storage, { revision = 'abc', scope = 'scope-a',
  report = 'AT 2026abc', interrupted = false } = {}) {
  const { ctx, lsst, first, last, renders } = replayFixture();
  ctx.window.localStorage = ctx.localStorage = storage;
  for (const page of [first, last]) {
    page.replay_scope = scope;
    page.revision = revision;
    for (const p of page.points) {
      p.utc = new Date((p.mjd - 40587) * 86400000 - 37000).toISOString();
      p.is_flat = p.n_obs < 4;
      p.dt_days = p.epoch;
      p.probs[p.top_class] = p.top_prob;
    }
  }
  first.tns_report = { name: report, added_utc: first.points[5].utc, added_mjd: first.points[5].mjd };
  const paths = [];
  ctx.apiJson = async url => {
    paths.push(url);
    if (paths.length === 1) return first;
    if (interrupted) throw Error('Network interrupted');
    return last;
  };
  await ctx.renderLsstProbCurve({ dia_object_id: oid, n_valid_obs: 26, updated_at: 'a' });
  const result = lsst.probCurveCache[oid];
  assert.match(paths[0], /\/prob-curve$/);
  assert.equal(result.revision, revision);
  assert.equal(result.tns_report.name, report);
  if (interrupted) {
    assert.equal(result.next_page, 1);
    assert.equal(result.points.length, 22);
  } else {
    assert.equal(result.next_page, null);
    assert.deepEqual(Array.from(result.points, p => p.epoch), Array.from({length: 26}, (_, i) => i));
    assert.equal(renders.at(-1).find(t => t.name === 'SNIa').y[22], 90);
  }
  return paths.length;
}

test('a completed replay revalidates on reload and keeps the current catalog report', async () => {
  const storage = replayStorage();
  assert.equal(await openReplay(storage), 2);
  assert.equal(await openReplay(storage, { report: 'SN 2026xyz' }), 1);
});

test('replay reload rejects changed photometry or model even at the same object and count', async () => {
  for (const change of [{ revision: 'def' }, { scope: 'scope-b' }]) {
    const storage = replayStorage();
    assert.equal(await openReplay(storage), 2);
    assert.equal(await openReplay(storage, change), 2);
  }
});

test('an interrupted replay never supplies a complete result on reload', async () => {
  const storage = replayStorage();
  assert.equal(await openReplay(storage, { interrupted: true }), 2);
  assert.equal(await openReplay(storage), 2);
});

test('replay still fetches every page with corrupt, blocked or full storage', async () => {
  const corrupt = replayStorage();
  assert.equal(await openReplay(corrupt), 2);
  const read = corrupt.getItem;
  corrupt.getItem = key => read(key) === null ? null : '{broken';
  const blocked = () => { throw Object.assign(Error('Denied'), { name: 'SecurityError' }); };
  const full = () => { throw Object.assign(Error('Full'), { name: 'QuotaExceededError' }); };
  for (const storage of [corrupt, {getItem: blocked, setItem: blocked, removeItem: blocked},
                         {...replayStorage(), setItem: full}]) {
    assert.equal(await openReplay(storage), 2);
  }
});

test('the calendar distinguishes pending scores from a measured gap, then preserves that gap', async () => {
  const { ctx, first, last, fields, lsst } = replayFixture();
  let layout, trace;
  ctx.Plotly.react = (_, traces, chart) => { layout = chart; trace = traces[0]; };
  const utc = mjd => new Date((mjd - 40587) * 86400000 - 37000).toISOString();
  for (const p of first.points.concat(last.points)) {
    if (p.epoch > 22) p.mjd += 149;
    p.utc = utc(p.mjd);
    if (p.epoch >= 4) p.n_obs += 1; // one simultaneous pair
  }
  first.time_gaps = [{ after_epoch: 22, start_mjd: 61022, end_mjd: 61172,
    start_utc: utc(61022), end_utc: utc(61172) }];
  const bands = () => layout.shapes.filter(s => s.type === 'rect').map(s => [s.x0, s.x1]);
  const meter = () => fields.lsstReplayProgress;
  let checked = false;
  ctx.apiJson = async url => {
    if (!url.includes('?')) return first;
    assert.equal(meter().value, 22);
    assert.equal(meter().max, 26);
    assert.equal(meter().hidden, false);
    assert.match(fields.lsstProbCurveMeta.textContent, /85%/);
    assert.doesNotMatch(fields.lsstProbTimeline.innerHTML, /Replay ≥/);
    assert.deepEqual(Array.from(bands()), [
      [utc(61020), utc(61022)], [utc(61022), utc(61172)], [utc(61172), utc(61174)],
    ]);
    assert.match(layout.annotations[0].text, /150 days/);
    checked = true;
    return last;
  };
  await ctx.renderLsstProbCurve({ dia_object_id: oid, n_valid_obs: 27 });
  assert.ok(checked);
  assert.equal(meter().hidden, true);
  assert.match(fields.lsstProbTimeline.innerHTML, /Replay ≥50% and ≥85%/);
  assert.equal(trace.x[23], null);
  assert.equal(trace.x[24], utc(61172));
  assert.deepEqual(Array.from(bands()), [[utc(61022), utc(61172)]]);
  fields.btnLsstReplayNumber.onclick();
  assert.equal(layout.xaxis.type, 'linear');
  assert.equal(layout.xaxis.title.text, 'Observation number');
  assert.deepEqual(Array.from(trace.x), Array.from({ length: 26 }, (_, i) => i < 4 ? i + 1 : i + 2));
  assert.match(layout.xaxis.ticktext[0], /^#1<br>.*<br>61000/);
  assert.equal(layout.annotations.length, 0);
  assert.equal(trace.customdata[23][2], '61172.00000');
  fields.btnLsstReplayDates.onclick();
  assert.equal(layout.xaxis.type, 'date');
  assert.equal(trace.x[23], null);
  assert.equal(lsst.probCurveCache[oid].points.length, 26);
});

test('replay starts near the chart, continues offscreen, and pauses in a hidden tab', async () => {
  const { ctx, first, last, lsst } = replayFixture();
  const listeners = new Set();
  ctx.document.addEventListener = (event, fn) => listeners.add(fn);
  ctx.document.removeEventListener = (event, fn) => listeners.delete(fn);
  let seen = 0, requests = 0;
  ctx.window.IntersectionObserver = class {
    constructor(fn) { this.fn = fn; }
    observe() { seen++; this.fn([{isIntersecting: true}]); }
    disconnect() {}
  };
  ctx.apiJson = async () => {
    if (++requests === 1) {
      ctx.document.hidden = true;
      return first;
    }
    return last;
  };
  const pending = ctx.renderLsstProbCurve({ dia_object_id: oid, n_valid_obs: 26 });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests, 1);
  assert.equal(listeners.size, 1);
  ctx.document.hidden = false;
  for (const fn of listeners) fn();
  await pending;
  assert.equal(seen, 1);
  assert.equal(requests, 2);
  assert.equal(listeners.size, 0);
  assert.equal(lsst.probCurveCache[oid].next_page, null);
});

test('expired entries, malformed points and inconsistent previews cannot replace fresh scores', async () => {
  for (const invalidate of [
    entry => { entry.saved = 0; },
    entry => { entry.points[22].epoch--; },
    entry => { entry.points[22].probs.AGN = 2; },
    entry => { entry.points[22].utc = 'unavailable'; },
    entry => { entry.points[22].top_prob = .23; },
    entry => { entry.points[4].top_prob = .93; },
  ]) {
    const storage = replayStorage();
    assert.equal(await openReplay(storage), 2);
    const read = storage.getItem;
    storage.getItem = key => {
      const data = read(key);
      if (!data) return data;
      const entries = JSON.parse(data);
      invalidate(entries[0]);
      return JSON.stringify(entries);
    };
    assert.equal(await openReplay(storage), 2);
  }
});

test('Rubin deep links and the sky map start before either status request finishes', async () => {
  for (const view of ['lsst', 'skymap']) {
    const { ctx } = fixture();
    const calls = [];
    ctx.window.location = { search: '?view=' + view + (view === 'lsst' ? '&oid=' + oid : '') };
    ctx.URLSearchParams = URLSearchParams;
    ctx.document.getElementById = () => null;
    ctx.wireEvents = ctx.renderLsstClassLegend = ctx.setActiveTier = ctx.startLsstStatusHeartbeat = () => {};
    ctx.showToast = msg => assert.fail(msg);
    ctx.refreshStatus = ctx.refreshLsstStatus = () => new Promise(() => calls.push('status'));
    ctx.refreshAlerts = async () => calls.push('Roman');
    ctx.renderSkymap = async () => calls.push('map');
    let finish;
    ctx.refreshLsstAlerts = ({ skipAutoSelect }) => new Promise(resolve => {
      calls.push(skipAutoSelect ? 'queue' : 'auto');
      finish = resolve;
    });
    ctx.selectLsstObject = async id => calls.push(id);
    const boot = ctx.boot();
    await new Promise(resolve => setImmediate(resolve));
    if (view === 'lsst') {
      assert.deepEqual(calls, ['status', 'status', 'queue', oid]);
      finish();
    } else assert.deepEqual(calls, ['status', 'map']);
    await boot;
    assert.ok(!calls.includes('Roman'));
  }
});

test('a late Rubin status fills in calibration information without repeating object requests', async () => {
  const { ctx, fields, lsst, item } = predictionFixture();
  const status = lsst.status;
  lsst.status = null;
  lsst.currentItem = item;
  ctx.renderLsstInspector(item, {});
  assert.doesNotMatch(fields.lsstInspDiagnostics.innerHTML, /cutoffs/);
  ctx.apiJson = async () => status;
  ctx.renderLsstKnownCatalogs = ctx.renderLsstCutout = ctx.renderLsstCharts = () => assert.fail('duplicate request');
  await ctx.refreshLsstStatus();
  assert.match(fields.lsstInspDiagnostics.innerHTML, /cutoffs 0.967 \/ 1.242/);
});

test('the Roman sky drawer shares a lazy viewer load and points to the latest coordinates', async () => {
  const { ctx } = fixture();
  const scripts = [], targets = [];
  ctx.document.getElementById = () => ({ value: 'survey' });
  ctx.document.createElement = tag => ({ tag });
  ctx.document.head = { appendChild(el) { scripts.push(el); } };
  const first = ctx.renderAladinCutout(1, 2);
  await ctx.renderAladinCutout(3, 4);
  assert.equal(scripts.length, 1);
  assert.match(scripts[0].src, /AladinLite.*aladin\.js$/);
  ctx.window.A = { init: Promise.resolve(), aladin(el, options) { targets.push(options.target); } };
  scripts[0].onload();
  await first;
  assert.deepEqual(targets, ['3 4']);
});

test('new queue requests cancel outstanding pages even if the same filter is requested twice', async () => {
  const { ctx } = fixture();
  const lsst = vm.runInNewContext('state.lsst', ctx);
  ctx.document.getElementById = () => null;
  ctx.URLSearchParams = URLSearchParams;
  lsst.limit = 5000;
  const pending = [];
  ctx.apiJson = (url, { signal }) => new Promise(resolve => pending.push({ resolve, signal }));
  const old = ctx.refreshLsstAlerts({ skipAutoSelect: true });
  pending[0].resolve({ alerts: [{ dia_object_id: oid }], total: 5000 });
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(pending.length > 1);
  const previous = pending.splice(0);
  const current = ctx.refreshLsstAlerts({ skipAutoSelect: true });
  for (const request of previous) {
    assert.equal(request.signal.aborted, true);
    request.resolve({ alerts: [] });
  }
  pending[0].resolve({ alerts: [{ dia_object_id: sibling }], total: 1 });
  await Promise.all([old, current]);
  assert.equal(pending.length, 1);
  assert.equal(lsst.alerts[0].dia_object_id, sibling);
});

test('light-curve redraws and map selections do not start another replay for the old object', async () => {
  const { ctx, lsst, item, curve, fields } = curveFixture();
  let replays = 0;
  lsst.currentItem = item;
  lsst.loaded = true;
  ctx.apiJson = async () => curve;
  ctx.renderLsstProbCurve = () => replays++;
  await ctx.renderLsstAntaresGraph(item);
  lsst.graphUnit = 'flux';
  await ctx.renderLsstAntaresGraph(item);
  assert.equal(replays, 0);
  ctx.renderSkymap = () => {};
  ctx.switchView('skymap');
  let hidden = false;
  ctx.document.getElementById('lsstInspectorContent');
  fields.lsstInspectorContent.classList.add = () => { hidden = true; };
  ctx.renderLsstActiveGraph = () => assert.fail('old graph');
  ctx.switchView('lsst', { skipLsstAutoSelect: true });
  assert.ok(hidden);
  assert.equal(replays, 0);
});

test('leaving Rubin stops an active replay and returning resumes from the first missing page', async () => {
  const { ctx, lsst, first, last } = replayFixture();
  const get = ctx.document.getElementById;
  ctx.document.getElementById = id => {
    const el = get(id);
    el.classList.toggle = () => {};
    el.classList.remove = el.classList.delete;
    return el;
  };
  lsst.loaded = true;
  lsst.currentItem = { dia_object_id: oid, n_valid_obs: 26, updated_at: 'a' };
  const paths = [];
  ctx.apiJson = async (url, { signal }) => {
    paths.push(url);
    if (paths.length === 1) return first;
    if (paths.length === 2) return new Promise(resolve => signal.addEventListener('abort', () => resolve(last)));
    return last;
  };
  ctx.renderLsstActiveGraph = () => {};
  const loading = ctx.renderLsstProbCurve(lsst.currentItem);
  await new Promise(resolve => setImmediate(resolve));
  ctx.switchView('api');
  assert.ok(lsst.probCurveAbort.signal.aborted);
  await loading;
  assert.equal(lsst.probCurveCache[oid].next_page, 1);
  ctx.switchView('lsst');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(paths.length, 3);
  assert.equal(paths[2], paths[1]);
  assert.match(paths[2], /page=1&revision=abc/);
  assert.equal(lsst.probCurveCache[oid].next_page, null);
});

function skyFixture() {
  const { ctx } = fixture();
  const fields = {};
  ctx.document.getElementById = id => fields[id] ||= {};
  ctx.document.querySelectorAll = () => [];
  const state = vm.runInNewContext('state', ctx);
  state.activeView = 'skymap';
  const map = vm.runInNewContext('skyMap', ctx);
  return { ctx, fields, state, map };
}

test('concurrent Rubin map loads share one compact request and never plot missing coordinates', async () => {
  const { ctx, fields, map } = skyFixture();
  const calls = [];
  let draws = 0;
  ctx.skyDraw = () => draws++;
  const p = { id: oid, ra: 0, dec: 0, label: 'AGN', score: .9 };
  ctx.apiJson = async path => {
    calls.push(path);
    return { points: [p, { ...p, ra: null }, { ...p, dec: -91 }, { ...p, id: Number(oid) },
      { ...p, id: sibling, label: 'Flat' }, { ...p, id: '101', label: 'Earlier score' }] };
  };
  await Promise.all([ctx.renderSkymap(), ctx.renderSkymap()]);
  assert.equal(draws, 1);
  assert.equal(map.visible.length, 3);
  assert.deepEqual(calls, ['/api/v1/lsst/skymap?prior_mode=sky']);
  assert.match(fields.skymapClassLegend.innerHTML, /Scored only<span>1/);
  ctx.skySelect('+');
  assert.equal(map.visible.length, 1);
  assert.equal(map.visible[0].id, oid);
  ctx.skySelect('Earlier score');
  assert.equal(map.visible.length, 1);
  assert.equal(ctx.skyScored(map.visible[0]), false);
  await ctx.renderSkymap();
  assert.equal(calls.length, 1);
  ctx.apiJson = async () => { throw Error('offline'); };
  await ctx.renderSkymap({forceReload: true});
  assert.match(fields.skymapSummary.textContent, /previous positions/);
  assert.equal(map.points.length, 3);
});

test('map uses the latest prior and opens the exact object under the pointer', async () => {
  const { ctx, state, map } = skyFixture();
  let finish;
  const p = { id: oid, ra: 359, dec: 1, label: 'AGN', score: .9 };
  ctx.apiJson = async () => new Promise(resolve => { finish = resolve; });
  const old = ctx.renderSkymap();
  state.lsst.priorMode = 'plasticc';
  ctx.apiJson = async () => ({points: [p, { ...p, id: sibling, ra: 1, dec: -1 }]});
  await ctx.renderSkymap();
  finish({points: []});
  await old;
  assert.equal(map.prior, 'plasticc');
  assert.equal(map.view.ra, 0);
  assert.ok(map.view.width > 2 && map.view.width < 3);
  assert.ok(ctx.skyFit([p]).width > 0);
  map.hits = [{p, x: 6, y: 7}, {p: map.points[1], x: 12, y: 9}];
  assert.equal(ctx.skyNearest(25, 36), null);
  const calls = [];
  ctx.switchView = (name, opts) => calls.push(name, opts.skipLsstAutoSelect);
  ctx.selectLsstObject = id => calls.push(id);
  ctx.skyOpen(ctx.skyNearest(5, 7));
  assert.deepEqual(calls, ['lsst', true, oid]);
});

test('map and API never load the chart library, Rubin loads it once even during a tab switch', async () => {
  const { ctx, state } = skyFixture();
  const scripts = [];
  ctx.document.getElementById = () => null;
  ctx.document.head = { appendChild(script) { scripts.push(script); } };
  ctx.document.createElement = () => ({});
  ctx.renderSkymap = () => {};
  state.lsst.loaded = true;
  ctx.switchView('skymap');
  ctx.switchView('api');
  assert.equal(scripts.length, 0);
  ctx.switchView('lsst');
  ctx.switchView('skymap');
  ctx.switchView('lsst');
  assert.equal(scripts.length, 1);
  assert.match(scripts[0].src, /plotly-/);
  let draws = 0;
  state.lsst.currentItem = {dia_object_id: oid};
  ctx.renderLsstActiveGraph = ctx.renderLsstProbCurve = () => draws++;
  ctx.renderLsstCharts();
  assert.equal(draws, 0);
  ctx.window.Plotly = {};
  scripts[0].onload();
  assert.equal(draws, 2);
});

function rubinPhoneFixture(narrow = true) {
  const { ctx } = fixture();
  const classes = new Set();
  const panel = {
    classList: {
      contains: name => classes.has(name), add: name => classes.add(name), remove: name => classes.delete(name),
      toggle(name, on) { if (on) classes.add(name); else classes.delete(name); },
    },
    querySelector: () => null, scrollIntoView() {},
  };
  ctx.window.matchMedia = query => ({ matches: narrow && query === '(max-width: 740px)' });
  ctx.window.location = { href: 'https://example.test/?view=lsst' };
  ctx.window.history = { replaceState() {}, pushState() {} };
  ctx.window.scrollTo = () => {};
  ctx.window.requestAnimationFrame = ctx.requestAnimationFrame = fn => fn();
  ctx.document.getElementById = id => id === 'view-lsst' ? panel : null;
  ctx.document.querySelector = () => null;
  ctx.CSS = { escape: String };
  ctx.URLSearchParams = URLSearchParams;
  ctx.renderLsstInspector = () => {};
  return { ctx, lsst: vm.runInNewContext('state.lsst', ctx), detail: () => classes.has('phone-detail') };
}

test('a phone opens the inspector only after both responses match and can return to the queue', async () => {
  const { ctx, detail } = rubinPhoneFixture();
  assert.equal(ctx.rubinPhone(), true);
  const pending = [];
  ctx.apiJson = () => new Promise(resolve => pending.push(resolve));
  const loading = ctx.selectLsstObject(oid, { openDetail: true, throwOnError: true });
  assert.equal(detail(), false);
  pending[0]({ dia_object_id: oid });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(detail(), false);
  pending[1]({ dia_object_id: oid });
  await loading;
  assert.equal(detail(), true);
  ctx.returnRubinQueue();
  assert.equal(detail(), false);
});

test('failed or mismatched object requests cannot open the phone inspector', async () => {
  for (const failure of ['offline', 'detail', 'curve']) {
    const { ctx, detail } = rubinPhoneFixture();
    ctx.apiJson = async url => {
      const curve = url.includes('/lightcurve');
      if (failure === 'offline' && curve) throw Error('offline');
      return { dia_object_id: (curve ? 'curve' : 'detail') === failure ? sibling : oid };
    };
    await assert.rejects(ctx.selectLsstObject(oid, { openDetail: true, throwOnError: true }), /offline|does not match/);
    assert.equal(detail(), false);
  }
});

test('a stale phone selection cannot reopen details after returning to the queue', async () => {
  const { ctx, detail } = rubinPhoneFixture();
  const old = [];
  ctx.apiJson = () => new Promise(resolve => old.push(resolve));
  const stale = ctx.selectLsstObject(oid, { openDetail: true });
  ctx.apiJson = async () => ({ dia_object_id: sibling });
  await ctx.selectLsstObject(sibling, { openDetail: true, throwOnError: true });
  assert.equal(detail(), true);
  ctx.returnRubinQueue();
  for (const resolve of old) resolve({ dia_object_id: oid });
  await stale;
  assert.equal(detail(), false);
});

test('phone queues skip automatic and forced first selection while desktop still selects', async () => {
  for (const narrow of [true, false]) {
    const { ctx, lsst, detail } = rubinPhoneFixture(narrow);
    assert.equal(ctx.rubinPhone(), narrow);
    const calls = [];
    const select = ctx.selectLsstObject;
    ctx.apiJson = async () => ({ alerts: [{ dia_object_id: oid }], total: 1 });
    ctx.selectLsstObject = id => calls.push(id);
    await ctx.refreshLsstAlerts();
    assert.equal(lsst.alerts.length, 1);
    assert.deepEqual(calls, narrow ? [] : [oid]);
    lsst.currentItem = { dia_object_id: sibling };
    await ctx.refreshLsstAlerts({ forceSelectFirst: true });
    assert.deepEqual(calls, narrow ? [] : [oid, oid]);
    ctx.apiJson = async () => ({ dia_object_id: oid });
    if (!narrow) await select(oid, { openDetail: true, throwOnError: true });
    assert.equal(detail(), false);
  }
});

test('Rubin shows summed category scores but preserves individual classes, sets and BinML ranking', () => {
  const { ctx, item, text } = predictionFixture();
  const sn = Object.freeze({ ...item, top_class: 'SNIa', top_prob: .43, conformal_set_95: ['SNIa', 'SNII'],
    probabilities: Object.freeze({ SNIa: .43, SNII: .31, 'SLSN-I': .06, AGN: .2 }) });
  ctx.renderLsstInspector(sn);
  assert.match(text.lsstVerdictHeadline, /Supernova \(80\.0%\)/);
  assert.match(text.lsstVerdictDetail, /BinML best guess · SNIa \(43\.0%\).*SNIa, SNII/);
  assert.match(ctx.rubinReportScore(sn), /Supernova \(80\.0%\).*SNIa \(43\.0%\)/);
  const lens = { ...item, top_class: 'uLens-Single', top_prob: .52,
    probabilities: { 'uLens-Single': .52, 'uLens-Binary': .19, AGN: .29 } };
  ctx.renderLsstInspector(lens);
  assert.match(text.lsstVerdictHeadline, /Microlensing \(71.0%\)/);
  assert.match(text.lsstVerdictDetail, /best guess · uLens-Single/);
  const split = { ...item, top_prob: .37, probabilities: { AGN: .37, SNII: .33, SNIa: .3 } };
  ctx.renderLsstInspector(split);
  assert.match(text.lsstVerdictHeadline, /AGN \(37.0%\)/);
  assert.match(text.lsstVerdictDetail, /Supernova scores higher \(63.0%\)/);
});

test('second opinion distinguishes category from subtype and never leaks across rows or priors', () => {
  const { ctx, item, fields, text, lsst } = predictionFixture();
  const card = fields.lsstSecondOpinion = {};
  const opinion = { state: 'ready', category: 'Supernova', category_prob: .95, best_guess: 'SNII',
    latest_mjd: 61045.99912, facts: { both_signs: true, gaia: { matched: true, sep_arcsec: .201 } } };
  const row = { ...item, second_opinion: opinion };
  ctx.renderLsstInspector(row);
  assert.match(text.lsstVerdictHeadline, /AGN/);
  assert.equal(text.lsstOpinionState, 'Different category');
  assert.match(text.lsstOpinionResult, /Supernova \(95.0%\)/);
  assert.match(text.lsstOpinionEvidence, /SNII.*reference.*Gaia DR4.*0.20″.*61045.9991/);
  assert.doesNotMatch(text.lsstOpinionEvidence, /lists it as/);
  assert.doesNotMatch(ctx.rubinReportScore(row), /Second opinion|95.0%/);
  ctx.renderLsstInspector({ ...item, second_opinion: { ...opinion, category: 'RRL', best_guess: null,
    facts: { gaia: { ...opinion.facts.gaia, listed_type: 'RRL' } } } });
  assert.match(text.lsstOpinionResult, /RRL \(95.0%\)/);
  assert.match(text.lsstOpinionEvidence, /Gaia DR4 lists it as RRL/);
  assert.doesNotMatch(text.lsstOpinionEvidence, /Model score for this type|kpc/);
  ctx.renderLsstInspector({ ...item, second_opinion: { ...opinion, category: 'RRL', category_source: 'gaia_dr4', category_prob: .12,
    best_guess: null, facts: { gaia: { ...opinion.facts.gaia, listed_type: 'RRL' } } } });
  assert.equal(text.lsstOpinionResult, 'RRL (from Gaia DR4)');
  assert.match(text.lsstOpinionEvidence, /Model score for this type 12.0%.*Gaia DR4 lists it as RRL/);
  for (const [height, shown] of [[21.62, true], [4.9, false], [null, false]]) {
    ctx.renderLsstInspector({ ...item, second_opinion: { ...opinion, category: 'Dwarf-Nova', best_guess: null,
      facts: { dwarf_nova_height_kpc: height } } });
    assert.match(text.lsstOpinionResult, /Dwarf-Nova \(95.0%\)/);
    assert.equal(/Doubtful · about 22 kpc above the Milky Way disc/.test(text.lsstOpinionEvidence), shown);
  }
  ctx.renderLsstInspector({ ...row, top_class: 'SNIa', top_prob: .7, probabilities: { SNIa: .7, SNII: .3 } });
  assert.equal(text.lsstOpinionState, 'Same category');
  for (const change of [{ n_valid_obs: 3 }, { top_class: 'Flat' }, { enriched_mjd: 1, latest_mjd: 2 },
    { model_stage: 'v9.1-base' }, { second_opinion: null }, { second_opinion: { ...opinion, category_prob: -1 } }]) {
    ctx.renderLsstInspector({ ...row, ...change });
    assert.equal(card.className, 'hidden');
    assert.equal(text.lsstOpinionResult + text.lsstOpinionEvidence, '');
  }
  for (const state of ['waiting', 'not_possible']) {
    ctx.renderLsstInspector({ ...row, second_opinion: { state } });
    assert.match(card.className, /pending/);
    assert.match(text.lsstOpinionState, state === 'waiting' ? /Waiting/ : /Unavailable/);
    assert.equal(text.lsstOpinionResult, '');
  }
  lsst.priorMode = 'plasticc';
  ctx.renderLsstInspector(row);
  assert.equal(card.className, 'hidden');
});

test('Rubin agreement filter is limited to sky and compact rows keep the selected category score', () => {
  const { ctx, item, fields, lsst } = predictionFixture();
  ctx.URLSearchParams = URLSearchParams;
  const option = {};
  fields.lsstClassSelect = { querySelector: () => option };
  ctx.syncRubinOpinionFilter();
  assert.equal(option.hidden, true);
  lsst.status.second_opinion_enabled = true;
  ctx.syncRubinOpinionFilter();
  assert.equal(option.hidden, false);
  lsst.classFilter = '__SN_AGREE__';
  const params = ctx.buildLsstQueryParams();
  assert.equal(params.get('sn_agreement'), 'true');
  assert.equal(params.has('top_class'), false);
  const queue = fields.lsstTableBody = { querySelectorAll: () => [] };
  const row = { ...item, top_class: 'SNIa', top_prob: .5, display_category_prob: .93, second_opinion_category: 'AGN' };
  lsst.alerts = [row];
  ctx.renderLsstTable();
  assert.match(queue.innerHTML, /Supernova 93%/);
  assert.match(queue.innerHTML, /Second opinion · AGN/);
  lsst.alerts = [{ ...row, display_category_prob: undefined, probabilities: { SNIa: .5, SNII: .41 } }];
  ctx.renderLsstTable();
  assert.match(queue.innerHTML, /Supernova 91%/);
  lsst.alerts = [{ ...row, n_valid_obs: 3 }];
  ctx.renderLsstTable();
  assert.doesNotMatch(queue.innerHTML, /Supernova|%|Second opinion/);
  lsst.priorMode = 'plasticc';
  ctx.showToast = () => {};
  ctx.syncRubinOpinionFilter();
  const alt = ctx.buildLsstQueryParams();
  assert.equal(alt.has('sn_agreement'), false);
  assert.equal(alt.get('sn_only'), 'true');
});

test('single-night light curves keep MJD ticks distinct and explain the plotted data', async () => {
  const { ctx, fields, item, curve } = visitFixture();
  curve.mjd = [61400.21001, 61400.21021, 61400.21051, 61400.21091];
  curve.flux_njy = [-805, -510, null, -52];
  await ctx.renderLsstAntaresGraph({ ...item, n_dia_sources: 6 });
  const { xaxis } = fields.lsstLcPlot.layout;
  for (const step of [.0000001, .000001, .0002, .004, .05, .1, 2]) {
    const stop = xaxis.tickformatstops.find(({ dtickrange: [lo, hi] }) =>
      (lo == null || step >= lo) && (hi == null || step < hi));
    const digits = Number(stop.value.match(/\d+/)[0]);
    const labels = [0, 1, 2].map(k => (61400.21 + k * step).toFixed(digits));
    assert.equal(new Set(labels).size, 3);
  }
  assert.match(fields.lsstObsCountBadge.textContent, /4 plotted/);
  assert.match(fields.lsstCountNote.textContent, /3 detections and 1 upper limit.*6 detections/);
  assert.match(fields.lsstNegativeFluxNote.textContent, /Every detection is fainter.*Diamonds.*triangles/);
  curve.flux_njy[0] = 200;
  await ctx.renderLsstAntaresGraph({ ...item, n_dia_sources: 3 }, { forceRefresh: true });
  assert.doesNotMatch(fields.lsstNegativeFluxNote.textContent, /Every detection/);
  assert.doesNotMatch(fields.lsstCountNote.textContent, /archive/);
});

test('phone class picker mirrors map filters and resets with the available sky', () => {
  const { ctx, fields, map } = skyFixture();
  map.points = [{ id: oid, label: 'AGN', score: .92 }, { id: sibling, label: 'Flat' }];
  ctx.skyDraw = () => {};
  ctx.skyLegend();
  assert.match(fields.skyClassSelect.innerHTML, /All objects \(2\).*Scored only \(1\).*AGN \(1\)/s);
  ctx.skySelect('AGN');
  assert.equal(fields.skyClassSelect.value, 'AGN');
  assert.equal(map.visible[0].id, oid);
  map.points = map.points.slice(1);
  ctx.skyLegend();
  ctx.skySelect(map.filter);
  assert.equal(fields.skyClassSelect.value, '*');
  assert.equal(map.visible[0].id, sibling);
});

test('touch zooms crowded fields and shared coordinates retain exact selectable IDs', () => {
  const { ctx, fields, map } = skyFixture();
  const ids = [oid, sibling, '102', '103'];
  const opened = [];
  let draws = 0, offered = 0;
  ctx.skyDraw = () => draws++;
  ctx.skyOpen = hit => opened.push(hit.p.id);
  fields.skyOverlap = { showModal() { offered++; }, close() {} };
  fields.skyChoices = {};
  map.view = { width: 12, height: 6 };
  map.hits = ids.map((id, i) => ({ x: 21 + i * 2, y: 24, p: { id, ra: 140 + i, dec: 20, label: 'AGN' } }));
  ctx.skyPick(21, 24, false);
  assert.deepEqual(opened, [oid]);
  ctx.skyPick(21, 24, true);
  assert.equal(draws, 1);
  assert.equal(map.view.width, 2);
  assert.equal(map.view.ra, 140);
  for (const h of map.hits) { h.p.ra = 140; h.x = 21; }
  ctx.skyPick(21, 24, true);
  assert.equal(offered, 1);
  assert.ok(fields.skyChoices.innerHTML.includes(sibling));
  fields.skyChoices.onclick({ target: { closest: () => ({ dataset: { oid: sibling } }) } });
  assert.deepEqual(opened, [oid, sibling]);
  map.hits[0].p.ra = 140.000001;
  map.view.width = map.view.height = .002;
  ctx.skyPick(21, 24, true);
  assert.equal(offered, 2);
  assert.equal(draws, 1);
});

test('long Rubin histories negotiate progressive pages and follow bounded warm batches', async () => {
  const {ctx, lsst, first, last} = replayFixture();
  const paths = [];
  ctx.apiJson = async url => {
    paths.push(url);
    return paths.length === 1 ? first : last;
  };
  await ctx.renderLsstProbCurve({dia_object_id: oid, n_valid_obs: 384, n_dia_sources: 1815});
  assert.match(paths[0], /prob-curve\?progressive=true$/);
  assert.match(paths[1], /page=1&revision=abc&progressive=true$/);
  assert.equal(lsst.probCurveCache[oid].points.length, 26);
  const joined = {...last, through_page: 2, next_page: 3, points: last.points.slice(0, 2)};
  const next = ctx.mergeReplayPage(first, joined);
  assert.equal(next.next_page, 3);
  assert.throws(() => ctx.mergeReplayPage(first, {...joined, next_page: 4}));
  assert.throws(() => ctx.mergeReplayPage(first, {...joined, through_page: 0}));
  assert.throws(() => ctx.mergeReplayPage(first, {...joined, through_page: 41, next_page: 42}));
});

test('progressive loading tint leaves already scored islands clear in both coordinate modes', () => {
  const {ctx} = replayFixture();
  const points = [0,1,3,4,5,8,9].map(epoch => ({epoch,n_obs:epoch+1,mjd:61000+epoch}));
  for (const numbered of [false,true]) {
    const shapes = [];
    ctx.drawReplayIntervals(shapes, [], points, [], true, numbered, false);
    assert.deepEqual(shapes.map(s => [s.x0,s.x1]), numbered ? [[2,4],[6,9]] : [[61001,61003],[61005,61008]]);
  }
});

test('explicit Rubin previews paint before scrolling and load TNS separately only once', async () => {
  const {ctx, fields, lsst, first, last, renders} = replayFixture();
  const item = {dia_object_id: oid, n_valid_obs: 384, fink_main_label: 'ANTARES:ANTxyz'};
  assert.equal(ctx.replayPreviewQuery(item), '?progressive=true&defer_timeline=true');
  first.tns_report.added_utc = '2026-01-01T00:00:00Z';
  const part = {...first, tns_report: null, timeline_deferred: true, replay_scope: 'model'};
  lsst.replayPreview = {item, request: Promise.resolve({part})};
  const paths = [];
  let show;
  ctx.document.addEventListener = () => {};
  ctx.document.removeEventListener = () => {};
  ctx.window.IntersectionObserver = class {
    constructor(cb) { show = () => cb([{isIntersecting: true}]); }
    observe() {}
    disconnect() {}
  };
  ctx.apiJson = async url => {
    paths.push(url);
    if (url.includes('timeline_only')) return {...part, tns_report: first.tns_report};
    return {...last, replay_scope: 'model'};
  };
  const pending = ctx.renderLsstProbCurve(item);
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(renders.length > 0);
  assert.equal(paths.length, 1);
  assert.match(paths[0], /timeline_only=true&revision=abc/);
  assert.match(fields.lsstProbTimeline.innerHTML, /2026abc/);
  show();
  await pending;
  assert.equal(paths.length, 2);
  assert.match(paths[1], /page=1/);
  assert.equal(lsst.probCurveCache[oid].tns_report.name, '2026abc');
});

test('replay epoch slider prioritizes an exact missing epoch without advancing the cursor', async () => {
  const {ctx, first, last, fields} = replayFixture();
  ctx.setTimeout = fn => fn();
  const history = {...first, total_epochs: 250, replay_scope: 'model',
    points: [...first.points.slice(0, 21), {...first.points.at(-1), epoch: 249}]};
  const ctrl = new AbortController();
  let pending;
  const paths = [];
  ctx.apiJson = url => new Promise(resolve => { paths.push(url); pending = resolve; });
  const update = ctx.replayInspector('/prob-curve', () => true, ctrl.signal, () => history, true);
  update();
  const slider = fields.lsstEpochSlider, output = fields.lsstEpochResult;
  assert.equal(slider.max, 250);
  slider.value = '23';
  await slider.oninput();
  assert.equal(paths.length, 0);
  const request = slider.onchange();
  await new Promise(resolve => setImmediate(resolve));
  assert.match(paths[0], /revision=abc&focus_epoch=22$/);
  pending({...history, point: {...last.points[1], utc: '2026-01-01T00:00:00Z'}});
  await request;
  assert.match(output.textContent, /SNIa 90.0%.*2026-01-01.*UTC.*MJD 61022/);
  assert.equal(history.next_page, 1);
  assert.equal(history.points.length, 22);
  fields.lsstEpochInput.value = '1';
  await fields.lsstEpochInput.onchange();
  assert.match(output.textContent, /^Flat ·/);
  assert.equal(paths.length, 1);
  slider.value = '24';
  const stale = slider.onchange();
  await new Promise(resolve => setImmediate(resolve));
  slider.value = '10';
  await slider.oninput();
  pending({...history, point: last.points[2]});
  await stale;
  assert.match(output.textContent, /^AGN /);
  assert.doesNotMatch(output.textContent, /RRL/);
  ctrl.abort();
});

test('the epoch picker suppresses stale model results and handles changed histories', async () => {
  const {ctx, first, last, fields} = replayFixture();
  ctx.setTimeout = fn => fn();
  let data = {...first, replay_scope: 'new', total_epochs: 500};
  const ctrl = new AbortController();
  const mount = mode => ctx.replayInspector('/prob-curve', () => true, ctrl.signal, () => data, mode);
  mount(false)();
  assert.equal(fields.lsstReplayInspect.hidden, true);
  const update = mount(true);
  update();
  ctx.apiJson = async () => ({...data, replay_scope: 'old', point: last.points[1]});
  fields.lsstEpochInput.value = '23';
  await fields.lsstEpochInput.onchange();
  assert.match(fields.lsstEpochResult.textContent, /unavailable/);
  data = null;
  update();
  assert.equal(fields.lsstReplayInspect.hidden, true);
});

test('a prepared replay replaces the previous partial visit without requesting more pages', async () => {
  const {ctx, lsst, first, last} = replayFixture();
  const item = {dia_object_id: oid, n_valid_obs: 384, updated_at: 'unchanged'};
  lsst.probCurveCache = {[oid]: {...first, itemUpdatedAt: item.updated_at}};
  const full = {...ctx.mergeReplayPage(first, last), through_page: 40, replay_scope: 'new'};
  lsst.replayPreview = {item, request: Promise.resolve({part: full})};
  const requests = [];
  ctx.apiJson = async url => { requests.push(url); return last; };
  await ctx.renderLsstProbCurve(item);
  assert.deepEqual(requests, []);
  assert.equal(lsst.probCurveCache[oid].points.length, 26);
  assert.equal(lsst.probCurveCache[oid].next_page, null);
  assert.equal(lsst.probCurveCache[oid].replay_scope, 'new');
});

test('stored photometry preserves signed detections and limits and excludes foreign parents', () => {
  const { ctx } = fixture();
  const phot = { mjd: [61001, 61002, 61003, 61004, 61005], band: ['g', 'i', 'i', 'r', 'y'],
    flux_fluxcal: [-100, 30, 1, 20, 100], flux_err_fluxcal: [1, 1, 2, 2, 1],
    detected: [true, false, true, true, true], point_dia_object_id: [oid, oid, oid, sibling, Number(oid)],
    dia_source_id: [point.dsid, '3', Number(point.dsid), '5', '6'] };
  const data = ctx.storedRubinCurve(oid, phot);
  assert.deepEqual([...data.dia_source_id], [point.dsid, '', '']);
  assert.deepEqual([...data.is_upper_limit], [false, true, false]);
  assert.equal(data.mag[0], 22.5);
  assert.equal(data.mag_lim[1], 27.5 - 2.5 * Math.log10(5));
  assert.ok(data.flux_njy[0] < 0 && data.is_negative[0]);
  assert.equal(data.flux_njy[1], null);
  assert.equal(ctx.storedRubinCurve(oid, { ...phot, point_dia_object_id: 'oops' }), null);
});

test('stored curve appears before ANTARES, control redraws share one fetch and keep selected images', async () => {
  const { ctx, lsst, fields, stamps, draw, click, curve } = epochRedrawFixture();
  lsst.currentPhot = { mjd: [point.mjd], band: ['g'], flux_fluxcal: [12],
    flux_err_fluxcal: [1], detected: [true], dia_source_id: [point.dsid] };
  const calls = [];
  ctx.apiJson = () => new Promise(resolve => calls.push(resolve));
  const first = draw();
  assert.equal(lsst.epochPoints.length, 1);
  assert.match(fields.lsstGraphSourceNote.textContent, /Stored/);
  click(0);
  const again = draw();
  assert.equal(calls.length, 1);
  assert.equal(stamps.length, 3);
  calls[0](curve);
  await Promise.all([first, again]);
  assert.equal(lsst.epochPoints.length, 3);
  assert.equal(lsst.selectedEpochIdx, 1);
  assert.equal(stamps.length, 3);
  assert.equal(fields.lsstGraphSourceNote.textContent, 'ANTARES');
});

test('failed or unrelated ANTARES response leaves the stored curve visible', async () => {
  const { ctx, lsst, fields, item, curve } = curveFixture();
  lsst.currentItem = item;
  lsst.currentPhot = { mjd: [point.mjd], band: ['g'], flux_fluxcal: [-7], flux_err_fluxcal: [1] };
  for (const response of [null, {...curve, dia_object_id: sibling}, {...curve, mjd: []}]) {
    ctx.apiJson = async () => { if (!response) throw Error('offline'); return response; };
    await ctx.renderLsstAntaresGraph(item);
    assert.match(fields.lsstGraphSourceNote.textContent, /Stored photometry/);
    assert.equal(lsst.epochPoints[0].band, 'g');
    assert.equal(lsst.antaresCache[oid], undefined);
  }
});

test('browser cache is allowed only for exact images, with headers still checked', async () => {
  const { ctx, headers, img } = fixture();
  const modes = [];
  ctx.fetch = async (url, opts) => { modes.push(opts.cache); return new Response('PNG', { headers }); };
  await ctx.loadLsstStamp(img, 'science', oid, {});
  await ctx.loadLsstStamp(img, 'science', oid, {}, point);
  assert.deepEqual(modes, ['no-store', 'default']);
  URL.revokeObjectURL(img.src);
});

test('first graph load with missing optional revision fields has no cache entry', async () => {
  const { ctx, curve, lsst } = curveFixture();
  ctx.apiJson = async () => curve;
  await ctx.renderLsstAntaresGraph({ dia_object_id: oid });
  assert.equal(lsst.epochPoints[0].dsid, point.dsid);
});

test('Roman field lookup returns the exact label first and rejects distant or malformed coordinates', () => {
  const module = readFileSync(require.resolve('../broker/web/roman-archive.js'), 'utf8');
  const ctx = {};
  vm.runInNewContext(module.replace('export async function openArchive', 'async function openArchive'), ctx);
  const stars = [{ label: 121, ra: 268.479, dec: -28.64165 }, { label: 21, ra: 268.47746864, dec: -28.64164785 }];
  assert.equal(ctx.searchField(stars, '21')[0].label, 21);
  const hits = ctx.searchField(stars, '268.47746864, -28.64164785');
  assert.equal(hits[0].label, 21);
  assert.equal(hits.length, 2);
  for (const q of ['0,0', '268,', '268, 91', 'Infinity,0', '2e2,0']) assert.equal(ctx.searchField(stars, q).length, 0);
});

test('Roman field pages validate every source against the compact index, keeping original masks', () => {
  const ctx = {};
  const module = readFileSync(require.resolve('../broker/web/roman-archive.js'), 'utf8');
  vm.runInNewContext(module.replace('export async function openArchive', 'async function openArchive'), ctx);
  const read = n => JSON.parse(readFileSync(require.resolve('../broker/web/roman-field/' + n + '.json')));
  const data = read('index'), index = ctx.readIndex(data);
  let count = 0;
  for (let p = 0; p < Math.ceil(index.length / data.page_size); p++) {
    for (const star of ctx.readPage(data, index, p, read(p))) count += star.rows.length;
  }
  assert.equal(count, 424340);
  const page = read(0);
  assert.equal(ctx.readPage(data, index, 0, page)[0].rows[0].flags, 4102);
  assert.throws(() => ctx.readPage(data, index, 1, page));
  page[0][1][0][4] = -1;
  assert.throws(() => ctx.readPage(data, index, 0, page));
});

test('the night check names exact numbers and says all only when every object is stored', () => {
  const { ctx } = fixture();
  const text = night => ctx.rubinNightCheck({ nights: [{ night: '2026-12-28', listed: 3100, stored: 3100, missing: 0, ...night }] });
  assert.equal(text({}), ` · 28 Dec night: all ${(3100).toLocaleString()} objects stored`);
  assert.equal(text({ stored: 3099, missing: 1 }), ` · 28 Dec night: 1 of ${(3100).toLocaleString()} objects missing`);
  assert.equal(text({ stored: 0, missing: 3100 }), ` · 28 Dec night: ${(3100).toLocaleString()} of ${(3100).toLocaleString()} objects missing`);
  assert.equal(text({ listed: 0, stored: 0, fink_objects: 290000 }), ` · 28 Dec night: ANTARES lists no objects, Fink has ${(290000).toLocaleString()}`);
  assert.equal(text({ listed: 1, stored: 1 }), ' · 28 Dec night: 1 object stored');
  assert.equal(text({ listed: 1, stored: 0, missing: 1 }), ' · 28 Dec night: 1 of 1 object missing');
  assert.equal(text({ fink_objects: 290000 }), ` · 28 Dec night: all ${(3100).toLocaleString()} objects stored, Fink has ${(290000).toLocaleString()}`);
  assert.equal(text({ fink_objects: 5000 }), ` · 28 Dec night: all ${(3100).toLocaleString()} objects stored`);
  assert.equal(text({ unreadable: 2 }), ` · 28 Dec night: ${(3100).toLocaleString()} objects stored, 2 unreadable`);
  assert.equal(text({ stored: 3099, missing: 1, unreadable: 1 }), ` · 28 Dec night: 1 of ${(3100).toLocaleString()} objects missing, 1 unreadable`);
  for (const none of [undefined, {}, { nights: [] }, { nights: [{ night: '2026-12-28', listed: 0 }] }]) assert.equal(ctx.rubinNightCheck(none), '');
});

const asteroid = '21163611744579928';  // The letters K01X31X
const solarRow = { ss_object_id: asteroid, name: '2001 XX31', ra_deg: 10, dec_deg: -5, first_mjd: 61300, latest_mjd: 61380,
  n_points: 2, updated_at: '2026-12-29T08:00:00Z' };

test('a Solar System ID goes to its own endpoints and no other Rubin ID does', async () => {
  const { ctx, requests, img } = fixture();
  assert.ok([asteroid, '20892062319851866', '4848469374965657904'].every(ctx.solarSystemId));  // The last one is CI95O010.
  assert.ok(![oid, '171777777777777777', '123', 'ANT2026abc', '', null, undefined].some(ctx.solarSystemId));
  await ctx.loadLsstStamp(img, 'science', asteroid, {}, point);
  assert.equal(requests[0], `/api/v1/lsst/solar-system/${asteroid}/cutout?kind=science&dia_source_id=${point.dsid}`);
});

test('the Solar System entry lists stored objects without a class score or a Flat label', async () => {
  const { ctx } = fixture();
  ctx.URLSearchParams = URLSearchParams;
  const lsst = vm.runInNewContext('state.lsst', ctx);
  const calls = [], hidden = {}, queue = { innerHTML: '', querySelectorAll: () => [] };
  const button = id => ({ classList: { toggle: (_name, on) => { hidden[id] = on; } } });
  const fields = { lsstTableBody: queue, btnLsstExportCsv: button('csv'), btnLsstAtomFeed: button('atom') };
  ctx.document.getElementById = id => fields[id] || null;
  ctx.updateRubinFilters = ctx.selectLsstObject = () => {};
  ctx.apiJson = async url => { calls.push(url); return { total: 9, count: 1, objects: [solarRow] }; };
  Object.assign(lsst, { classFilter: 'Solar System', sort: 'n_alerts', limit: 200, search: 'xx31' });
  await ctx.refreshLsstAlerts({ skipAutoSelect: true });
  assert.deepEqual(calls, ['/api/v1/lsst/solar-system?sort=n_points&limit=200&search=xx31']);
  assert.match(queue.innerHTML, /data-loid="21163611744579928"[\s\S]*Solar System[\s\S]*2001 XX31[\s\S]*2 alerts/);
  assert.doesNotMatch(queue.innerHTML, /%|Flat|New observations|undefined|NaN/);
  assert.deepEqual([lsst.total, hidden.csv, hidden.atom], [9, true, true]);
});

function detailFixture() {
  const { ctx, requests } = fixture();
  const lsst = vm.runInNewContext('state.lsst', ctx), fields = {}, text = {}, drawn = [], called = [];
  ctx.document.getElementById = id => fields[id] ??= { innerHTML: '', style: {}, classList: {
    toggle(name, on) { fields[id][name] = on; }, add(name) { fields[id][name] = true; }, remove(name) { fields[id][name] = false; } } };
  ctx.setText = (id, value) => { text[id] = value; };
  ctx.renderLsstCutout = ctx.clearLsstVisitReview = ctx.resetLsstEpochCutout = ctx.renderRubinOpinion = () => {};
  ctx.renderLsstKnownCatalogs = () => called.push('catalogs');
  ctx.renderLsstLocalTns = () => called.push('tns');
  ctx.renderLsstActiveGraph = () => {};
  ctx.drawRubinPhotometry = (_item, data) => drawn.push(data);
  ctx.apiJson = async url => { called.push(url); throw Error('offline'); };
  const show = async (item, phot) => {
    Object.assign(lsst, { currentItem: item, currentPhot: phot, selectedOid: item.dia_object_id, antaresCache: {} });
    ctx.renderLsstInspector(item, phot);
    await ctx.renderLsstAntaresGraph(item);
  };
  return { ctx, lsst, fields, text, drawn, called, show, requests };
}

test('a Solar System object shows its stored light curve, no score and no catalog of fixed positions', async () => {
  const { ctx, fields, text, drawn, called, show } = detailFixture();
  const item = ctx.solarItem(solarRow);
  await show(item, { mjd: [61300, 61380], band: ['r', 'g'], flux_fluxcal: [100, null], flux_err_fluxcal: [1, 1],
    detected: [true, true], dia_source_id: ['11', '12'], flagged: [false, true] });
  assert.equal(text.lsstVerdictHeadline, 'Solar System · 2001 XX31');
  assert.match(text.lsstVerdictDetail, /does not classify/);
  assert.deepEqual([fields.lsstPredictionSection.hidden, fields.lsstProbCurveSection.hidden, fields.lsstXmatchGrid.hidden], [true, true, true]);
  assert.equal(fields.btnLsstPhotCsv.href, `/api/v1/lsst/solar-system/${asteroid}/photometry.csv`);
  assert.deepEqual(called, []);
  assert.deepEqual([drawn.length, drawn[0].dia_source_id.join()], [1, '11']);
  assert.match(ctx.rubinReportScore(item), /^Solar System/);
});

test('an object with only flagged points is Flat, says why and shows those points', async () => {
  const { fields, text, drawn, called, show } = detailFixture();
  const item = { dia_object_id: oid, top_class: 'Flat', n_valid_obs: 0, n_dia_sources: 2, probabilities: { Flat: .99, Active: .01 } };
  const flagged = { mjd: [61300, 61301], band: ['r', 'r'], flux_fluxcal: [900, 950], flux_err_fluxcal: [3, 3], detected: [true, true], dia_source_id: ['11', '12'] };
  await show(item, { mjd: [], band: [], flux_fluxcal: [], flux_err_fluxcal: [], detected: [], flagged });
  assert.equal(text.lsstVerdictHeadline, 'Flat · no usable measurement');
  assert.match(text.lsstVerdictDetail, /saturated, trailed or off the image \(2\)/);
  assert.equal(drawn[0].dia_source_id.join(), '11,12');
  assert.deepEqual([called.join(), fields.lsstXmatchGrid.hidden], ['catalogs,tns', false]);
});
