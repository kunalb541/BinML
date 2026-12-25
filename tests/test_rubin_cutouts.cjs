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

test('stream health limits public details to freshness and coverage', () => {
  const html = readFileSync(require.resolve('../broker/web/index.html'), 'utf8');
  const drawer = html.match(/<details id="lsstStreamHealth"[^>]*>([\s\S]*?)<\/details>/)[1];
  assert.match(drawer, /Rubin light curves/);
  assert.match(drawer, /TNS catalog coverage/);
  assert.doesNotMatch(drawer, /queue|retries|backfill|cycle|scoring|history checks|<table/i);
  const { ctx } = fixture();
  const fields = {};
  ctx.document.getElementById = id => (fields[id] ??= {});
  ctx.renderLsstStreamHealth({
    last_poll_utc: '2020-01-02T01:30:20+05:30', total_objects: 90,
    enrichment: { with_photometry: 75, pending: 9, fallback: 10 },
    mjd_slice_cursor: { done: false, offset: 456 },
    last_sync_cycle: { elapsed_seconds: 27.9, errors: 4, fink_tags: { last_http_status: 503 } },
    history_audit: { review: 18 }, catalog_retries: { queued: { SIMBAD: 3, VSX: 5 } },
  });
  assert.deepEqual(Object.keys(fields).sort(), ['lsstHealthCoverage', 'lsstHealthTime', 'lsstHealthTns']);
  for (const id of Object.keys(fields)) assert.ok(drawer.includes(`id="${id}"`));
  assert.equal(fields.lsstHealthTime.textContent, 'Checked 2020-01-01 20:00 UTC');
  assert.equal(fields.lsstHealthCoverage.textContent, '75 of 90 objects · Historical coverage is partial');
  assert.equal(fields.lsstHealthTns.textContent, 'Unavailable');
});

test('stream health clears stale values and distinguishes missing data from zero', () => {
  const { ctx, fields } = lookupFixture();
  const today = new Date().toISOString().slice(0, 10);
  ctx.renderLsstStreamHealth({ last_poll_utc: today + 'T15:40:04Z', total_objects: 1,
    enrichment: { with_photometry: 1 }, tns_catalog: tnsCatalog });
  assert.equal(fields.lsstHealthTime.textContent, 'Checked 15:40 UTC');
  assert.equal(fields.lsstHealthCoverage.textContent, '1 object');
  ctx.renderLsstStreamHealth({ total_objects: 10, enrichment: { with_photometry: 0 } });
  assert.equal(fields.lsstHealthCoverage.textContent, '0 of 10 objects');
  assert.equal(fields.lsstHealthTns.textContent, 'Unavailable');
  for (const value of [undefined, null, -1, 2.5, '5']) {
    ctx.renderLsstStreamHealth({ last_poll_utc: 'invalid', enrichment: { with_photometry: value } });
    assert.equal(fields.lsstHealthTime.textContent, 'Check time unavailable');
    assert.equal(fields.lsstHealthCoverage.textContent, 'Unavailable');
  }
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

test('TNS coverage stops at the first gap while the earlier detections list stays independent', () => {
  const { ctx, fields } = lookupFixture();
  function render(catalog) {
    ctx.renderLsstStreamHealth({ tns_catalog: catalog });
    ctx.renderLsstTnsReview(catalog);
    return fields.lsstHealthTns.textContent;
  }
  const through = 'Through 2026-12-25 00:30 UTC';
  assert.equal(render(tnsCatalog), through);
  for (const n of [1, 2]) {
    assert.equal(render({ ...tnsCatalog, state: 'delayed', missing_hours: n, last_applied_utc: '2026-12-25T06:00:00Z' }),
      through + (n === 1 ? ' · 1 missing hour' : ' · 2 missing hours'));
  }
  assert.match(fields.lsstTnsHint.textContent, /Update delayed/);
  assert.equal(render({ ...tnsCatalog, state: 'delayed', missing_hours: 0 }), through + ' · Update delayed');
  assert.equal(render({ ...tnsCatalog, through_utc: null }), 'Unavailable');
  assert.equal(render({ ...tnsCatalog, earlier: 0, broker_earlier: 0, candidates: [] }), through);
  assert.equal(fields.lsstTnsCount.textContent, 'No candidates');
  for (const [state, status] of [['updating', 'Updating'], ['disabled', 'Disabled'], ['unavailable', 'Unavailable'], [null, 'Unavailable']]) {
    assert.equal(render(state && { state }), status);
    assert.equal(fields.lsstTnsCount.textContent, status);
    assert.equal(fields.lsstTnsList.innerHTML, '');
  }
});

test('the earlier detections drawer lists only unambiguous positions with valid timing and opens the exact ID', async () => {
  const { ctx, fields } = lookupFixture();
  const candidates = [
    { ...tnsMatch, name: '2026invalid', ambiguous: true, candidate_count: 2 },
    { ...tnsMatch, name: '2026invalid', dia_object_id: Number(oid) },
    { ...tnsMatch, name: '2026invalid', days_before_report: -2.25 },
    { ...tnsMatch, name: '2026invalid', time_received: null },
    { ...tnsMatch, broker_before_report: false },
    { ...tnsMatch, name: '2026next', dia_object_id: sibling, broker_before_report: true },
  ];
  ctx.renderLsstTnsReview({ ...tnsCatalog, candidates });
  const list = fields.lsstTnsList;
  assert.equal(fields.lsstTnsCount.textContent, 'Latest 2 of 8');
  assert.match(list.innerHTML, /AT 2026aiha.*0\.123″.*2\.25 d before TNS receipt.*Observation timing only/s);
  assert.match(list.innerHTML, /AT 2026next.*Recorded locally before receipt.*Reported by Team A · Source group Survey B/s);
  assert.doesNotMatch(list.innerHTML, /2026invalid|discovery|classified/i);
  assert.ok(list.innerHTML.includes(`data-review-oid="${sibling}"`));
  let selected;
  ctx.selectLsstObject = id => { selected = id; };
  await list.click({ target: { closest: () => ({ dataset: { reviewOid: sibling } }) } });
  assert.equal(selected, sibling);
});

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
  assert.equal(chart.xaxis.title.text, 'MJD (TAI)');
  assert.equal(traces[0].x[0], 60001);
  assert.match(fields.lsstProbTimeline.innerHTML, /Replay ≥50%.*TNS via ANTARES.*TNS record updated/s);
  assert.doesNotMatch(fields.lsstProbTimeline.innerHTML + fields.lsstProbCurveMeta.textContent +
    JSON.stringify(chart.annotations), /confirmed|typed|first call|lead/i);
  replay.points[0].utc = '2023-02-25T23:59:23Z';
  Object.assign(replay.tns_report, { added_mjd: 60001.5, added_utc: '2023-02-26T11:59:23Z',
    lastmodified_mjd: 60002.5, lastmodified_utc: '2023-02-27T11:59:23Z' });
  await ctx.renderLsstProbCurve({ dia_object_id: oid });
  assert.equal(traces[0].x[0], replay.points[0].utc);
  assert.equal(chart.xaxis.type, 'date');
  assert.equal(chart.shapes[1].x0, replay.tns_report.added_utc);
  assert.equal(chart.shapes[2].x0, replay.tns_report.lastmodified_utc);
  assert.match(fields.lsstProbCurveMeta.textContent, /TNS receipt via ANTARES/);
  replay.tns_report = null;
  await ctx.renderLsstProbCurve({ dia_object_id: oid });
  assert.doesNotMatch(fields.lsstProbTimeline.innerHTML, /not yet reported|no TNS|AT example/i);
});

test('the public Rubin queue omits the scoring backlog across status refreshes', async () => {
  const html = readFileSync(require.resolve('../broker/web/index.html'), 'utf8');
  assert.doesNotMatch(html, /lsstEnrichment|Unresolved at scoring|scored with v9\.1/);
  const { ctx } = fixture();
  const fields = { lsstHeaderSync: {}, lsstEnrichment: {} };
  ctx.document.getElementById = id => fields[id] || null;
  ctx.apiJson = async () => ({ online: true, alerts: {
    total_objects: 41669, last_poll_utc: '2026-12-25T15:40:04Z',
    enrichment: { v91_current: 9095, fallback: 2861, pending: 12036, waiting_for_data: 17677 },
    last_sync_cycle: { stage_b: { catalog_unavailable: { SIMBAD: 20, VSX: 12 } } },
  } });
  await ctx.refreshLsstStatus();
  await ctx.refreshLsstStatus();
  assert.equal(fields.lsstEnrichment.textContent, undefined);
  assert.match(fields.lsstHeaderSync.textContent, /live · (?:2026-12-25 )?15:40 UTC/);
});
