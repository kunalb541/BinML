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

test('stream health distinguishes a provider pause from a successful empty result', () => {
  const { ctx } = fixture();
  const fields = {};
  ctx.document.getElementById = id => (fields[id] ??= {});
  const render = fink_tags => {
    ctx.renderLsstStreamHealth({ last_sync_cycle: { fink_tags } });
    return fields.lsstHealthFink.textContent;
  };
  assert.match(render(), /Waiting for a tag request/);
  const paused = render({ state: 'cooldown', attempted: 1, succeeded: 0, failed: 1, deferred: 5,
    reason: 'unavailable', last_http_status: 502, error: 'raw upstream error',
    retry_at_utc: '2026-12-25T12:01:00Z', last_success_utc: '2026-12-25T11:55:00Z' });
  assert.match(paused, /Paused.*1 failed.*5 deferred.*HTTP 502.*Retry after .*12:01:00 UTC.*Last success .*11:55:00 UTC/);
  assert.doesNotMatch(paused, /raw upstream error|empty/);
  const recovered = render({ attempted: 6, succeeded: 6, empty: 2 });
  assert.match(recovered, /6 of 6 requests succeeded.*2 empty/);
  assert.doesNotMatch(recovered, /Paused|failed|Retry after/);
});

test('recent scans, retries and older pages have independent progress', () => {
  const { ctx } = fixture();
  const fields = {};
  ctx.document.getElementById = id => (fields[id] ??= {});
  ctx.renderLsstStreamHealth({ backfill_audit: {
    recent_scan: { cursor: { offset: 67 }, last_page: { fetch_errors: 1 }, scanned: 73, scored: 3, extra_objects: 2 },
    recovery: { queued: 2, failed: 5, next_due_utc: '2000-01-01T00:00:00Z', locus_id: 'secret' },
  } });
  assert.match(fields.lsstHealthRecent.textContent, /offset 67.*73 checked.*3 loci scored.*2 additional Rubin objects.*will retry/);
  assert.match(fields.lsstHealthRecovery.textContent, /2 queued.*5 failed attempts.*Retry due/);
  assert.doesNotMatch(fields.lsstHealthRecovery.textContent, /secret|0 scored/);
  assert.match(fields.lsstHealthAudit.textContent, /Waiting for a page/);
  ctx.renderLsstStreamHealth({ backfill_audit: {
    recent_scan: { completed_utc: '2026-12-25T13:55:00Z' }, recovery: { queued: 0, scored: 2 },
  } });
  assert.match(fields.lsstHealthRecent.textContent, /Last completed .*13:55:00 UTC/);
  assert.match(fields.lsstHealthRecovery.textContent, /0 queued.*2 scored/);
  assert.doesNotMatch(fields.lsstHealthRecovery.textContent, /Retry due/);
});

test('history checks describe the i-band screen, verified subset and remaining work without inferring coverage', () => {
  const { ctx } = fixture();
  const fields = {};
  ctx.document.getElementById = id => (fields[id] ??= {});
  const render = (history_audit, total_objects) => {
    ctx.renderLsstStreamHealth({ history_audit, total_objects });
    return fields.lsstHealthHistory.textContent;
  };
  const summary = render({ screened: 80, eligible: 16, verified: 6, recovered: 2,
    pending: 4, deferred: 3, review: 1, unsupported: 2, checked_utc: '2026-12-25T12:10:00Z' }, 200);
  assert.match(summary, /80 of 200 stored objects screened/);
  assert.match(summary, /16 eligible · ≥10 distinct i-band detection epochs spanning ≥30 days/);
  assert.match(summary, /6 verified \(including 2 recovered\).*object and source IDs on every detection/);
  assert.match(summary, /4 awaiting first check.*3 waiting for provider.*1 awaiting review.*2 without suitable ANTARES history/);
  assert.match(summary, /Last check 2026-12-25 12:10:00 UTC/);
  assert.doesNotMatch(summary, /microlensing|%/i);
  assert.equal(render({ screened: 0, verified: '1', pending: null }), '0 stored objects screened');
  assert.equal(render({ screened: 1, deferred: -1 }, 0), '1 stored object screened');
  assert.match(render({ eligible: 0, verified: 0, recovered: 0 }), /0 verified \(including 0 recovered\)/);
  assert.equal(render(), 'Waiting for a history check');
});

test('catalog status separates SIMBAD polling, VSX direct and archive pauses without exposing provider text', () => {
  const { ctx } = fixture();
  const fields = {};
  ctx.document.getElementById = id => (fields[id] ??= {});
  const render = catalog_jobs => {
    ctx.renderLsstStreamHealth({ last_sync_cycle: { stage_b: { catalog_jobs } } });
    return fields.lsstHealthCatalogJobs.textContent;
  };
  const summary = render({
    SIMBAD: { state: 'pending', operation: 'poll', reason: 'http_503', retry_after_seconds: 120 },
    VSX: { state: 'cached', direct_ready: false, direct_reason: 'http_429', direct_retry_after_seconds: 70,
      archive_reason: 'network', archive_retry_after_seconds: 45, error: 'private' },
  });
  assert.match(summary, /SIMBAD · awaiting results · poll · HTTP 503 · 120 s wait at last check/);
  assert.match(summary, /VSX · using saved archive · direct lookup paused · HTTP 429 · 70 s.*archive · connection error · 45 s/);
  assert.doesNotMatch(summary, /private/);
  assert.equal(render({ SIMBAD: { state: 'failed', operation: 'submit', reason: 'http_502' } }),
    'SIMBAD · request failed · submission · HTTP 502');
  assert.equal(render({ SIMBAD: { state: 'completed', operation: 'private', reason: 'private', retry_after_seconds: -1 },
    VSX: { state: 'cached', direct_ready: false } }),
    'SIMBAD · completed\nVSX · using saved archive · direct lookup paused');
});

test('backfill reports additional Rubin objects separately from scored loci', () => {
  const { ctx } = fixture();
  const fields = {};
  ctx.document.getElementById = id => (fields[id] ??= {});
  const render = extra_objects => {
    ctx.renderLsstStreamHealth({ backfill_audit: { pages: 2, page_limit: 128,
      totals: { scanned: 6, filtered: 1, duplicates: 1, scored: 4, failed: 0, fetch_errors: 0, extra_objects },
      retained_failed_ids: 0,
    } });
    return fields.lsstHealthAudit.textContent;
  };
  assert.match(render(3), /4 loci scored · 3 additional Rubin objects · 0 failed/);
  assert.match(render(1), /1 additional Rubin object ·/);
  for (const absent of [0, null, undefined]) assert.doesNotMatch(render(absent), /additional/);
});

test('catalog progress keeps queue size, cumulative activity and latest changes separate', () => {
  const { ctx } = fixture();
  const fields = {};
  ctx.document.getElementById = id => (fields[id] ??= {});
  ctx.renderLsstStreamHealth({ catalog_retries: {
    tracking_since_utc: '2026-12-25T17:25:00Z', indexing: true, repaired_total: 989,
    by_catalog: {
      GAIA_DR3: { queued: 11, due: 5, added: 4, repaired: 8, net_change: -6, added_last: 1, repaired_last: 2 },
      SIMBAD: { queued: 8, due: 0, added: 12, repaired: 2, net_change: 8, added_last: 2, repaired_last: 0 },
      VSX: { queued: 0, due: 0, added: 0, repaired: 0, net_change: 0, added_last: 0, repaired_last: 0 },
      private_name: { queued: 989 },
    },
    last: { finished_utc: '2026-12-25T17:35:00Z', elapsed_seconds: 3.2, attempted: 1, repaired: 1, failed: 0, stale: 0 },
  } });
  assert.equal(fields.lsstHealthCatalogProgress.hidden, false);
  assert.match(fields.lsstHealthQueue.textContent, /Indexing past alerts · Tracking since 2026-12-25 17:25:00 UTC/);
  const table = fields.lsstHealthCatalogRows.innerHTML.replace(/<[^>]+>/g, ' ').replace(/ +/g, ' ');
  assert.match(table, /Gaia DR3 11 5 4 8 -6 SIMBAD 8 0 12 2 \+8 VSX 0 0 0 0 0/);
  assert.doesNotMatch(table, /private_name|989/);
  assert.equal(fields.lsstHealthCatalogLatest.textContent,
    'Last update, added / repaired · Gaia DR3 1 / 2 · SIMBAD 2 / 0 · VSX 0 / 0');
  assert.match(fields.lsstHealthRetries.textContent, /Last idle run .*17:35:00 UTC.*1 attempted · 1 repaired/);
});

test('partial and legacy catalog status never turn missing checks into zeros', () => {
  const { ctx } = fixture();
  const fields = {};
  ctx.document.getElementById = id => (fields[id] ??= {});
  const queued = { GAIA_DR3: 7, SIMBAD: 8, VSX: 9 };
  ctx.renderLsstStreamHealth({ catalog_retries: { queued, by_catalog: {
    GAIA_DR3: { repaired: 2, net_change: '8', added_last: 0 }, VSX: { queued: 6, due: 2 },
  } } });
  const table = fields.lsstHealthCatalogRows.innerHTML.replace(/<[^>]+>/g, ' ').replace(/ +/g, ' ');
  assert.match(table, /Gaia DR3 7 — — 2 — SIMBAD 8 — — — — VSX 6 2 — — —/);
  assert.equal(fields.lsstHealthCatalogLatest.textContent, 'Last update, added / repaired · Gaia DR3 0 / —');
  ctx.renderLsstStreamHealth({ catalog_retries: { queued, repaired_total: 93 } });
  assert.equal(fields.lsstHealthCatalogProgress.hidden, true);
  assert.match(fields.lsstHealthQueue.textContent, /SIMBAD 8 · VSX 9 · Gaia DR3 7 · 93 repaired overall/);
  ctx.renderLsstStreamHealth({});
  assert.equal(fields.lsstHealthCatalogProgress.hidden, true);
  assert.equal(fields.lsstHealthQueue.textContent, 'Waiting for the queue');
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

test('local TNS status separates observation timing, broker records, unavailable data and empty checks', () => {
  const { ctx, fields } = lookupFixture();
  function render(catalog) {
    ctx.renderLsstStreamHealth({ tns_catalog: catalog });
    ctx.renderLsstTnsReview(catalog);
    return fields.lsstHealthTns.textContent;
  }
  assert.match(render(tnsCatalog), /Ready · Through 2026-12-25 00:30:00 UTC · 600 TNS objects · 514 Rubin objects checked/);
  assert.match(fields.lsstHealthTns.textContent, /16 single positional matches · 2 ambiguous · 8 detected before TNS receipt · 1 recorded locally before receipt/);
  assert.match(render({ ...tnsCatalog, state: 'delayed', missing_hours: 2, last_applied_utc: '2026-12-25T06:00:00Z' }),
    /Update delayed · Through 2026-12-25 00:30:00 UTC · 2 missing hourly updates · Last applied 2026-12-25 06:00:00 UTC/);
  assert.match(fields.lsstTnsHint.textContent, /Update delayed/);
  assert.match(render({ ...tnsCatalog, earlier: 0, broker_earlier: 0, candidates: [] }), /0 detected before TNS receipt/);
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
