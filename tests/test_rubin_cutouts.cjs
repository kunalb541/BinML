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
    recent_scan: { cursor: { offset: 67 }, last_page: { fetch_errors: 1 }, scanned: 73, scored: 3 },
    recovery: { queued: 2, failed: 5, next_due_utc: '2000-01-01T00:00:00Z', locus_id: 'secret' },
  } });
  assert.match(fields.lsstHealthRecent.textContent, /offset 67.*73 checked.*3 scored.*will retry/);
  assert.match(fields.lsstHealthRecovery.textContent, /2 queued.*5 failed attempts.*Ready to retry/);
  assert.doesNotMatch(fields.lsstHealthRecovery.textContent, /secret/);
  assert.match(fields.lsstHealthAudit.textContent, /Waiting for a page/);
  ctx.renderLsstStreamHealth({ backfill_audit: {
    recent_scan: { completed_utc: '2026-12-25T13:55:00Z' }, recovery: { queued: 0, scored: 2 },
  } });
  assert.match(fields.lsstHealthRecent.textContent, /Last completed .*13:55:00 UTC/);
  assert.match(fields.lsstHealthRecovery.textContent, /0 queued.*2 scored/);
  assert.doesNotMatch(fields.lsstHealthRecovery.textContent, /Ready to retry/);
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
