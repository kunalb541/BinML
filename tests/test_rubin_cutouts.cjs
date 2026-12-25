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
