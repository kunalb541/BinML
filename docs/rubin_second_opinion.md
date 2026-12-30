# Reviewing a Rubin second opinion

The dashboard groups the winning BinML class under Supernova or Microlensing when applicable. Its category score adds the probabilities of the subtypes in that family. The leading subtype remains the BinML best guess. A different family can have a higher sum, in which case the detail view explains the discrepancy. Sorting by class score, filtering on a minimum probability, and the 80% unmatched supernova filter still use the original leading class score. The display change leaves the underlying scores intact.

The optional stage uses a different rule. It compares the sum over eleven transient
classes with the strongest competing nontransient category. If transients win,
it selects a category and subtype within that group. Six of those eleven classes
form the supernova category. The [offline evaluation](../experimental/rubin_dr4/README.md)
reports both groupings. Its stage sets accumulate 95% probability mass after
grouping transients. Their empirical coverage must be measured separately from
the base model’s conformal sets.

The experimental check combines that same sky-prior result with Fink detections and Gaia DR4 evidence. Agreement is **correlated evidence**. It does not confirm a transient, establish a subtype, or imply two independent measurements. Check the date of the latest usable Fink detection before comparing the two. The input histories can differ.

## What changes when enabled

The feature defaults to off. For an isolated preview, set `BINML_LSST_SECOND_OPINION=1` for both the ingestor and the API process at startup. Use a separate preview database and one writer. Enabling just the API exposes waiting states without creating a worker. Unsetting the flag and restarting both disables lookups and hides the opinions. Existing advisory rows can remain in place. The standard deployment leaves this feature disabled and schedules no opinion backfill.

- The additive `lsst_second_opinion` table has one row per object, a model version and private retry and Gaia cache fields. Triggers discard an old answer after a relevant primary change or deletion. A conditional write checks the snapshot used for scoring again at save time. A contended save yields to the primary writer and leaves the object eligible.
- When Gaia DR4 lists the matched source as RR Lyrae or eclipsing binary, that type is the answer. `category_source` is then `gaia_dr4`, the card says "from Gaia DR4", and `category_prob` and `probabilities` stay the model's own. The card shows `category_prob` as "Model score for this type". The model uses Gaia measurements too, so this is not a score without Gaia. The type is a catalog lookup and no confirmation of the primary score. The Gaia types delta Scuti, Cepheid and cataclysmic variable are shown as a note and change nothing: the first two could be checked on only five and six stars, and the third is broader than dwarf novae. A source that Gaia is sure is a quasar is never called "Residual". A dwarf nova without a Gaia match that would lie more than 5 kpc above the plane of the Milky Way is marked as doubtful. The mark never changes the answer.
- Eligible records have a current v9.1 sky result, a usable Rubin ID and position and at least four valid model inputs. One to three inputs remain Flat. The sequence input count, alert count excluding forced points, and number of points plotted can all differ.
- After the primary repairs, a worker uses spare time in batches of up to eight, including older objects. It skips short windows and budgets at most 15 seconds per pass. A query of public coordinates can continue at ESA between passes. The next step uses public Rubin IDs at Fink. The worker validates the responses, excludes glint trails and off-image detections, and needs at least four usable detections. This broker rule is stricter than the offline scorer.
- Missing, delayed or invalid responses cause retries. An empty, successful Gaia cone counts as a valid absence of a counterpart. A network failure never counts as a catalog non-match. The API reads stored opinions without initiating those lookups.

## Read-only API checks

Under `/api/v1/lsst`, inspect `status` for `second_opinion_enabled`. On an eligible `alerts/{dia_object_id}` response, `second_opinion.state` can be `waiting`, `not_possible` with a reason, or `ready` with a category, score, evidence and Fink epoch. The field is absent when disabled or ineligible. Preserve integer identifiers as strings.

Request `alerts?dashboard=true&compact=true&sn_agreement=true` for objects where both results currently indicate a supernova. The same selection works on `alerts.csv` and `feeds/alerts.atom`. It returns HTTP 422 with the alternate prior or feature disabled. Compare the filtered count with the number of eligible objects with ready answers. Absence from this list can mean missing coverage. Agreement alone imposes no minimum score. With `dashboard=true`, lists and CSV distinguish `display_category_prob` from `top_prob` and can include `second_opinion_category` on the sky prior.

## Verification before any rollout

Run the local checks with isolated databases. The worker tests supply recorded shapes and synthetic network failures. They require no archive access.

```sh
python -m pytest -q tests/test_gaia_dr4.py tests/test_rubin_dr4.py tests/test_second_opinion_store.py tests/test_second_opinion_worker.py
node --test tests/test_rubin_cutouts.cjs
```

Check stale input invalidation, lock contention, outages, alternate priors and sparse histories. Measure queue growth, time spent in each poll, archive failure rates, memory and write latency under realistic ingestion load before enabling any live service. Do not start a second ingestion process on a live database.

Review the [offline evaluation](../experimental/rubin_dr4/README.md) separately. The candidate list has many untyped reports, incomplete labels and development overlap. In particular, 97.5% is a fraction among calls with a reference including untyped reports. It cannot estimate supernova precision. A future model change needs an independent evaluation, including rejected transients and eclipsing binaries. The [lens protocol](../experimental/rubin_dr4/lens_protocol.md) concerns a separate proposed experiment.
