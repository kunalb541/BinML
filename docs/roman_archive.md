# Roman commissioning archive

The Roman tab shows 128 sources observed by the Nancy Grace Roman Space Telescope
during commissioning on 29–30 September 2026. The archive covers one field on one
detector, WFI01, in program 1054 (CAR-910 Early GBTDS observations). It is a fixed
sample of catalog photometry. Opening the archive starts no stream, writes no events
and runs no classifier. The sources have no assigned astrophysical classes.

See the [STScI observing notes](https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets/high-cadence-time-series-datasets)
and the [first source catalog at MAST](https://stpubdata.s3.us-east-1.amazonaws.com/roman/public/1054/L4/r0105402002001002001_0001_wfi01_f146_cat.parquet)
(Parquet). The public storage path contains `L4`. The files themselves identify the
product as `l2` and the model as `ImageSourceCatalogModel`.

## What the curves show

| Filter | Exposures | Measurements in sample | First to last midpoint, MJD |
| --- | ---: | ---: | --- |
| F146 | 35 | 4,328 | 61312.832731–61313.056334 |
| F087 | 5 | 597 | 61313.085620–61313.089419 |
| F213 | 5 | 624 | 61313.134334–61313.138133 |

The F146 series spans 5.37 hours. The two shorter sequences follow it, so the
filters sample different times. Each time is halfway between the catalog exposure
start and end. The timestamps carry no explicit time scale or offset. The archive
assumes UTC when computing Modified Julian Dates (MJD) and displaying calendar dates.

**The first F146 exposure warrants caution.** In 109 of 128 sources it is fainter
than the median of that source's subsequent F146 measurements. The median difference
across the sample is +0.112 mag. A shift shared by many sources can resemble a change
in a single star. The archive retains the original fluxes. The cause of the shift is
undetermined.

For PSF flux `f` and its reported uncertainty `s` in nJy, the chart uses
`m_AB = 31.4 − 2.5 log10(f)` and first-order uncertainty `(2.5 / ln 10) × s / f`.
After omitting the first F146 exposure, the median of the per-source scatter
estimates (1.4826 times the median absolute deviation) is 0.0190 mag. The pooled
median formal error for those same measurements is 0.0021 mag. Error bars alone
cannot establish variability.

## Trace a measurement

Select an exposure and open **Catalog** to retrieve its original file, or export
**CSV** for all three filters. The source number is the segmentation label in the
first F146 catalog. Its coordinates are the PSF position in that catalog, in ICRS
degrees. Each exposure assigns its own labels. Use the filename and the exposure's
catalog label together to identify a detection. The native `flagged_spatial_id`
column is zero throughout these catalogs.

In [the snapshot](../broker/web/roman-1054.json), each point contains the
zero-based exposure index, local label, PSF flux and PSF flux uncertainty. The
exposure entry gives the filename, SHA-256 digest, filter and midpoint. For
example, source 397 has label 397 in the first F146 exposure and 12236 in the
[last F213 catalog](https://stpubdata.s3.us-east-1.amazonaws.com/roman/public/1054/L4/r0105402002001007001_0005_wfi01_f213_cat.parquet).

## Selection and verification

The [exporter](../scripts/export_roman_commissioning.py) selects field 1 using the
visit sequence and applies these steps.

1. Require finite input values, positive PSF flux and uncertainty, zero `psf_flags`
   and `warning_flags`, and a nearest neighbor at least 0.6 arcsec away.
   The separate `image_flags` mask is retained in the original files. It is
   nonzero for 5,404 of the 5,549 selected measurements, including every F146
   measurement. The selection makes no cut on that mask.
2. Use the first F146 catalog as the reference. Estimate each exposure's translation
   from nearest pairs within 0.3 arcsec on a local sky plane. After subtracting
   the median offset, keep mutual nearest neighbors within 0.05 arcsec.
3. Require the reference detection, at least 28 F146 measurements in total and at
   least two measurements in each other filter. From 9,839 eligible sources sorted
   by reference label, sample 128 without replacement using NumPy seed 1054.
   These cuts favor isolated sources observed repeatedly in all three filters.

An independent check against the 45 original files reproduced the eligible count
and sample using sparse pairwise distances. All 5,549 points resolved to distinct
file and label pairs. The largest matched separation after alignment was 0.048
arcsec. Reference positions agreed to eight decimal places in degrees, midpoint
MJDs to nine decimal places and both flux columns to 0.001 nJy. These checks
verify the catalog associations and exported values. They cannot rule out blending
or calibration effects.

## Reproduce the snapshot

Run the offline checks from the repository root with `python -m pytest tests/test_roman_archive.py -q`.
For a full comparison, use Python with NumPy, SciPy and PyArrow. The independent
check used Python 3.11.8, NumPy 2.2.6, SciPy 1.16.0 and PyArrow 24.0.0.
The following commands download about 891 MB of public catalogs outside the
checkout, verify their hashes and compare a fresh export with the bundled file.

```sh
cache="$HOME/.cache/binml/roman-1054-wfi01"
python scripts/export_roman_commissioning.py "$cache" --download --output "$cache/rebuilt.json"
cmp "$cache/rebuilt.json" broker/web/roman-1054.json
```

With all 45 catalogs already available locally, omit `--download` to rebuild offline.
A mismatch calls for checking the original products and selection before updating
the published sample.
