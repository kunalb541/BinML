# Reading Bramhaand from another application

Use [the public API](https://www.bramhaand.com/docs) and its
[OpenAPI schema](https://www.bramhaand.com/openapi.json) to check parameters and
response types. The dashboard and broker have separate [versions](../docs/releasing.md).

## Select a data source

| Source | Entry point | Identifiers |
| --- | --- | --- |
| Rubin archive with live updates | `GET /api/v1/lsst/alerts?dashboard=true&limit=1` | `dia_object_id` for a source and `dia_source_id` for a detection. Preserve decimal strings. |
| Roman commissioning measurements | [Roman tab](https://www.bramhaand.com/?view=roman) | Use the share link or CSV from the [archive viewer](../docs/roman_archive.md). A star number is specific to this field selection. |
| Roman broker replay | `GET /api/v1/alerts?limit=1` | `oid` belongs to the replay. In the current deployment those events are synthetic. |

## Read a Rubin object

The example uses the standard Python library. It reads one list entry without
requesting a refresh, recalculation or cross-match. The `dashboard` flag requests
the public display class. Use `top_class` and `top_prob` separately if you need
the stored model result.

```python
import json
from urllib.parse import urlencode
from urllib.request import urlopen

base = "https://www.bramhaand.com"
query = urlencode({"dashboard": "true", "limit": 1, "sort": "n_alerts"})
with urlopen(f"{base}/api/v1/lsst/alerts?{query}", timeout=20) as response:
    page = json.load(response)
for row in page["alerts"]:
    oid = str(row["dia_object_id"])
    print(row["display_class"], row["n_dia_sources"])
    print(base + "/?" + urlencode({"oid": oid}))
```

The `n_alerts` sort counts reported detections, excluding forced measurements.
The `n_obs` sort uses the base model sequence, which holds up to 384 individual
measurements. The plotted light curve can contain more points. See the
[dashboard guide](../docs/broker.md) for model inputs and signed flux.

## Retrieve follow-up data

Append the suffix to `/api/v1/lsst/alerts/{dia_object_id}`.

| Suffix | Use |
| --- | --- |
| `/lightcurve` | Read stored photometry. |
| `/antares-lightcurve` | Check `source` for ANTARES or converted local history. |
| `/photometry.csv` | Export signed flux and uncertainty. Preserve the MJD time scale. |
| `/cutout?kind=difference&dia_source_id=…` | Request the image for an exact detection. Check the returned source ID before displaying it. |
| `/prob-curve?progressive=true&defer_timeline=true` | Set `defer_timeline=true` only on page zero. For every non-null `next_page` send `page`, `revision` and `progressive=true`. Order points by `epoch` and verify coverage against `total_epochs`. Restart on HTTP 409. |

## Check freshness

Read [Rubin status](https://www.bramhaand.com/api/v1/lsst/status) and compare
`alerts.last_sync_cycle.finished_utc` and errors over time. The `online` field
describes the scorer. [Readiness](https://www.bramhaand.com/api/v1/ready)
covers the web service and Roman database. A healthy response cannot establish
that a particular alert, image or replay is complete.
