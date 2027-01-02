# BinML releases and PyPI publishing

## Match each version to its artifact

| Artifact | Current version | Where to check |
|---|---|---|
| Python distribution and six-class API | `binml==1.0.0` | [pyproject.toml](../pyproject.toml), [binml.__version__](../binml/__init__.py), [CITATION.cff](../CITATION.cff) |
| Bramhaand broker | `2.49.1` | [broker.__version__](../broker/__init__.py) and the shared `roman-binml:v2.49.1` image for web and worker in the [Lightsail manifest](../deploy/lightsail-streaming.yml) |
| Dashboard JavaScript | `5.24.0` | [index.html](../broker/web/index.html) loads `/static/app.js?v=5.24.0` |
| Dashboard CSS | `4.16` | [index.html](../broker/web/index.html) loads `/static/styles.css?v=4.16` |

For a broker release, update the broker version, image tag and [release notes](../CHANGELOG.md). Bump the asset query string when JavaScript changes. Verify that `broker_version` on `/api/v1/health`, `/api/v1/ready`, `/api/v1/status` and `/api/v1/lsst/status` matches `info.version` in `/openapi.json`. The [operations guide](operations_security_scaling.md) covers deployment and rollback.

Documentation-only changes keep the existing versions. Before merging, check
local links and examples, review any shared files against open branches and
run the [repository tests](../CONTRIBUTING.md#running-tests). A documentation
merge alone needs no deployment, tag or package publication.

## Preserve the paper record

For [arXiv:2612.04300](https://arxiv.org/abs/2612.04300), the initial and revised journal submissions are archived at `submitted-ac-2026-08-15` (`08337ed`) and `resubmitted-ac-2026-09-15` (`fd29a01`). Keep those tags, `paper/` including its [results manifest](../paper/results/MANIFEST.json), `binml/weights/` and `pipeline/photometry.py` intact.

The [revision notes](../paper/REVISION.md) on `main` include a later bibliography clarification. Current `main` also packages the broker and later pipelines. The version string alone cannot identify a manuscript snapshot. Before publishing, verify the source commit and inspect the wheel and source distribution against [MANIFEST.in](../MANIFEST.in) and the package lists in `pyproject.toml`, including checkpoint files and web assets.

## Verify the release

[Tests](../.github/workflows/tests.yml) run on pushes and pull requests. Python 3.10 and 3.11 run pytest with the `dev,broker,onnx` extras plus the ONNX exporter. Python 3.11 also runs the dashboard tests and checks the distributions. Python 3.12 and 3.14 run the paper dependency preflight. The separate [paper build](../.github/workflows/paper-build.yml) checks a clean Git archive on matching changes and manual dispatch.

For a local release check with the test dependencies installed, run these commands from a clean checkout. The Node test is an additional dashboard check.

```bash
python -m pytest tests/ -q
node --test tests/test_rubin_cutouts.cjs
python -m build
python -m twine check --strict dist/*
```

[Package tests](../tests/test_package_api.py) pin the six-class API version. [Broker tests](../tests/test_broker.py) check public metadata and documentation pages. [Pipeline tests](../tests/test_v2_pipeline.py) check that the Lightsail image matches the broker version.

## Publish a Python distribution

Configure Trusted Publishing for project `binml` on [TestPyPI](https://test.pypi.org/manage/account/publishing/) and [PyPI](https://pypi.org/manage/account/publishing/). Use owner `kunalb541`, repository `BinML`, workflow `publish-pypi.yml` and matching GitHub environments `testpypi` and `pypi`. The upload jobs use OIDC.

| [Publishing workflow](../.github/workflows/publish-pypi.yml) event | Result |
|---|---|
| Manual `workflow_dispatch` | Uploads to TestPyPI only. The sole target is `testpypi`. |
| GitHub Release `published` | Uploads to PyPI after verification. The tag must exactly equal `v<project.version>`, currently `v1.0.0`. |
| Branch or tag push alone | No upload. |

Both paths require `binml.__version__` to match `pyproject.toml`. A published broker release tagged `v2.49.1` will trigger the workflow and fail the package tag check. The guard checks versions only, so verify the intended source commit separately.

The build job installs NumPy because the version check imports `binml`. It then builds both distributions, runs strict Twine checks, installs the wheel in a virtual environment and runs a classifier prediction and package API tests before upload.
