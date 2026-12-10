# Release, Versioning & PyPI Publishing Guide

This guide documents how to maintain clean semantic versioning, preserve the frozen manuscript
reproducibility firewall for **[arXiv:2612.04300](https://arxiv.org/abs/2612.04300)** (*Astronomy
and Computing*, `ASCOM-D-26-00349`), and publish `binml` to **TestPyPI** and **PyPI** (`pip install binml`).

---

## 1. Release Track & Paper Reproducibility Firewall

PyPI package versions are **immutable** (once `binml==1.0.0` is uploaded, it can never be overwritten).
Keep the manuscript release strictly separated from post-v1.0 broker and v2.1 10-class releases:

| PyPI Version | Source Branch / Tag | Contents | Paper Impact |
|---|---|---|---|
| **`binml==1.0.0`** | `main` (frozen manuscript) | 6-class `BinMLv5` API + `binml.pt` + `binml-gapaware.pt` + `pipeline/` | Exact reproducible release for **arXiv:2612.04300** (`ASCOM-D-26-00349`) |
| **`binml==1.5.0`** | `feat/roman-broker` (post-review merge or dedicated release) | Adds `binml-broker` (`broker/` v1.5.0 + ONNX + Observatory UI) & `pipeline.v2` (`2.1.0-dev`) while keeping `binml` 1.0 API 100% backwards-compatible | Zero breaking changes to v1.0 inference API or `binml/weights/*.pt` |
| **`binml==2.0.0`** | `feat/roman-broker` after full `BinMLv6` training & RMDC26 verification | Ships trained 10-class `BinMLv6` checkpoint + calibrated Mahalanobis OOD + Mondrian conformal sets | Major version bump; v1.0 weights remain archived in `binml==1.0.0` |

> **Important while `ASCOM-D-26-00349` is under review:** Do **not** merge `feat/roman-broker` into `main` until peer review concludes. You *can* publish `binml==1.0.0` to PyPI directly from `main` right now so anyone reading arXiv:2612.04300 can run `pip install binml`!

---

## 2. One-Time PyPI Trusted Publishing Setup (5 Minutes, Zero API Tokens)

The package name `binml` is currently **unclaimed** on both **PyPI** and **TestPyPI**, and [`.github/workflows/publish-pypi.yml`](../.github/workflows/publish-pypi.yml) uses PyPI **Trusted Publishing (OIDC)** so no static secret token ever needs to be stored:

> **Note for `binml==1.0.0` (frozen `main`):** Because `.github/workflows/publish-pypi.yml` lives on `feat/roman-broker` (leaving `main` untouched for peer review), publish `binml==1.0.0` from a clean checkout of `main` using **Option B (local `twine upload`)** below. Use **Option A (automated GitHub Release OIDC)** for `binml>=1.5.0` (which enforces a fail-closed version/tag gate so `feat/roman-broker` can never accidentally overwrite `1.0.0`).
>
> **Pre-`1.5.0` Packaging Prerequisite:** Before publishing `1.5.0` to PyPI, nest `broker/` and `pipeline/v2/` under `binml/` (or publish `binml-broker` as a companion distribution) so `pip install binml` does not claim generic top-level `broker` / `pipeline` module names in users' `site-packages`.

1. Create GitHub repository environments named **`testpypi`** and **`pypi`** under:
   `Settings → Environments` on `kunalb541/BinML`.
2. On **TestPyPI** (`https://test.pypi.org/manage/account/publishing/`) add a **pending publisher**:
   - **PyPI Project Name:** `binml`
   - **Owner:** `kunalb541`
   - **Repository name:** `BinML`
   - **Workflow name:** `publish-pypi.yml`
   - **Environment name:** `testpypi`
3. Repeat on **PyPI** (`https://pypi.org/manage/account/publishing/`) with **Environment name:** `pypi`.

---

## 3. Pre-Release Verification Checklist

Run these locally before tagging any PyPI release:

```bash
# 1. Verify full test suite passes
python3 -m pytest tests/ -m "not slow" -q

# 2. Verify clean sdist + wheel build (currently ~6.7 MB wheel, zero bloat)
rm -rf dist/ build/
python3 -m build
python3 -m twine check --strict dist/*

# 3. Smoke-test wheel installation in an isolated virtualenv
python3 -m venv /tmp/binml-smoke
/tmp/binml-smoke/bin/pip install dist/*.whl
/tmp/binml-smoke/bin/python -c "import binml; clf = binml.Classifier(); print(binml.__version__, binml.CLASS_NAMES)"
rm -rf /tmp/binml-smoke
```

### Version Bump Files (for `1.5.0` / `2.0.0`)
When preparing a new release version:
1. Update `version` (and `description` for `2.0.0`) in [`pyproject.toml`](../pyproject.toml), `__version__` in [`binml/__init__.py`](../binml/__init__.py), [`broker/__init__.py`](../broker/__init__.py), and [`pipeline/v2/__init__.py`](../pipeline/v2/__init__.py) (and update `tests/test_package_api.py`).
2. Update `version` and `date-released` in [`CITATION.cff`](../CITATION.cff).
3. Add a dated release entry at the top of [`CHANGELOG.md`](../CHANGELOG.md).
4. Update install instructions in [`README.md`](../README.md), [`docs/usage.md`](usage.md), and [`CONTRIBUTING.md`](../CONTRIBUTING.md).

---

## 4. Publishing a Release

### Option A — Automated via GitHub Actions (Recommended)
1. **Dry-run on TestPyPI:** GitHub → **Actions** → **publish to PyPI** → **Run workflow** → `target: testpypi`.
   Verify installation from TestPyPI:
   ```bash
   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ binml
   ```
2. **Publish to Production PyPI:** Create a GitHub Release (e.g., tag `v1.0.0` on `main`, or `v1.5.0` when ready) → GitHub Actions automatically builds, validates with `twine check --strict`, smoke-tests the wheel, and uploads to `https://pypi.org/project/binml/`.

### Option B — Local Manual Upload via Twine (Fallback)
```bash
rm -rf dist/ && python3 -m build && python3 -m twine check --strict dist/*
# TestPyPI first:
python3 -m twine upload --repository testpypi dist/*
# Production PyPI:
python3 -m twine upload dist/*
```
