# Contributing to BinML

Thanks for your interest in BinML — a six-class deep-learning classifier for gravitational
microlensing and variable-star light curves, built for Nancy Grace Roman Space Telescope-like
cadence. Contributions of all kinds are welcome: bug reports, new survey
loaders, documentation fixes, tests, and improvements to the model or research pipeline.

By participating you agree that your contributions will be released under the project's
[MIT License](LICENSE). Please be respectful and constructive in all discussions.

## Repository layout

BinML is two things in one repository. Knowing which part your change belongs in makes
review much faster.

- **`binml/`** — the installable 6-class inference API (`1.0.0`, frozen for [arXiv:2612.04300](https://arxiv.org/abs/2612.04300)). Install from a checkout or Git URL (or PyPI once published). Exposes `classifier.py`, `preprocess.py`, `onnx_export.py`, and `cli.py`, bundles the trained weights, and imports the shared network definition from `pipeline/model.py`. The earlier 3-class API lives under **`binml/legacy/`**.
- **`broker/`** (`v1.5.0`, branch `feat/roman-broker`) — the live Roman Galactic Bulge alert broker, SQLite WAL store, ONNX engine, GLS periodogram, and Observatory Web UI.
- **`pipeline/`** & **`pipeline/v2/`** — the v1 research pipeline (`pipeline/`) and the next-generation 10-class `BinMLv6` pipeline (`pipeline/v2/`, `v2.1.0-dev`).
- **`deploy/`** & **`scripts/`** — 2-stage Auto-ONNX Dockerfile, Nginx/Caddy configs, AWS Lightsail/Spot launchers, local SSD trainer (`scripts/train_v2_local_ssd.py`), and shard verification scripts.
- **`validation/`** & **`paper/`** — frozen manuscript artifacts and fail-closed paper build. **Do not modify `paper/` or `binml/weights/`** while `ASCOM-D-26-00349` is under review!

Supporting directories: `docs/`, `paper/`, `examples/`, `tests/`, `data/`, `results/`.

As a rule of thumb: if a change affects how a user runs `binml.Classifier` or the `binml`
CLI, it goes in `binml/`. If it affects how models are simulated, trained, or evaluated at
scale, it goes in `pipeline/`.

## Development setup

BinML CI tests Python **3.10** and **3.11** (full suite) plus **3.12** and **3.14** (preflight). We recommend a fresh virtual environment.

```bash
git clone https://github.com/kunalb541/BinML.git
cd BinML
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,broker,onnx]"   # full test, broker, ONNX & packaging suite
```

The `[all]` extra pulls in `matplotlib`, `h5py`, `scipy`, `scikit-learn`, and
`VBBinaryLensing` (used by simulation, validation, plotting, and evaluation).
For a minimal inference-only environment, `pip install -e .` installs just `torch` and
`numpy`.

## Running tests

The test suite lives in `tests/` and runs with `pytest`:

```bash
python -m pytest tests/ -q
```

The suite covers the public API and CLI, numerical/input invariants, artifact integrity,
deterministic reducers, and clean-build behaviour. Some clean-archive integration tests are marked
`slow`. Please make sure the suite passes before opening a pull request, and add a test when you
fix a bug or add a feature. Continuous integration runs the package, broker, and ONNX tests on Python 3.10 and
3.11, exercises the paper dependency preflight on 3.12 and 3.14, and builds/checks the
wheel and source distribution (`twine check --strict`) on Python 3.11.

## Code style

- Follow [PEP 8](https://peps.python.org/pep-0008/) and match the style of the surrounding
  code.
- Use type hints on public functions and add a short docstring describing arguments and
  return values.
- Keep `binml/` free of heavy or optional dependencies; import them lazily inside the
  functions that need them if a feature genuinely requires one.
- Prefer clear, self-explanatory names over comments, and keep comments focused on *why*
  rather than *what*.
- Keep pull requests focused: one logical change per PR is easier to review.

## Reporting issues

Please open issues at https://github.com/kunalb541/BinML/issues. A good bug report
includes:

- What you expected to happen and what actually happened.
- A minimal, self-contained example that reproduces the problem (ideally a short snippet
  using `binml.Classifier` or a small input file).
- Your environment: OS, Python version, and `torch` / `numpy` / `binml` versions.

For feature requests, describe the use case and, where relevant, which part of the project
(`binml/` inference vs. `pipeline/` research) it would touch.

## Pull requests

1. Fork the repository and create a branch from `feat/roman-broker` for broker/v2 work (keep `main` untouched while `ASCOM-D-26-00349` is under review).
2. Make your change, keeping it scoped to a single concern.
3. Add or update tests and documentation as needed.
4. Run `python -m pytest tests/ -q` and confirm it passes.
5. Open a pull request with a clear description of the change and its motivation. Link any
   related issue.

Maintainers may request changes during review; this is a normal part of the process and
not a reflection on your work. Small, well-tested PRs are merged fastest.

## Adding a survey format

The current 6-class API accepts arrays directly, or a dictionary mapping F146/F087/F213 to
`(time, magnitude)` arrays. Its CLI accepts a generic CSV or whitespace file for F146. The OGLE,
MOA, and generic loader helpers belong to the historical 3-class API at
`binml/legacy/surveys.py`; do not present them as current `binml` exports.

If a new format belongs in the current API, add an explicit loader module, document its passband
and time/magnitude conventions, and add tests for malformed rows, missing values, and an end-to-end
classification. Network downloads must remain explicit. Note that the current 6-class model does
not consume per-epoch magnitude uncertainties even if a source format supplies them.

## Questions

If anything is unclear, open an issue and ask — we are happy to help. Thank you for
helping improve BinML.
