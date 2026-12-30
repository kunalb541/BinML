# Contributing to BinML

This repository hosts the BinML light-curve classifiers and [Bramhaand](https://www.bramhaand.com/), which serves live Rubin alerts, a [Roman commissioning archive](docs/roman_archive.md) and a separate synthetic Roman replay. The [documentation index](docs/README.md) maps each data source to its guide. Contributions can cover survey loaders, documentation, tests, models and the broker.

By participating you agree that your contributions will be released under the project's
[MIT License](LICENSE). Please be respectful and constructive in all discussions.

## Repository layout

- **`binml/`** — the installable 6-class inference API (`1.0.0`, frozen for [arXiv:2612.04300](https://arxiv.org/abs/2612.04300)). Install from a checkout or Git URL. Exposes `classifier.py`, `preprocess.py`, `onnx_export.py`, and `cli.py`, bundles the trained weights, and imports the shared network definition from `pipeline/model.py`. The earlier 3-class API lives under **`binml/legacy/`**.
- **`broker/`** runs the [Bramhaand dashboard and API](docs/broker.md), SQLite storage, ONNX scoring and an independent ingestion worker. See the [release guide](docs/releasing.md) for version checks. When changing the Rubin dashboard, run `node --test tests/test_rubin_cutouts.cjs` alongside the Python tests.
- **`pipeline/`**, **`pipeline/v2/`** and **`pipeline/lsst/`** contain the original research pipeline, the ten-class Roman v2.2 pipeline and the Rubin models.
- **`deploy/`** & **`scripts/`** — 2-stage Auto-ONNX Dockerfile, Nginx/Caddy configs, AWS Lightsail/Spot launchers, local SSD trainer (`scripts/train_v2_local_ssd.py`), and shard verification scripts.
- **`validation/`** & **`paper/`** — frozen manuscript artifacts and fail-closed paper build. **Keep `paper/`, `validation/` and `binml/weights/` unchanged** while `ASCOM-D-26-00349` is under review!

Supporting directories: `docs/`, `paper/`, `examples/`, `tests/`, `data/`, `results/`.

As a rule of thumb: if a change affects how a user runs `binml.Classifier` or the `binml`
CLI, it goes in `binml/`. If it affects how models are simulated, trained, or evaluated at
scale, it goes in `pipeline/`.

## Development setup

Maintainers who already share a checkout should follow the
[worktree and handoff guide](docs/agent_handoff.md) before starting a second task.
The setup below is for a fresh checkout.

BinML CI tests Python **3.10** and **3.11** (full suite) plus **3.12** and **3.14** (preflight). We recommend a fresh virtual environment.

```bash
git clone https://github.com/kunalb541/BinML.git
cd BinML
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev,broker,onnx]"
python -m pip install "onnx>=1.16,<2"   # exporter used by CI
```

The `[all]` extra pulls in `matplotlib`, `h5py`, `scipy`, `scikit-learn`, and
`VBBinaryLensing` (used by simulation, validation, plotting, and evaluation).
For a minimal inference-only environment, `pip install -e .` installs just `torch` and
`numpy`.

## Running tests

The test suite lives in `tests/` and runs with `pytest`:

```bash
python -m pytest tests/ -q
node --test tests/test_rubin_cutouts.cjs
```

The second command exercises the dashboard. The full paper rebuild needs a TeX installation. The network-dependent RMDC26 notebook runs only with `BINML_NETWORK_TESTS=1` and the Roman data dependencies.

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

For sensitive reports follow the [security policy](SECURITY.md). Use the
[issue tracker](https://github.com/kunalb541/BinML/issues) for ordinary bugs. Include the following details.

- What you expected to happen and what actually happened.
- A minimal, self-contained example that reproduces the problem (ideally a short snippet
  using `binml.Classifier` or a small input file).
- Your environment: OS, Python version, and `torch` / `numpy` / `binml` versions.

For feature requests, describe the use case and, where relevant, which part of the project
(`binml/` inference vs. `pipeline/` research) it would touch.

## Pull requests

1. Fork the repository and create a branch from `main`. Keep the archived paper and weights unchanged.
2. Make your change, keeping it scoped to a single concern.
3. Add or update tests and documentation as needed.
4. Run the Python suite and the dashboard tests for web changes. Record failures and skipped checks.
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
