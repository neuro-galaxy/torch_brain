# AGENTS.md

Instructions for coding agents working on `torch_brain`. Keep changes minimal, verified, and aligned with existing conventions.

## Verification Commands

Run the checks relevant to your change before finishing:

```bash
# Tests & doctests
pytest
pytest tests/data/test_arraydict.py
pytest --doctest-modules torch_brain/ --ignore=torch_brain/pipeline/brainsets-pipelines/

# Linting & formatting (enforced by CI)
ruff check .
ruff format --check .

# Type checking (scoped to torch_brain/data and tests/data in pyproject.toml)
ty check

# Brainsets CLI & plugin checks
brainsets check --registry
brainsets check torch_brain

# Performance benchmarks (run when changing torch_brain/data or torch_brain/utils)
python scripts/benchmarks/benchmark.py --suite all
python scripts/benchmarks/compare.py main HEAD --suite data
```

## Package Map

- `torch_brain/data/` — Time-based data containers (`Data`, `ArrayDict`, `Interval`, `IrregularTimeSeries`, `RegularTimeSeries`), lazy HDF5 I/O, serialization. **No `torch` imports.**
- `torch_brain/datasets/` — Time-slice-indexed `Dataset`, `DatasetIndex`, `NestedDataset`, mixins, and built-in dataset loaders.
- `torch_brain/samplers/` — Time-window samplers (`TrialSampler`, `RandomFixedWindowSampler`, `SequentialFixedWindowSampler`, distributed samplers).
- `torch_brain/batching/` — Variable-length collation (`collate`, `pad`, `chain`, `track_mask`, `track_batch`).
- `torch_brain/transforms/` — Data/sample transforms (`Compose`, `BinSpikes`, `RandomCrop`, `UnitDropout`, etc.).
- `torch_brain/nn/` & `torch_brain/models/` — PyTorch layers and models (e.g., `POYO`).
- `torch_brain/pipeline/` — `BrainsetPipeline`, runner, `brainsets` CLI (`_cli/`), built-in pipelines (`brainsets-pipelines/`), community plugin registry (`plugins.toml`). **No `torch` imports.**
- `torch_brain/utils/` — Signal processing, binning, splitting, BIDS/MNE/DANDI/OpenNeuro/S3 helpers.
- `torch_brain/.agents/skills/` — User-facing Agent Skills shipped in the wheel (`brainsets skill`).

**Deprecated v0.2 shims (do not import from or extend):**
`torch_brain/dataset/`, `torch_brain/data/collate.py`, `torch_brain/data/dataset.py`, `torch_brain/data/sampler.py`.

## Hard Invariants

- **Optional `torch`:** `torch_brain.data`, `torch_brain.pipeline`, and the `brainsets` CLI must remain importable without `torch` installed (enforced by `tests/test_optional_torch.py`).
- **v0.2 namespace:** `temporaldata` and `brainsets` were merged into `torch_brain`. Never introduce top-level `import temporaldata` or `import brainsets`.
- **Lazy HDF5 slicing:** Do not eagerly materialize full arrays during `Data.slice()` or attribute inspection. Run `scripts/benchmarks/compare.py` on `data/` or `utils/` changes.
- **`pip`-first install:** User-facing install instructions and library code must work with plain `pip install torch_brain` (do not require `uv`, `conda`, or `poetry` for installing the package; `uv` is used internally by `brainsets prepare` for pipeline env isolation).
- **Public API docs:** New public modules or symbols must update `__all__`, `__api_ref__` (and `docs/source/api_reference.py` for new modules), and include Google-style docstrings with `:math:` tensor shapes and a `Shape legend:` where applicable.
- **Device & dtype neutrality:** Respect input `device` and `dtype`; never hardcode CUDA. Prefer duck typing over strict class checks.

## Workflows & Boundaries

- **Contributing & style:** See `CONTRIBUTING.md` (including the AI-assisted contributions policy).
- **PR titles & commit messages:** Follow Conventional Commits (`feat`, `fix`, `cleanup`, `refactor`, `docs`, `tests`, `chore`) — PR titles become squash-merge commits and feed release notes (`howto/MAINTAIN.md`).
- **Releases:** Follow `RELEASE.md`.
- **Built-in pipelines & plugins:** See `docs/source/guides/pipeline/create_pipeline.rst` and `docs/source/guides/pipeline/plugins.rst`.
- **Ask / open an issue first** before making large architectural refactors or adding new runtime dependencies to `pyproject.toml`.
- **Do not edit** `GOVERNANCE.md`, `RELEASE.md`, or `.github/workflows/` unless the task explicitly requires it (e.g., adding a smoke test entry to `pipeline_testing.yml` for a new built-in pipeline).
- **Keep PRs focused:** Include unit tests for new features and regression tests for bug fixes; avoid unrelated cleanups.
