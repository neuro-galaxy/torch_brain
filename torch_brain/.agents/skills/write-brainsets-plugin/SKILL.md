---
name: write-brainsets-plugin
description: >-
  Guides creation, validation, and community listing of an external torch_brain
  brainsets plugin package (pyproject.toml entry point, BrainsetPipeline,
  inline dependencies, HDF5 Data output, Dataset subclass, and brainsets check).
  Use when building a brainsets plugin, wrapping a neural dataset into a
  BrainsetPipeline, debugging brainsets check failures, or listing a plugin in
  torch_brain's plugins.toml.
---

# Writing a `torch_brain` Brainsets Plugin

Build an installable Python package that registers pipelines via the
`brainsets.pipelines` entry point so users can run
`brainsets prepare <namespace>:<brainset_id>`.

For full reference prose, see the
[Writing a brainsets plugin](https://torch-brain.readthedocs.io/en/latest/guides/pipeline/plugins.html)
and
[Creating a BrainsetPipeline](https://torch-brain.readthedocs.io/en/latest/guides/pipeline/create_pipeline.html)
guides. For a minimal copyable scaffold and `plugins.toml` snippet, read
[references/plugin_template.md](references/plugin_template.md).

## Required Contract

1. **Entry point (`pyproject.toml`):** Declare exactly one entry point in
   `[project.entry-points."brainsets.pipelines"]`. The key is the plugin's
   namespace (`^[a-z0-9_]+$`, never `torch_brain`); the value is an importable
   package containing one `<brainset_id>/pipeline.py` directory per brainset.
2. **Ship pipeline folders as package data:** Include `*/pipeline.py` (and any
   supporting files) in `[tool.setuptools.package-data]` (or equivalent for your
   build backend). Folders starting with `.` or `_` are ignored.
3. **Declare a `torch_brain` version range** in `[project].dependencies` (e.g.
   `torch_brain>=0.2.1,<0.3`) and import only public APIs (`torch_brain.data`,
   `torch_brain.datasets`, `torch_brain.pipeline.BrainsetPipeline`, public
   helpers in `torch_brain.utils`). Avoid `_`-prefixed internals.
4. **Pipeline class:** Each `<brainset_id>/pipeline.py` defines
   `class Pipeline(BrainsetPipeline)` with:
   - `brainset_id = "<brainset_id>"` matching the folder name.
   - `get_manifest(cls, raw_dir: Path, args) -> pd.DataFrame` indexed by a
     unique asset ID.
   - `download(self, manifest_item)` and `process(self, download_output)`.
   - Idempotent skipping of already-downloaded/processed files unless
     `--redownload` / `--reprocess` is passed.
5. **Inline metadata (`# /// brainset-pipeline`):** Optional top-of-file block
   may only declare `python-version` (a single version, e.g. `"3.11"`) and
   `dependencies`. **Do not** list `torch_brain` or the plugin package itself—
   the CLI injects the user's installed versions automatically.
6. **Output HDF5 schema:** `process()` writes `<recording_id>.h5` into
   `self.processed_dir` via `Data.to_hdf5()`, with at least `brainset`
   (`BrainsetDescription`), `subject` (`SubjectDescription`), `session`
   (`SessionDescription`), and `domain` (`Interval`).
7. **Split names:** If your plugin ships `torch_brain.datasets.Dataset`
   subclasses that expose splits, use `"train"`, `"valid"`, and `"test"` so
   they compose in `NestedDataset`. (Shipping a `Dataset` class reading
   `<root>/<brainset_id>/` is recommended, not required.)

## Critical Gotchas

- **The `torch` isolation trap:** `torch_brain.datasets.Dataset` imports
  `torch`, whereas `torch_brain` does *not* require `torch` as a core
  dependency. If your plugin's top-level `__init__.py` eagerly imports your
  `Dataset` class *and* your `pipeline.py` imports anything from your plugin
  package, `brainsets prepare` will fail with `ModuleNotFoundError: torch` in
  its isolated `uv` environment—even though `--use-active-env` succeeds.
  **Fix:** Keep `pipeline.py` self-contained (or import only from a torch-free
  helper submodule without triggering eager `Dataset` imports in `__init__.py`,
  e.g. via lazy `__getattr__` in `__init__.py`), and always test at least once
  *without* `--use-active-env`.
- **No legacy package names:** Never import `temporaldata` or `brainsets`;
  both were merged into `torch_brain` in v0.2.
- **Namespace vs. output directory:** CLI names are `<namespace>:<brainset_id>`,
  but processed output goes to `<processed_dir>/<brainset_id>/` (guarded by a
  `.brainsets_source` marker). Pick a unique `brainset_id` such as
  `<author>_<topic>_<year>`.

## Verification Loop

Run these checks in order before publishing or opening a registry PR:

```bash
# 1. Editable install in a clean venv
pip install -e .

# 2. Static & contract validation (downloads nothing)
brainsets check <namespace>

# 3. Fast inner loop on one manifest item in active env
brainsets prepare <namespace>:<brainset_id> --single <asset_id> --use-active-env

# 4. Isolated-env verification (catches missing inline deps & torch leaks)
brainsets prepare <namespace>:<brainset_id> --single <asset_id>
```

Inspect the resulting `.h5` file lazily with `Data.from_hdf5(h5py.File(path, "r"))`
and confirm `brainset`, `subject`, `session`, and `domain` are populated and
`data.slice(...)` returns the expected windows.

## Listing in the Community Registry

To list a public plugin in `torch_brain`'s registry:

1. Tag a release (or publish to PyPI).
2. Open a PR to `neuro-galaxy/torch_brain` adding one `[<namespace>]` table to
   `torch_brain/pipeline/plugins.toml` with a pinned `install` spec (tag,
   commit SHA, or `pkg==x.y.z`) and exact `[[<namespace>.brainsets]]` entries.
3. Validate locally with `brainsets check --registry` and fill out the
   community plugin PR template.
