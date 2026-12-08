# xarray-ms: xarray MSv4 view over a CASA Measurement Set v2

[ratt-ru/xarray-ms](https://github.com/ratt-ru/xarray-ms) presents an xarray
[Measurement Set v4](https://xradio.readthedocs.io/en/stable/measurement_set/schema.html)
interface over CASA [Measurement Set v2](https://casa.nrao.edu/Memos/229.html)
data. It reads CASA tables with [arcae](https://github.com/ska-sa/arcae), not
python-casacore.

```python
import xarray
datatree = xarray.open_datatree("/data/data.ms", partition_schema=["FIELD_ID"])
```

Each partition becomes a node in the DataTree, holding a correlated Dataset
with dimensions `(time, baseline_id, frequency, polarization)` and its child
datasets (`antenna_xds`, `field_and_source_xds`, `pointing_xds`, ...).

The user-facing behaviour (partitioning, missing baselines, baseline
orientation, time-keyed sub-datasets, irregular grid warnings and data groups)
is documented in [partitioning.rst](doc/source/partitioning.rst) and
[tutorial.rst](doc/source/tutorial.rst). Read those first: keep the code and
the docs in agreement.

## Where things live

All paths are under [`xarray_ms/`](xarray_ms).

- `backend/msv2/entrypoint.py`: the xarray backend entrypoint and the
  `open_dataset`/`open_datatree` arguments.
- `backend/msv2/entrypoint_utils.py`: argument normalisation
  (`data_groups`, `interpolate`, driver kwargs) and the indexed subtables.
- `backend/msv2/partition.py`, `backend/msv2/structure.py`: partitioning the
  MAIN table and each partition's `(time, baseline_id)` row map.
- `backend/msv2/array.py`: lazy backend arrays reading MAIN and subtable
  columns.
- `backend/msv2/subtable_index.py`, `backend/msv2/subtable_grid.py`: selecting
  and gridding the `POINTING`, `SYSCAL` and `WEATHER` subtables.
- `backend/msv2/factories/`: one factory per MSv4 dataset, building its
  variables.
- `backend/msv2/measures_adapters.py`, `backend/msv2/measures_encoders.py`:
  translating MSv2 column measures into MSv4 attributes.
- `casa_types.py`: CASA enumerations and `BaselineOrientation`.
- `errors.py`: exceptions and warnings.
- `testing/simulator.py`: the Measurement Set simulator used by tests.

The module and class docstrings in these files describe their contracts.

## Rules

- **Measures attributes.** Create a variable with only the MSv4 attributes
  that MSv2 can't express (e.g. `coordinate_system`, `origin_object_name`),
  then pass it through a coder from `MSv2CoderFactory` to add `type`, `units`
  and the frame. Never assign `var.attrs = {...}` after decoding: it drops the
  derived attributes, usually the `frame`. `ANTENNA_POSITION` in
  [antenna.py](xarray_ms/backend/msv2/factories/antenna.py) is the reference
  example.
- **Hardcoded measures** are only for columns with no MSv2 measures
  information, e.g. `PHASED_ARRAY_COORDINATE_AXES` (`type: rotation_matrix`)
  and `DATA` (`units: Jy`, via `VisibilityCoder`).
- **Baseline orientation.** Every standard MAIN table column presented on
  `(time, baseline_id)` declares a `BaselineOrientation`, in
  `MSV4_to_MSV2_COLUMN_SCHEMAS` or `SECONDARY_COLUMN_ORIENTATIONS` in
  [correlated.py](xarray_ms/backend/msv2/factories/correlated.py). Don't infer
  it from dtype or shape.
  Writes apply the same transform in `MainMSv2Array.__setitem__`, and raise
  `BaselineOrientationError` for a column of unknown orientation or a
  cross-hand without its partner, rather than omitting data.
  `baseline_orientation` travels in the dataset encoding.
- **Missing rows** are `-1` in a row map or subtable grid. Preserve that
  convention: readers rely on it to impute default values.
- **Two rows in one `(time, baseline_id)` cell** raise `PartitioningError`.
  Don't silently pick one.

## Branches

- `main`: xarray-ms 0.5.x on arcae `>=0.5,<0.6`. Read-only.
- `write-support`: xarray-ms 0.4.x on arcae `0.4.0` alphas, with write support
  (`xarray_ms/backend/msv2/writes.py`). Base write work on this branch. It
  merges `main` regularly.

`arcae.safe_multithreaded_writes()` returns `True` on the arcae line that
supports writes with more than one table instance (0.4.x).

## Tooling

This package is managed by `uv`.

- Install: `uv sync`
- Test: `uv run --group test py.test tests/`. Add `--msv4_test_corpus` to also
  run the MSv4 test corpus, which downloads real Measurement Sets on first
  use. CI runs with `-Werror --msv4_test_corpus`, so a new warning fails CI.
- Pre-commit hooks (ruff, ruff-format, mypy and file hygiene) gate commits;
  run them before proposing a change as done: `uv run --group dev pre-commit run -a`
- Style: ruff with **2-space indent** and line length 88. Python 3.11 and up.
- Docs: Sphinx, source in [doc/source](doc/source), hosted on ReadTheDocs.
- Versioning: tbump (`uv run --group dev tbump <new-version>`); never hand-edit
  version strings.
- [Changelog](doc/source/changelog.rst): add an entry under the unreleased
  section with each PR.

## Test data

[simulator.py](xarray_ms/testing/simulator.py) contains `simulate` and the
`MSStructureSimulator` class, which tests use (e.g. the `simmed_ms` fixture in
[conftest.py](tests/conftest.py)) to build Measurement Sets with:

1. a MAIN table containing the columns forming the composite primary key, and
   ramp data for visibilities, weights and UVW coordinates,
2. subtables whose rows are referenced through that key, populated with
   valid, but not physically realistic, data.
