from __future__ import annotations

import os
import warnings
from datetime import datetime, timezone
from importlib.metadata import version as importlib_version
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Literal, Mapping
from urllib.parse import urlparse
from urllib.request import url2pathname

import xarray
from xarray.backends import BackendEntrypoint
from xarray.backends.common import AbstractWritableDataStore
from xarray.backends.common import _normalize_path as _xr_normalize_path
from xarray.backends.store import StoreBackendEntrypoint
from xarray.core.dataset import Dataset
from xarray.core.datatree import DataTree
from xarray.core.utils import try_read_magic_number_from_file_or_path

from xarray_ms.backend.msv2.antenna_selection import select_partition_antennas
from xarray_ms.backend.msv2.array import MainMSv2Array
from xarray_ms.backend.msv2.entrypoint_utils import (
  INTERPOLATABLE_DATASETS,
  CommonStoreArgs,
  resolve_baseline_orientation,
  resolve_data_groups,
  resolve_driver_kwargs,
  resolve_interpolate,
)
from xarray_ms.backend.msv2.factories import (
  AntennaFactory,
  CorrelatedFactory,
  FieldAndSourceFactory,
  PhasedArrayFactory,
  PointingFactory,
  SystemCalibrationFactory,
  WeatherFactory,
)
from xarray_ms.backend.msv2.structure import (
  DEFAULT_PARTITION_COLUMNS,
  MSv2Structure,
  MSv2StructureFactory,
)
from xarray_ms.casa_types import BaselineOrientation
from xarray_ms.errors import (
  BaselineOrientationError,
  FrameConversionWarning,
  InvalidPartitionKey,
)
from xarray_ms.msv4_types import CORRELATED_DATASET_TYPES
from xarray_ms.utils import format_docstring, function_arguments

if TYPE_CHECKING:
  from io import BufferedIOBase

  from xarray.backends.common import AbstractDataStore

  from xarray_ms.backend.msv2.factories.correlated import (
    DataGroupColumnT,
    DataGroupVariableT,
  )
  from xarray_ms.backend.msv2.structure import (
    DEFAULT_PARTITION_COLUMNS,
    MainTableFactory,
    PartitionKeyT,
    SubtableFactory,
  )
  from xarray_ms.backend.msv2.subtable_index import (
    SubtableIndexFactory,
    SubtableTableFactory,
  )


WriteRegionT = Mapping[str, slice | Literal["auto"]] | Literal["auto"]


def promote_chunks(
  structure: MSv2Structure, chunks: Dict | str | None
) -> Dict[PartitionKeyT, Dict[str, int]] | str | None:
  """Promotes a chunks dictionary into a
  :code:`{partition_key: chunks}` dictionary.
  """
  if chunks is None:
    return None

  if isinstance(chunks, str):
    return chunks

  # Base case, no chunking
  return_chunks: Dict[PartitionKeyT, Dict[str, int]] = {k: {} for k in structure.keys()}

  if all(isinstance(k, str) for k in chunks.keys()):
    # All keys are strings, try promote them to partition keys
    # keys, may resolve to multiple partition keys
    try:
      crkeys = list(map(structure.resolve_key, chunks.keys()))
    except InvalidPartitionKey:
      # Apply a chunk dictionary to all partitions in the structure
      return {k: chunks for k in structure.keys()}
    else:
      return_chunks.update((k, v) for rk, v in zip(crkeys, chunks.values()) for k in rk)
  else:
    for k, v in chunks.items():
      rkeys = structure.resolve_key(k)
      return_chunks.update((k, v) for k in rkeys)

  return return_chunks


def _normalize_path(
  filename_or_obj: str | os.PathLike[Any] | BufferedIOBase | AbstractDataStore,
):
  """Normalize the input path, additionally converting ``file://`` URIs
  into local filesystem paths.

  CASA Measurement Sets are local directories, so a ``file://`` URI
  is resolved to the path it refers to before being handed to the backend.
  """
  if isinstance(filename_or_obj, str):
    parsed = urlparse(filename_or_obj)
    if parsed.scheme == "file":
      # An empty or "localhost" netloc refers to the local machine.
      # A non-empty netloc denotes a host (e.g. a Windows UNC path).
      netloc = "" if parsed.netloc == "localhost" else parsed.netloc
      filename_or_obj = url2pathname(netloc + parsed.path)

  return _xr_normalize_path(filename_or_obj)


class MSv2Store(AbstractWritableDataStore):
  """Store for reading and writing MSv2 data"""

  __slots__ = (
    "_table_factory",
    "_subtable_factories",
    "_subtable_table_factories",
    "_subtable_index_factories",
    "_structure_factory",
    "_partition_schema",
    "_partition_key",
    "_preferred_chunks",
    "_auto_corrs",
    "_driver",
    "_driver_kwargs",
    "_epoch",
    "_write_region",
    "_owns_factories",
    "_baseline_orientation",
    "_data_groups",
  )

  _table_factory: MainTableFactory
  _subtable_factories: Dict[str, SubtableFactory]
  _subtable_table_factories: Dict[str, SubtableTableFactory]
  _subtable_index_factories: Dict[str, SubtableIndexFactory]
  _structure_factory: MSv2StructureFactory
  _partition_schema: List[str]
  _partition_key: PartitionKeyT
  _preferred_chunks: Dict[str, int]
  _autocorrs: bool
  _driver: str
  _driver_kwargs: Dict[str, Any]
  _epoch: str
  _write_region: WriteRegionT
  _owns_factories: bool
  _baseline_orientation: Mapping[str, BaselineOrientation]
  _data_groups: Mapping[str, Mapping[str, DataGroupVariableT]]

  def __init__(
    self,
    table_factory: MainTableFactory,
    subtable_factories: Dict[str, SubtableFactory],
    structure_factory: MSv2StructureFactory,
    partition_schema: List[str],
    partition_key: PartitionKeyT,
    preferred_chunks: Dict[str, int],
    auto_corrs: bool,
    driver: str,
    driver_kwargs: Dict[str, Any],
    epoch: str,
    write_region: WriteRegionT,
    owns_factories: bool = True,
    subtable_table_factories: Dict[str, SubtableTableFactory] | None = None,
    subtable_index_factories: Dict[str, SubtableIndexFactory] | None = None,
    baseline_orientation: Mapping[str, BaselineOrientation] | None = None,
    data_groups: Mapping[str, Mapping[str, DataGroupVariableT]] | None = None,
  ):
    self._table_factory = table_factory
    self._subtable_factories = subtable_factories
    self._subtable_table_factories = subtable_table_factories or {}
    self._subtable_index_factories = subtable_index_factories or {}
    self._structure_factory = structure_factory
    self._partition_schema = partition_schema
    self._partition_key = partition_key
    self._preferred_chunks = preferred_chunks
    self._auto_corrs = auto_corrs
    self._driver = driver
    self._driver_kwargs = driver_kwargs
    self._epoch = epoch
    self._write_region = write_region
    self._owns_factories = owns_factories
    self._baseline_orientation = baseline_orientation or {}
    self._data_groups = data_groups or {}

  @classmethod
  def open(
    cls,
    ms: str,
    drop_variables=None,
    partition_schema: List[str] | None = None,
    partition_key: PartitionKeyT | None = None,
    preferred_chunks: Dict[str, int] | None = None,
    auto_corrs: bool = False,
    driver: str = "arcae",
    driver_kwargs: Dict[str, Any] | None = None,
    epoch: str | None = None,
    structure_factory: MSv2StructureFactory | None = None,
    write_region: WriteRegionT = "auto",
    owns_factories: bool = True,
    baseline_orientation: Mapping[
      str, Literal["invariant", "hermitian", "antisymmetric"] | BaselineOrientation
    ]
    | None = None,
    data_groups: str
    | DataGroupColumnT
    | Iterable[str | DataGroupColumnT]
    | Mapping[str, Mapping[str, DataGroupVariableT]]
    | None = None,
  ):
    if not isinstance(ms, str):
      raise ValueError("Measurement Sets paths must be strings")

    store_args = CommonStoreArgs(
      ms,
      driver,
      driver_kwargs,
      auto_corrs,
      epoch,
      partition_schema,
      preferred_chunks,
      None,
      None,
      structure_factory,
    )

    # Resolve the user supplied partition key against actual
    # partition keys
    structure = store_args.structure_factory.instance
    partition_keys = structure.resolve_key(partition_key)
    if len(partition_keys) == 0:
      raise ValueError(f"{partition_key} not in {list(structure.keys())}")
    else:
      first_key = next(iter(partition_keys))
      if len(partition_keys) > 1:
        warnings.warn(
          f"{partition_key} matched multiple partitions. Selected {first_key}"
        )
      partition_key = first_key

    return cls(
      store_args.ms_factory,
      store_args.subtable_factories,
      store_args.structure_factory,
      partition_schema=store_args.partition_schema,
      partition_key=partition_key,
      preferred_chunks=store_args.preferred_chunks,
      auto_corrs=store_args.auto_corrs,
      driver=store_args.driver,
      driver_kwargs=store_args.driver_kwargs,
      epoch=store_args.epoch,
      write_region=write_region,
      owns_factories=owns_factories,
      subtable_table_factories=store_args.subtable_table_factories,
      subtable_index_factories=store_args.subtable_index_factories,
      baseline_orientation=resolve_baseline_orientation(baseline_orientation),
      data_groups=resolve_data_groups(data_groups),
    )

  def close(self, **kwargs):
    # Releasing the main table closes the underlying arcae Table,
    # flushing any writes to disk. arcae exposes no separate flush,
    # so this happens even when the factories are shared.
    self._table_factory.release()

    # Structure, subtable data, subtable indices and subtable tables are
    # derived, expensive to recompute and shared with any other store
    # (or open DataTree) using the same Measurement Set.
    # Only a store that created them may evict them.
    if self._owns_factories:
      self._structure_factory.release()
      for subtable_factory in self._subtable_factories.values():
        subtable_factory.release()
      for index_factory in self._subtable_index_factories.values():
        index_factory.release()
      for table_factory in self._subtable_table_factories.values():
        table_factory.release()

  def main_dataset_factory(self) -> CorrelatedFactory:
    return CorrelatedFactory(
      self._partition_key,
      self._preferred_chunks,
      self._table_factory,
      self._subtable_factories,
      self._structure_factory,
      self._baseline_orientation,
      self._data_groups,
    )

  def get_variables(self):
    """Overrides AbstractDataStore.get_variables"""
    return self.main_dataset_factory().get_variables()

  def get_attrs(self):
    """Overrides AbstractDataStore.get_attrs"""
    factory = self.main_dataset_factory()

    attrs = {
      "schema_version": "4.0.1",
      "creation_date": datetime.now(timezone.utc).isoformat(),
      "type": "visibility",
      "creator": {
        "software_name": "xarray-ms",
        "version": importlib_version("xarray-ms"),
      },
    }

    return dict(sorted({**attrs, **factory.get_attrs()}.items()))

  def get_dimensions(self):
    """Typically, this hook retrieves Dataset dimensions from the
    underlying store, but in the MSv2Store implementation, these
    are currently derived from the Dataset.

    Overrides AbstractDataStore.get_dimensions.
    """
    return {}

  def get_encoding(self):
    """Encodes the arguments used to create the MSv2Store,
    as well as the partition key associated with this partition
    of the Measurement Set.

    Overrides AbstractDataStore.get_encoding"""
    multiton = self._table_factory
    table_args = function_arguments(multiton._factory, multiton._args, multiton._kw)

    return {
      "common_store_args": {
        "ms": table_args["filename"],
        "driver": self._driver,
        "driver_kwargs": self._driver_kwargs,
        "auto_corrs": self._auto_corrs,
        "epoch": self._epoch,
        "partition_schema": self._partition_schema,
      },
      "partition_key": self._partition_key,
      "baseline_orientation": {
        c: o.value for c, o in self._baseline_orientation.items()
      },
    }

  def set_dimensions(self, variables, unlimited_dims=None):
    """Set dimensions on the store, based on the variables.
    This might be a good point to add columns to the Measurement Set,
    but a store only references a partition of the MS so a complete
    view of all the variables that would contribute to defining an
    MS column are not available.

    This logic must be performed at the higher DataTree level,
    so we noop here.

    Overrides AbstractWritableDataStore.set_dimensions.
    """
    pass

  def set_variables(
    self,
    variables: dict[str, xarray.Variable],
    check_encoding_set,
    writer,
    unlimited_dims=None,
  ):
    """Set variables for writing to the store

    Overrides AbstractWritableDataStore.set_variables.
    """
    for n, v in variables.items():
      target, source = self.prepare_variable(
        n, v, n in check_encoding_set, unlimited_dims=unlimited_dims
      )
      write_region = {} if self._write_region == "auto" else self._write_region
      region = tuple(write_region.get(d, slice(None)) for d in v.dims)
      writer.add(source, target, region=region)

  def prepare_variable(self, name, variable, check_encoding=False, unlimited_dims=None):
    """Prepare variable for writing to the Measurement Set

    Overrides AbstractWritableDataStore.prepare_variable.
    """
    partition = self._structure_factory.instance[self._partition_key]
    orientation = BaselineOrientation.INVARIANT
    pol_axis = pol_perm = None

    # Values on baselines stored as ANTENNA1 > ANTENNA2 must be
    # converted back to that orientation
    if partition.flipped is not None:
      factory = self.main_dataset_factory()
      if (resolved := factory.column_orientation(name)) is None:
        raise BaselineOrientationError(
          f"Cannot write {name} to partition {self._partition_key}, "
          f"which contains baselines stored as ANTENNA1 > ANTENNA2. "
          f"It is not known how {name} transforms when its baseline "
          f"is reversed. Specify this with open_datatree(..., "
          f"baseline_orientation={{{name!r}: 'hermitian' | "
          f"'antisymmetric' | 'invariant'}})"
        )
      orientation = resolved
      if "polarization" in variable.dims:
        pol_axis = variable.dims.index("polarization")
        pol_perm = factory.polarisations().transpose_permutation()

    target = MainMSv2Array(
      self._table_factory,
      self._structure_factory,
      self._partition_key,
      name,
      variable.shape,
      variable.dtype,
      orientation=orientation,
      pol_axis=pol_axis,
      pol_perm=pol_perm,
    )
    return target, variable.data

  def set_write_region(self, ds: Dataset):
    """Sets the region for writing on this store, given a source dataset"""

    region: Dict[str, slice | Literal["auto"]] = dict.fromkeys(ds.dims, "auto")

    if self._write_region == "auto":
      pass
    elif isinstance(self._write_region, dict):
      region.update(self._write_region)
    else:
      raise TypeError(f"'region' ({type(region)}) should be a dict or \"auto\"")

    try:
      expanded_region = {
        d: slice(0, ds.sizes[d]) if v == "auto" else v for d, v in region.items()
      }
    except KeyError as e:
      raise ValueError(f"{e} is not a dataset dimension")

    self._write_region = expanded_region

  @property
  def table_factory(self) -> MainTableFactory:
    """Return the table factory associated with this store"""
    return self._table_factory


class MSv2EntryPoint(BackendEntrypoint):
  open_dataset_parameters = [
    "filename_or_obj",
    "partition_schema",
    "partition_key",
    "preferred_chunks",
    "auto_corrs",
    "driver",
    "driver_kwargs",
    "ninstances",
    "epoch",
    "structure_factory",
    "baseline_orientation",
    "data_groups",
  ]
  description = "Opens v2 CASA Measurement Sets in Xarray"
  url = "https://xarray-ms.readthedocs.io/"
  supports_groups = True

  def guess_can_open(
    self, filename_or_obj: str | os.PathLike[Any] | BufferedIOBase | AbstractDataStore
  ) -> bool:
    """Return true if this is a CASA table"""
    if not isinstance(filename_or_obj, (str, os.PathLike)):
      return False

    # CASA Tables are directories containing a table.dat file
    table_path = os.path.join(_normalize_path(filename_or_obj), "table.dat")
    if not os.path.exists(table_path):
      return False

    # Check the magic number
    if magic := try_read_magic_number_from_file_or_path(table_path, count=4):
      return magic == b"\xbe\xbe\xbe\xbe"

    return False

  @format_docstring(DEFAULT_PARTITION_COLUMNS=DEFAULT_PARTITION_COLUMNS)
  def open_dataset(
    self,
    filename_or_obj: str | os.PathLike[Any] | BufferedIOBase | AbstractDataStore,
    *,
    drop_variables: str | Iterable[str] | None = None,
    partition_schema: List[str] | None = None,
    partition_key: PartitionKeyT | None = None,
    preferred_chunks: Dict[str, int] | None = None,
    auto_corrs: bool = False,
    driver: Literal["arcae"] = "arcae",
    driver_kwargs: Dict[str, Any] | None = None,
    ninstances: int | None = None,
    epoch: str | None = None,
    structure_factory: MSv2StructureFactory | None = None,
    baseline_orientation: Mapping[
      str, Literal["invariant", "hermitian", "antisymmetric"]
    ]
    | None = None,
    data_groups: str
    | DataGroupColumnT
    | Iterable[str | DataGroupColumnT]
    | Mapping[str, Mapping[str, DataGroupVariableT]]
    | None = None,
  ) -> Dataset:
    """Create a :class:`~xarray.Dataset` presenting an MSv4 view
    over a partition of a MSv2 CASA Measurement Set

    Args:
      filename_or_obj: The path to the MSv2 CASA Measurement Set file.
      drop_variables: Variables to drop from the dataset.
      partition_schema: The columns to use for partitioning the Measurement set.
        Defaults to :code:`{DEFAULT_PARTITION_COLUMNS}`.
        See :ref:`partitioning-guide` for more further information.
      partition_key: A key corresponding to an individual partition.
        For example :code:`(('DATA_DESC_ID', 0), ('FIELD_ID', 0))`.
        If :code:`None`, the first partition will be opened.
      preferred_chunks: The preferred chunks for each partition.
      auto_corrs: Include/Exclude auto-correlations.
      driver: The backend driver used to access the Measurement Set.
        Only :code:`"arcae"` is currently supported.
      driver_kwargs: Keyword arguments passed to the backend driver.
        Defaults to :code:`{{"cache_size": 256}}`, bounding the tiled
        storage-manager caches (in MiB) of every table. These kwargs apply
        uniformly to the main table and all subtables. Per-table overrides may
        be specified under the reserved :code:`"table_overrides"` key, addressing the
        main table as :code:`"MAIN"` and subtables by name, e.g.

        .. code-block:: python

          {{
            "cache_size": 256,                    # applied to every table
            "table_overrides": {{
              "MAIN": {{"ninstances": 4}},          # main table only
              "POINTING": {{"cache_size": 512}},    # a large subtable
            }},
          }}

      ninstances: The number of Measurement Set instances to open for parallel I/O.

        .. deprecated::
          ``ninstances`` will not be respected in a future release. Pass it via
          :code:`driver_kwargs={{"table_overrides": {{"MAIN": {{"ninstances": N}}}}}}`
          instead.

      epoch: A unique string identifying the creation of this Dataset.
        This should not normally need to be set by the user
      structure_factory: A factory for creating MSv2Structure objects.
        This should not normally need to be set by the user
      baseline_orientation: Maps the names of non-standard MAIN table columns,
        such as :code:`"BITFLAG"`, onto how their values transform when
        their baseline is reversed: :code:`"hermitian"`,
        :code:`"antisymmetric"` or :code:`"invariant"`.
        Rows stored as :code:`ANTENNA1 > ANTENNA2` are presented on the
        upper-triangular baseline :code:`(ANTENNA2, ANTENNA1)` and their
        data converted accordingly. Non-standard columns without an
        orientation are omitted from partitions containing such rows.
        See :ref:`baseline-orientation`.
      data_groups: Custom data groups to add to, or standard data groups
        to override on, the correlated dataset.
        The standard :code:`"base"`, :code:`"corrected"` and :code:`"model"`
        data groups are present if their :code:`DATA`, :code:`CORRECTED_DATA`
        and :code:`MODEL_DATA` columns are present.
        A string adds a custom data group whose correlated data is
        the column of the same name, and whose flag, weight and uvw
        are those of the base data group.
        A :code:`(data_group_name, correlated_data_column)` tuple
        does likewise, under a different data group name.
        A list of these adds multiple data groups.
        A mapping specifies the keys and variable names of each data group,
        overriding the defaults of standard data groups.
        A :code:`(source, destination)` tuple in place of a variable name
        renames the non-standard :code:`source` column to the
        :code:`destination` variable, e.g.

        .. code-block:: python

          "RESIDUAL_DATA"
          ("residual", "RESIDUAL_DATA")
          ["RESIDUAL_DATA", ("bitflag", "BITFLAG_DATA")]
          {{
            "residual": {{
              "correlated_data": ("RESIDUAL_DATA", "VISIBILITY_RESIDUAL"),
            }},
            "corrected": {{"weight": "CORRECTED_WEIGHT_SPECTRUM"}},
          }}

        See :ref:`data-groups`.

    Returns:
      A :class:`~xarray.Dataset` referring to the unique
      partition specified by :code:`partition_schema` and :code:`partition_key`.
    """
    filename_or_obj = _normalize_path(filename_or_obj)
    driver_kwargs = resolve_driver_kwargs(driver, driver_kwargs, ninstances)

    store = MSv2Store.open(
      filename_or_obj,
      drop_variables=drop_variables,
      partition_schema=partition_schema,
      partition_key=partition_key,
      preferred_chunks=preferred_chunks,
      auto_corrs=auto_corrs,
      driver=driver,
      driver_kwargs=driver_kwargs,
      epoch=epoch,
      structure_factory=structure_factory,
      baseline_orientation=baseline_orientation,
      data_groups=data_groups,
    )
    store_entrypoint = StoreBackendEntrypoint()
    return store_entrypoint.open_dataset(store)

  @format_docstring(
    DEFAULT_PARTITION_COLUMNS=DEFAULT_PARTITION_COLUMNS,
    INTERPOLATABLE_DATASETS=list(INTERPOLATABLE_DATASETS),
  )
  def open_datatree(
    self,
    filename_or_obj: str | os.PathLike[Any] | BufferedIOBase | AbstractDataStore,
    *,
    preferred_chunks: Dict[str, Any] | None = None,
    drop_variables: str | Iterable[str] | None = None,
    partition_schema: List[str] | None = None,
    auto_corrs: bool = False,
    driver: Literal["arcae"] = "arcae",
    driver_kwargs: Dict[str, Any] | None = None,
    ninstances: int | None = None,
    epoch: str | None = None,
    interpolate: str | Iterable[str] | None = None,
    baseline_orientation: Mapping[
      str, Literal["invariant", "hermitian", "antisymmetric"]
    ]
    | None = None,
    data_groups: str
    | DataGroupColumnT
    | Iterable[str | DataGroupColumnT]
    | Mapping[str, Mapping[str, DataGroupVariableT]]
    | None = None,
  ) -> DataTree:
    """Create a :class:`~xarray.core.datatree.DataTree` presenting an MSv4 view
    over multiple partitions of a MSv2 CASA Measurement Set.

    Args:
      filename_or_obj: The path to the MSv2 CASA Measurement Set file.
      preferred_chunks: Chunk sizes along each dimension,
        e.g. :code:`{{"time": 10, "frequency": 16}}`.
        Individual partitions can be chunked differently by
        partially (or fully) specifying a partition key: e.g.

        .. code-block:: python

          {{  # Applies to all partitions with the relevant DATA_DESC_ID
            (("DATA_DESC_ID", 0),): {{"time": 10, "frequency": 16}},
            (("DATA_DESC_ID", 1),): {{"time": 20, "frequency": 32}},
          }}
          {{  # Applies to all partitions with the relevant DATA_DESC_ID and FIELD_ID
            (("DATA_DESC_ID", 0), ('FIELD_ID', 1)): {{"time": 10, "frequency": 16}},
            (("DATA_DESC_ID", 1), ('FIELD_ID', 0)): {{"time": 20, "frequency": 32}},
          }}
          {{  # String variants
            "DATA_DESC_ID=0,FIELD_ID=0": {{"time": 10, "frequency": 16}},
            "D=0,F=1": {{"time": 20, "frequency": 32}},
          }}

        .. note:: xarray's reserved ``chunks`` argument must be specified in order
          to enable this functionality and enable fine-grained chunking
          in Datasets and DataTrees.
          See xarray's backend documentation on
          `Preferred chunk sizes <preferred_chunk_sizes_>`_
          for more information.

      drop_variables: Variables to drop from the dataset.
      partition_schema: The columns to use for partitioning the Measurement set.
        Defaults to :code:`{DEFAULT_PARTITION_COLUMNS}`.
        See :ref:`partitioning-guide` for more further information.
      auto_corrs: Include/Exclude auto-correlations.
      driver: The backend driver used to access the Measurement Set.
        Only :code:`"arcae"` is currently supported.
      driver_kwargs: Keyword arguments passed to the backend driver.
        Defaults to :code:`{{"cache_size": 256}}`, bounding the tiled
        storage-manager caches (in MiB) of every table. These kwargs apply
        uniformly to the main table and all subtables. Per-table overrides may
        be specified under the reserved :code:`"table_overrides"` key, addressing the
        main table as :code:`"MAIN"` and subtables by name, e.g.

        .. code-block:: python

          {{
            "cache_size": 256,                    # applied to every table
            "table_overrides": {{
              "MAIN": {{"ninstances": 4}},          # main table only
              "POINTING": {{"cache_size": 512}},    # a large subtable
            }},
          }}

      ninstances: The number of Measurement Set instances to open for parallel I/O.

        .. deprecated::
          ``ninstances`` will not be respected in a future release. Pass it via
          :code:`driver_kwargs={{"table_overrides": {{"MAIN": {{"ninstances": N}}}}}}`
          instead.

      epoch: A string uniquely identifying this Dataset.
        This should not normally be set by the user
      interpolate: A sub-dataset name, or collection of sub-dataset names,
        whose values should be associated with the time axis of the
        correlated dataset, rather than retaining their native time axis.
        Each timestep takes the most recently valid value.
        Valid names are :code:`{INTERPOLATABLE_DATASETS}`.
      baseline_orientation: Maps the names of non-standard MAIN table columns,
        such as :code:`"BITFLAG"`, onto how their values transform when
        their baseline is reversed: :code:`"hermitian"`,
        :code:`"antisymmetric"` or :code:`"invariant"`.
        Rows stored as :code:`ANTENNA1 > ANTENNA2` are presented on the
        upper-triangular baseline :code:`(ANTENNA2, ANTENNA1)` and their
        data converted accordingly. Non-standard columns without an
        orientation are omitted from partitions containing such rows.
        See :ref:`baseline-orientation`.
      data_groups: Custom data groups to add to, or standard data groups
        to override on, the correlated dataset.
        The standard :code:`"base"`, :code:`"corrected"` and :code:`"model"`
        data groups are present if their :code:`DATA`, :code:`CORRECTED_DATA`
        and :code:`MODEL_DATA` columns are present.
        A string adds a custom data group whose correlated data is
        the column of the same name, and whose flag, weight and uvw
        are those of the base data group.
        A :code:`(data_group_name, correlated_data_column)` tuple
        does likewise, under a different data group name.
        A list of these adds multiple data groups.
        A mapping specifies the keys and variable names of each data group,
        overriding the defaults of standard data groups.
        A :code:`(source, destination)` tuple in place of a variable name
        renames the non-standard :code:`source` column to the
        :code:`destination` variable, e.g.

        .. code-block:: python

          "RESIDUAL_DATA"
          ("residual", "RESIDUAL_DATA")
          ["RESIDUAL_DATA", ("bitflag", "BITFLAG_DATA")]
          {{
            "residual": {{
              "correlated_data": ("RESIDUAL_DATA", "VISIBILITY_RESIDUAL"),
            }},
            "corrected": {{"weight": "CORRECTED_WEIGHT_SPECTRUM"}},
          }}

        See :ref:`data-groups`.

    Returns:
      An xarray :class:`~xarray.core.datatree.DataTree`

    .. _preferred_chunk_sizes: https://docs.xarray.dev/en/stable/internals/how-to-add-new-backend.html#preferred-chunk-sizes
    """
    driver_kwargs = resolve_driver_kwargs(driver, driver_kwargs, ninstances)
    groups_dict = self.open_groups_as_dict(
      filename_or_obj,
      drop_variables=drop_variables,
      partition_schema=partition_schema,
      preferred_chunks=preferred_chunks,
      auto_corrs=auto_corrs,
      driver=driver,
      driver_kwargs=driver_kwargs,
      epoch=epoch,
      interpolate=interpolate,
      baseline_orientation=baseline_orientation,
      data_groups=data_groups,
    )

    dt = DataTree.from_dict(groups_dict)

    # NOTE: Graft the main dataset close function onto the tree
    # This does not seem to be properly transferred from the
    # group_dict datasets yet
    if (
      len(
        vis_ds := [
          n
          for n in groups_dict.values()
          if n.attrs.get("type") in CORRELATED_DATASET_TYPES
        ]
      )
      > 0
    ):
      dt.set_close(vis_ds[0]._close)

    return dt

  def postprocess_datasets(self, datasets: Dict[str, Dataset]):
    """Post-process the DataTree, filling and correcting data"""
    for path, dataset in list(datasets.items()):
      # Post-process visibility datasets
      if (ds_attrs := dataset.attrs).get("type") in CORRELATED_DATASET_TYPES:
        field_and_source_path = f"{path}/field_and_source_xds"
        try:
          field_and_source = datasets.pop(field_and_source_path)
        except KeyError:
          raise RuntimeError(f"{field_and_source_path} not present in DataTree")

        # Each data group refers to a field_and_source dataset,
        # relative to the correlated dataset.
        # Present the same dataset for each data group
        for data_group in ds_attrs["data_groups"].values():
          datasets[f"{path}/{data_group['field_and_source']}"] = field_and_source

        # We may need to fix the UVW frame if it's set to ITRF
        if (uvw_attrs := dataset.UVW.attrs)["frame"] == "ITRF":
          frame = field_and_source.FIELD_PHASE_CENTER_DIRECTION.attrs["frame"]
          warnings.warn(
            f"UVW coordinate frame was set to ITRF which is "
            f"an unsupported MSv4 frame for UVW. "
            f"Setting the frame to {frame} from the "
            f"FIELD_PHASE_CENTER_DIRECTION of the field "
            f"associated with this dataset. "
            f"See https://github.com/casangi/xradio/issues/476",
            FrameConversionWarning,
          )
          uvw_attrs["frame"] = frame

  @format_docstring(DEFAULT_PARTITION_COLUMNS=DEFAULT_PARTITION_COLUMNS)
  def open_groups_as_dict(
    self,
    filename_or_obj: str | os.PathLike[Any] | BufferedIOBase | AbstractDataStore,
    *,
    drop_variables: str | Iterable[str] | None = None,
    partition_schema: List[str] | None = None,
    preferred_chunks: Dict[str, int] | None = None,
    auto_corrs: bool = False,
    driver: Literal["arcae"] = "arcae",
    driver_kwargs: Dict[str, Any] | None = None,
    ninstances: int | None = None,
    epoch: str | None = None,
    structure_factory: MSv2StructureFactory | None = None,
    interpolate: str | Iterable[str] | None = None,
    baseline_orientation: Mapping[
      str, Literal["invariant", "hermitian", "antisymmetric"]
    ]
    | None = None,
    data_groups: str
    | DataGroupColumnT
    | Iterable[str | DataGroupColumnT]
    | Mapping[str, Mapping[str, DataGroupVariableT]]
    | None = None,
  ) -> Dict[str, Dataset]:
    """Create a dictionary of :class:`~xarray.Dataset` presenting an MSv4 view
    over a partition of a MSv2 CASA Measurement Set"""

    if isinstance(filename_or_obj, (str, os.PathLike)):
      ms = _normalize_path(filename_or_obj)
    else:
      raise ValueError("Measurement Set paths must be strings")

    driver_kwargs = resolve_driver_kwargs(driver, driver_kwargs, ninstances)
    interpolate = resolve_interpolate(interpolate)
    # Resolve early, in case of single-pass iterables
    data_groups = resolve_data_groups(data_groups)

    store_args = CommonStoreArgs(
      ms,
      driver,
      driver_kwargs,
      auto_corrs,
      epoch,
      partition_schema,
      preferred_chunks,
      None,
      None,
      structure_factory,
    )

    # /path/to/some_name.ext -> some_name
    ms_name, _ = os.path.splitext(os.path.basename(ms.rstrip(os.path.sep)))

    structure = store_args.structure_factory.instance
    datasets = {}
    pchunks = promote_chunks(structure, store_args.preferred_chunks)

    for p, partition_key in enumerate(structure):
      ds = xarray.open_dataset(
        store_args.ms,
        drop_variables=drop_variables,
        engine="xarray-ms:msv2",
        partition_schema=store_args.partition_schema,
        partition_key=partition_key,
        preferred_chunks=pchunks[partition_key]
        if isinstance(pchunks, Mapping)
        else pchunks,
        auto_corrs=store_args.auto_corrs,
        driver=store_args.driver,
        driver_kwargs=store_args.driver_kwargs,
        epoch=store_args.epoch,
        structure_factory=store_args.structure_factory,
        baseline_orientation=baseline_orientation,
        data_groups=data_groups,
      )

      antenna_factory = AntennaFactory(
        partition_key,
        store_args.structure_factory,
        store_args.subtable_factories,
      )

      field_and_source = FieldAndSourceFactory(
        partition_key, store_args.structure_factory, store_args.subtable_factories
      )

      phased_array = PhasedArrayFactory(
        partition_key, store_args.structure_factory, store_args.subtable_factories
      )

      pointing = PointingFactory(
        partition_key, store_args.structure_factory, store_args.subtable_factories
      )

      partition = structure[partition_key]
      antenna_selection = select_partition_antennas(
        store_args.subtable_factories["ANTENNA"].instance,
        store_args.subtable_factories["FEED"].instance,
        partition,
      )

      path = f"{ms_name}_partition_{p:03}"
      datasets[path] = ds

      antenna_ds = antenna_factory.get_dataset(antenna_selection)
      datasets[f"{path}/antenna_xds"] = antenna_ds
      datasets[f"{path}/field_and_source_xds"] = field_and_source.get_dataset()

      phased_array_ds = phased_array.get_dataset(
        antenna_selection,
        receptor_label=antenna_ds["receptor_label"],
        polarization_type=antenna_ds["polarization_type"],
      )
      if phased_array_ds is not None:
        datasets[f"{path}/phased_array_xds"] = phased_array_ds

      pointing_ds = pointing.get_dataset(
        antenna_selection,
        store_args.subtable_index_factories["POINTING"],
        interpolate="pointing" in interpolate,
      )
      if pointing_ds is not None:
        datasets[f"{path}/pointing_xds"] = pointing_ds

      system_calibration_ds = SystemCalibrationFactory(
        partition_key, store_args.structure_factory, store_args.subtable_factories
      ).get_dataset(
        antenna_selection,
        antenna_ds,
        store_args.subtable_index_factories["SYSCAL"],
        interpolate="sys_cal" in interpolate,
      )
      if system_calibration_ds is not None:
        datasets[f"{path}/system_calibration_xds"] = system_calibration_ds

      weather_ds = WeatherFactory(
        partition_key, store_args.structure_factory, store_args.subtable_factories
      ).get_dataset(
        antenna_selection,
        antenna_ds,
        store_args.subtable_index_factories["WEATHER"],
        interpolate="weather" in interpolate,
      )
      if weather_ds is not None:
        datasets[f"{path}/weather_xds"] = weather_ds

    # The root of the tree identifies the partitions as a processing set
    datasets["/"] = Dataset(attrs={"type": "processing_set"})

    self.postprocess_datasets(datasets)

    return datasets
