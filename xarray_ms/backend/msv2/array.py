from __future__ import annotations

import re
from contextlib import contextmanager
from functools import reduce
from operator import mul
from typing import TYPE_CHECKING, Any, Callable, Literal, Tuple

import numpy as np
from xarray.backends import BackendArray
from xarray.core.indexing import (
  IndexingSupport,
  OuterIndexer,
  expanded_indexer,
  explicit_indexing_adapter,
)

from xarray_ms.casa_types import BaselineOrientation
from xarray_ms.errors import BaselineOrientationError, MismatchedWriteRegion
from xarray_ms.msv4_types import MAIN_PREFIX_DIMS

if TYPE_CHECKING:
  import numpy.typing as npt

  from xarray_ms.backend.msv2.structure import (
    MainTableFactory,
    MSv2StructureFactory,
    PartitionKeyT,
  )
  from xarray_ms.backend.msv2.subtable_grid import GriddedSubtableFactory
  from xarray_ms.backend.msv2.subtable_index import SubtableTableFactory

  TransformerT = Callable[[npt.NDArray], npt.NDArray]

DATA_COLUMN_DIM_MISMATCH_RE = re.compile(
  r"Number of data dimensions (?P<data>\d+) does not "
  r"match number of column dimensions (?P<column>\d+)"
)


def slice_length(
  s: npt.NDArray | slice, max_len: int, op: Literal["read", "write"]
) -> int:
  if isinstance(s, np.ndarray):
    if s.ndim != 1:
      raise NotImplementedError("Slicing with non-1D numpy arrays")
    return len(s)

  clamp_op = min if op == "read" else max
  start, stop, step = s.indices(
    clamp_op(max_len, s.stop) if s.stop is not None else max_len
  )
  if step != 1:
    raise NotImplementedError(f"Slicing with steps {s} other than 1 not supported")
  return stop - start


@contextmanager
def rethrow_arcae_exceptions():
  import pyarrow as pa

  try:
    yield
  except pa.lib.ArrowInvalid as e:
    if m := re.match(DATA_COLUMN_DIM_MISMATCH_RE, str(e)):
      data_dims = m.group("data")
      column_dims = m.group("column")
      raise MismatchedWriteRegion(
        f"Attempted to write an array of dimensionality {data_dims} "
        f"to a column of dimensionality {column_dims} "
        f"This can occur if xarray variable dimensions "
        f"have been selected out with integer indices. "
        f"Prefer xarray semantics that retain dimensionality "
        f"such as slicing during selection or sum(..., keepdims=True)"
      )
    raise


class MSv2Array(BackendArray):
  """Base MSv2Array backend array class,
  containing required shape and data type"""

  __slots__ = ("shape", "dtype")

  shape: Tuple[int, ...]
  dtype: npt.DTypeLike

  def __init__(self, shape: Tuple[int, ...], dtype: npt.DTypeLike):
    self.shape = shape
    self.dtype = dtype

  def __getitem__(self, key) -> npt.NDArray:
    raise NotImplementedError

  def __setitem__(self, key, value) -> None:
    raise NotImplementedError

  @property
  def transform(self) -> TransformerT | None:
    raise NotImplementedError

  @transform.setter
  def transform(self, value: TransformerT) -> None:
    raise NotImplementedError


class MainMSv2Array(MSv2Array):
  """Backend array containing functionality for reading an MSv2 column
  from the MAIN table. Columns are assumed to have ("time", "baseline_id")
  as the first dimensions. These are mapped onto the "row" dimension
  via the partition row map.

  Rows stored as ``ANTENNA1 > ANTENNA2`` are presented on the
  upper-triangular baseline ``(ANTENNA2, ANTENNA1)``, and are
  converted to that orientation as described by ``orientation``."""

  __slots__ = (
    "_table_factory",
    "_structure_factory",
    "_partition",
    "_column",
    "_default",
    "_transform",
    "_orientation",
    "_pol_axis",
    "_pol_perm",
  )

  _table_factory: MainTableFactory
  _structure_factory: MSv2StructureFactory
  _partition: PartitionKeyT
  _column: str
  _default: Any | None
  _transform: TransformerT | None
  _orientation: BaselineOrientation
  _pol_axis: int | None
  _pol_perm: npt.NDArray[np.intp] | None

  def __init__(
    self,
    table_factory: MainTableFactory,
    structure_factory: MSv2StructureFactory,
    partition: PartitionKeyT,
    column: str,
    shape: Tuple[int, ...],
    dtype: npt.DTypeLike,
    default: Any | None = None,
    transform: TransformerT | None = None,
    orientation: BaselineOrientation = BaselineOrientation.INVARIANT,
    pol_axis: int | None = None,
    pol_perm: npt.NDArray[np.intp] | None = None,
  ):
    """
    Args:
      orientation: How the column transforms when its baseline is reversed.
      pol_axis: The polarization axis of the array, if any.
        Cross-hand correlations along it are swapped on reversed baselines
        if ``orientation`` is :attr:`BaselineOrientation.HERMITIAN`.
      pol_perm: For each correlation, the index of the correlation
        measured on the reversed baseline, or -1 if absent.
        See :meth:`~xarray_ms.casa_types.Polarisations.transpose_permutation`.
        Required if ``pol_axis`` is given.
    """
    super().__init__(shape, dtype)
    self._table_factory = table_factory
    self._structure_factory = structure_factory
    self._partition = partition
    self._column = column
    self._default = default
    self._transform = transform
    self._orientation = BaselineOrientation(orientation)
    self._pol_axis = pol_axis
    self._pol_perm = None if pol_perm is None else np.asarray(pol_perm, np.intp)

    assert len(shape) >= len(MAIN_PREFIX_DIMS), f"{MAIN_PREFIX_DIMS} required"
    assert pol_axis is None or 2 <= pol_axis < len(shape)
    # Write targets have the shape of the written region,
    # but pol_perm spans every correlation of the partition
    assert pol_axis is None or (
      self._pol_perm is not None
      and self._pol_perm.ndim == 1
      and self._pol_perm.size >= shape[pol_axis]
    )

  def __getitem__(self, key) -> npt.NDArray:
    return explicit_indexing_adapter(
      key, self.shape, IndexingSupport.OUTER, self._getitem
    )

  @staticmethod
  def promote_integer_dims(key):
    """Convert integer indices in the key into a slice and
    return a tuple suitable for use in the axis argument
    in :code:`np.squeeze`.
    """
    squeeze = tuple(i for i, k in enumerate(key) if isinstance(k, int))
    return tuple(slice(k, k + 1) if isinstance(k, int) else k for k in key), squeeze

  def _getitem(self, key) -> npt.NDArray:
    assert len(key) == len(self.shape)
    key, squeeze_axis = self.promote_integer_dims(key)
    expected_shape = tuple(slice_length(k, s, "read") for k, s in zip(key, self.shape))
    if reduce(mul, expected_shape, 1) == 0:
      return np.empty(expected_shape, dtype=self.dtype)
    # Map the (time, baseline_id) coordinates onto row indices.
    # Index each axis separately, as the key is an outer indexer
    partition = self._structure_factory.instance[self._partition]
    rows = partition.row_map[key[0]][:, key[1]]
    flip = self._flipped_cells(partition.flipped, key)
    read_key, read_shape = list(key[2:]), list(expected_shape[2:])
    requested = pol_union = None

    # Flipped cells require the correlations measured on the reversed
    # baseline, so read the union of those and the requested correlations
    if flip is not None and (pol_axis := self._hermitian_pol_axis) is not None:
      assert self._pol_perm is not None
      requested = np.arange(self.shape[pol_axis])[key[pol_axis]]
      partners = self._pol_perm[requested]
      pol_union = np.union1d(requested, partners[partners >= 0])
      read_key[pol_axis - 2] = pol_union
      read_shape[pol_axis - 2] = pol_union.size

    row_key = (rows.ravel(),) + tuple(read_key)
    row_shape = (rows.size,) + tuple(read_shape)
    # rows contains -1 for missing rows. arcae skips negative rows,
    # leaving the default value in those positions of the result
    result = np.full(row_shape, self._default, dtype=self.dtype)
    with rethrow_arcae_exceptions():
      self._table_factory.instance.getcol(self._column, row_key, result)
    result = result.reshape(rows.shape + tuple(read_shape))

    if flip is not None:
      result = self._orient(result, flip, requested, pol_union)

    # arcae doesn't handle squeezing out the selecting axis so we do it here.
    result = result.squeeze(axis=squeeze_axis)
    return self._transform(result) if self._transform else result

  def __setitem__(self, key, value: npt.NDArray) -> None:
    key, _ = self.promote_integer_dims(expanded_indexer(key, len(self.shape)))
    expected_shape = tuple(slice_length(k, s, "write") for k, s in zip(key, self.shape))
    # Index each axis separately, as the key is an outer indexer
    partition = self._structure_factory.instance[self._partition]
    rows = partition.row_map[key[0]][:, key[1]]
    flip = self._flipped_cells(partition.flipped, key)
    value = self._transform(value) if self._transform else value
    value = np.reshape(value, rows.shape + expected_shape[2:])

    if flip is None:
      self._putcol(rows, key, value)
    elif (pol_axis := self._hermitian_pol_axis) is not None:
      # Flipped cells hold the correlations measured on the reversed
      # baseline, so write them separately, onto those correlations
      assert self._pol_perm is not None
      # The key indexes the partition's correlations, not the region's
      requested = np.arange(self._pol_perm.size)[key[pol_axis]]
      partners = self._pol_perm[requested]
      if np.any(partners < 0):
        unpaired = requested[partners < 0].tolist()
        raise BaselineOrientationError(
          f"Cannot write correlations {unpaired} of {self._column} "
          f"to baselines stored as ANTENNA1 > ANTENNA2 in partition "
          f"{self._partition}, as the correlations measured on the "
          f"reversed baselines are not present"
        )
      flipped_key = list(key)
      flipped_key[pol_axis] = partners
      self._putcol(np.where(flip, -1, rows), key, value)
      if np.iscomplexobj(value):
        value = np.conj(value)
      self._putcol(np.where(flip, rows, -1), tuple(flipped_key), value)
    else:
      # Every orientation is its own inverse
      self._putcol(rows, key, self._orient(np.array(value, copy=True), flip))

  def _putcol(self, rows: npt.NDArray, key, value: npt.NDArray) -> None:
    """Writes ``(time, baseline_id, ...)`` values to ``rows``, a
    ``(time, baseline_id)`` array of row numbers. arcae skips negative rows"""
    if np.all(rows < 0):
      return
    row_key = (rows.ravel(),) + tuple(key[2:])
    value = value.reshape((rows.size,) + value.shape[2:])
    with rethrow_arcae_exceptions():
      self._table_factory.instance.putcol(self._column, value, index=row_key)

  @property
  def _hermitian_pol_axis(self) -> int | None:
    if self._orientation is BaselineOrientation.HERMITIAN:
      return self._pol_axis
    return None

  def _flipped_cells(
    self, flipped: npt.NDArray[np.bool_] | None, key
  ) -> npt.NDArray[np.bool_] | None:
    """Returns the selected (time, baseline_id) cells
    that are stored in reversed orientation, or None if there are none,
    or the column is invariant under baseline reversal"""
    if flipped is None or self._orientation is BaselineOrientation.INVARIANT:
      return None
    flip = flipped[key[0]][:, key[1]]
    return flip if flip.any() else None

  def _orient(
    self,
    data: npt.NDArray,
    flip: npt.NDArray[np.bool_],
    requested: npt.NDArray[np.intp] | None = None,
    pol_union: npt.NDArray[np.intp] | None = None,
  ) -> npt.NDArray:
    """Converts the flipped cells of ``(time, baseline_id, ...)`` data,
    read in stored orientation, to the upper-triangular orientation.

    If the column has a polarization axis, ``data`` holds the
    correlations in ``pol_union`` along it, while the result holds
    the ``requested`` correlations.
    """
    if self._orientation is BaselineOrientation.ANTISYMMETRIC:
      data[flip] = -data[flip]
      return data

    assert self._orientation is BaselineOrientation.HERMITIAN

    if (pol_axis := self._hermitian_pol_axis) is None:
      flipped = data[flip]
    else:
      assert requested is not None and pol_union is not None
      assert self._pol_perm is not None
      partners = self._pol_perm[requested]
      present = partners >= 0
      # Unflipped cells take the requested correlations,
      # flipped cells the correlations measured on the reversed baseline
      partner_index = np.searchsorted(pol_union, np.where(present, partners, 0))
      flipped = np.take(data[flip], partner_index, axis=pol_axis - 1)
      data = np.take(data, np.searchsorted(pol_union, requested), axis=pol_axis)
      # Correlations without a partner cannot be reversed
      missing = (slice(None),) * (pol_axis - 1) + (~present,)
      flipped[missing] = self._default

    data[flip] = np.conj(flipped) if np.iscomplexobj(flipped) else flipped
    return data

  @property
  def transform(self) -> TransformerT | None:
    return self._transform

  @transform.setter
  def transform(self, value: TransformerT) -> None:
    self._transform = value


class BroadcastMSv2Array(MSv2Array):
  """Broadcasts a MAIN table MSv2 Column up to an
  MSv4 column. This can be inefficient for example,
  if multiple frequency chunks are read for the same
  ("time", "baseline_id") range as the same
  low resolution data can be read multiple times.

  However, this should be no worse than reading the
  data for a full resolution column.

  This is primarily useful for falling back to the
  WEIGHT column when WEIGHT_SPECTRUM is missing,
  SIGMA when SIGMA_SPECTRUM is missing, or
  FLAG_ROW if FLAG is missing.
  """

  __slots__ = ("_low_res_array", "_low_res_index")

  _low_res_array: MSv2Array
  _low_res_index: Tuple[slice | npt.NDArray | None, ...]

  def __init__(
    self,
    low_res_array: MSv2Array,
    low_res_index: Tuple[slice | npt.NDArray | None, ...],
    high_res_shape: Tuple[int, ...],
  ):
    super().__init__(high_res_shape, low_res_array.dtype)
    self._low_res_array = low_res_array
    self._low_res_index = low_res_index

  @property
  def transform(self) -> TransformerT | None:
    return self._low_res_array.transform

  @transform.setter
  def transform(self, value: TransformerT) -> None:
    self._low_res_array.transform = value

  def __getitem__(self, key) -> npt.NDArray:
    return explicit_indexing_adapter(
      key, self.shape, IndexingSupport.OUTER, self._getitem
    )

  def _getitem(self, key) -> npt.NDArray:
    # Read integer keys as unit slices and drop their dimensions afterwards
    int_axes = {i for i, k in enumerate(key) if isinstance(k, (int, np.integer))}
    key = tuple(
      slice(k % s, k % s + 1) if i in int_axes else k
      for i, (k, s) in enumerate(zip(key, self.shape))
    )
    squeeze = tuple(0 if i in int_axes else slice(None) for i in range(len(key)))
    expected_shape = tuple(slice_length(k, s, "read") for k, s in zip(key, self.shape))
    if reduce(mul, expected_shape, 1) == 0:
      return np.empty(expected_shape, dtype=self.dtype)[squeeze]
    low_res_key = tuple(k for i, k in zip(self._low_res_index, key) if i is not None)
    low_res_data = self._low_res_array.__getitem__(OuterIndexer(low_res_key))
    low_res_data = low_res_data[self._low_res_index]
    return np.broadcast_to(low_res_data, expected_shape)[squeeze]


class SubtableMSv2Array(MSv2Array):
  """Backend array reading a column of an MSv2 subtable keyed on
  ``(ANTENNA_ID, TIME)``, such as POINTING or SYSCAL. Columns are presented
  with ``(time, antenna)``, or ``(antenna, time)``, as the first dimensions.
  These are mapped onto subtable rows via a ``(time, antenna)`` grid of
  subtable row numbers, in which ``-1`` indicates a missing row."""

  __slots__ = (
    "_table_factory",
    "_grid_factory",
    "_column",
    "_default",
    "_read_dtype",
    "_leading_axes",
    "_antenna_first",
    "_column_axes",
    "_transform",
  )

  _table_factory: SubtableTableFactory
  _grid_factory: GriddedSubtableFactory
  _column: str
  _default: Any
  _read_dtype: npt.DTypeLike
  _leading_axes: int
  _antenna_first: bool
  _column_axes: Tuple[int, ...] | None
  _transform: TransformerT | None

  def __init__(
    self,
    table_factory: SubtableTableFactory,
    grid_factory: GriddedSubtableFactory,
    column: str,
    shape: Tuple[int, ...],
    dtype: npt.DTypeLike,
    default: Any,
    read_dtype: npt.DTypeLike | None = None,
    leading_axes: int = 0,
    antenna_first: bool = False,
    column_axes: Tuple[int, ...] | None = None,
    transform: TransformerT | None = None,
  ):
    """
    Args:
      table_factory: Factory producing the subtable.
      grid_factory: Factory producing the ``(time, antenna)`` row grid.
      column: Subtable column.
      shape: Shape of the array, starting with ``(time, antenna)``
        or ``(antenna, time)``.
      dtype: Data type of the array.
      default: Value of missing rows.
      read_dtype: Data type with which the column is read,
        if it differs from ``dtype``. ``transform`` should convert
        from ``read_dtype`` to ``dtype``.
      leading_axes: Number of leading column axes from which only
        the first element is read, e.g. the polynomial axis of
        POINTING::DIRECTION.
      antenna_first: If True, the array is presented
        with ``(antenna, time)`` as the first dimensions.
      column_axes: The column axis presented by each trailing dimension
        of the array, e.g. ``(1, 0)`` presents ``(chan, receptor)``
        column data as ``(receptor, chan)``. Defaults to column order.
      transform: Transform applied to the read data.
    """
    super().__init__(shape, np.dtype(dtype))
    self._table_factory = table_factory
    self._grid_factory = grid_factory
    self._column = column
    self._default = default
    self._read_dtype = dtype if read_dtype is None else read_dtype
    self._leading_axes = leading_axes
    self._antenna_first = antenna_first
    self._column_axes = column_axes
    self._transform = transform

    assert len(shape) >= 2, "(time, antenna) required"
    assert column_axes is None or sorted(column_axes) == list(range(len(shape) - 2))

  def __getitem__(self, key) -> npt.NDArray:
    return explicit_indexing_adapter(
      key, self.shape, IndexingSupport.OUTER, self._getitem
    )

  def _getitem(self, key) -> npt.NDArray:
    assert len(key) == len(self.shape)
    key, squeeze_axis = MainMSv2Array.promote_integer_dims(key)
    expected_shape = tuple(slice_length(k, s, "read") for k, s in zip(key, self.shape))
    if reduce(mul, expected_shape, 1) == 0:
      return np.empty(expected_shape, dtype=self.dtype)
    # Map the (time, antenna) coordinates onto subtable rows
    grid_rows = self._grid_factory.instance.rows
    grid_rows = grid_rows.T if self._antenna_first else grid_rows
    # Index each axis separately, as the key is an outer indexer
    rows = grid_rows[key[0]][:, key[1]]
    # Map the trailing dimensions onto column axes
    trailing_key, trailing_shape = key[2:], expected_shape[2:]
    if self._column_axes is not None:
      order = np.argsort(self._column_axes)
      trailing_key = tuple(trailing_key[i] for i in order)
      trailing_shape = tuple(trailing_shape[i] for i in order)
    # A row may occupy multiple grid cells, for example when it is valid
    # over multiple timesteps. Read each row once and then expand
    unique_rows, inverse = np.unique(rows.ravel(), return_inverse=True)
    leading = (slice(0, 1),) * self._leading_axes
    row_key = (unique_rows,) + leading + trailing_key
    row_shape = (unique_rows.size,) + (1,) * self._leading_axes + trailing_shape
    result = np.full(row_shape, self._default, dtype=self._read_dtype)
    self._table_factory.instance.getcol(self._column, row_key, result)
    result = result[inverse].reshape(rows.shape + trailing_shape)
    if self._column_axes is not None:
      result = result.transpose((0, 1) + tuple(2 + a for a in self._column_axes))
    result = result.squeeze(axis=squeeze_axis)
    return self._transform(result) if self._transform else result

  @property
  def transform(self) -> TransformerT | None:
    return self._transform

  @transform.setter
  def transform(self, value: TransformerT) -> None:
    self._transform = value
