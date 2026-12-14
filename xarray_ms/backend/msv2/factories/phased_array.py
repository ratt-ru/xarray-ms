import warnings
from typing import List, Literal, Set, Tuple

import numpy as np
import numpy.typing as npt
import pyarrow as pa
from rarg_python_patterns.multiton import Multiton
from xarray import DataArray, Dataset, Variable

from xarray_ms.backend.msv2.antenna_selection import PartitionAntennaSelection
from xarray_ms.backend.msv2.factories.core import DatasetFactory
from xarray_ms.backend.msv2.measures_encoders import MSv2CoderFactory
from xarray_ms.backend.msv2.structure import SubtableFactory
from xarray_ms.errors import ColumnShapeImputationWarning, InvalidMeasurementSet

PhasedArrayLayout = Literal["element_last", "element_first"]
"""Cell layouts of PHASED_ARRAY::ELEMENT_OFFSET and ELEMENT_FLAG,
in numpy (C) order, i.e. reversed with respect to casacore:

- ``"element_last"``: (3, nelements) and (nreceptors, nelements),
  written by OSKAR <= 2.12 and DP3
- ``"element_first"``: (nelements, 3) and (nelements, nreceptors),
  written by OSKAR >= 2.13, following the MSv3 draft
  ([3, nelements] in casacore order)
"""

CARTESIAN_POS_LABEL_LOCAL = ["p", "q", "r"]
"""Labels of the MSv4 cartesian_pos_label_local dimension: the local
station frame axes of ELEMENT_OFFSET and COORDINATE_AXES"""

CARTESIAN_POS_LABEL = ["x", "y", "z"]
"""Labels of the MSv4 cartesian_pos_label dimension: the global
frame axes of COORDINATE_AXES"""

REQUIRED_COLUMNS = ["ANTENNA_ID", "COORDINATE_AXES", "ELEMENT_OFFSET", "ELEMENT_FLAG"]
"""PHASED_ARRAY columns read into phased_array_xds"""


class PhasedArrayFactory(DatasetFactory):
  """Factory class for generating the phased_array_xds dataset
  for a partition of the Measurement Set"""

  def get_dataset(
    self,
    selection: PartitionAntennaSelection,
    receptor_label: DataArray,
    polarization_type: DataArray,
  ) -> Dataset | None:
    """Generate the phased_array_xds dataset for a partition of the Measurement Set.

    Parameters
    ----------
    selection : PartitionAntennaSelection
        The partition-specific antenna and feed selection shared with antenna_xds.
    receptor_label : DataArray
        The receptor labels for the phased array, extracted from the ANTENNA table
        subset relevant to the partition.
    polarization_type : DataArray
        The polarization types for the phased array, extracted from the ANTENNA table
        subset relevant to the partition.

    Returns
    -------
    Dataset | None
        An xarray Dataset containing the phased array information for the specified
        partition, or None if the PHASED_ARRAY subtable is not present.
    """
    import pyarrow.compute as pac

    phased_array = self._subtable_factories["PHASED_ARRAY"].instance

    # MS does not contain the optional PHASED_ARRAY subtable,
    # or it is empty -- happens for some OSKAR SKA Mid simulations.
    if phased_array is None or len(phased_array) == 0:
      return None

    _check_required_columns(phased_array)

    # The layout is decided once per table, from the shapes of every row,
    # so that every partition agrees on it (and any warning fires once).
    # The receptor count of this partition is checked separately below.
    layout = _element_layout(self._subtable_factories["PHASED_ARRAY"])
    nreceptors = len(receptor_label)

    # Take the row subset that corresponds to the selected antenna_ids, but
    # match the order of the selection, NOT the order of the PHASED_ARRAY table.
    # The antenna_name coordinate of phased_array_xds must be aligned with
    # that of antenna_xds.
    phased_array_antenna_ids = phased_array["ANTENNA_ID"].to_numpy()

    if not set(selection.antenna_ids).issubset(set(phased_array_antenna_ids)):
      raise InvalidMeasurementSet(
        f"PHASED_ARRAY table does not contain all antenna_ids "
        f"for partition {self._partition_key}. "
        f"antenna_ids in PHASED_ARRAY: {phased_array_antenna_ids.tolist()}, "
        f"antenna_ids in partition: {selection.antenna_ids.tolist()}"
      )

    mapping_antenna_row = {
      antenna_id: row_index
      for row_index, antenna_id in enumerate(phased_array_antenna_ids)
    }
    row_indices = [
      mapping_antenna_row[antenna_id] for antenna_id in selection.antenna_ids
    ]
    phased_array = phased_array.take(row_indices)

    if len(phased_array) == 0:
      raise InvalidMeasurementSet(
        f"No entries were found in PHASED_ARRAY matching "
        f"antenna_ids = {selection.antenna_ids.tolist()}"
      )

    # Coordinate axes
    coordinate_axes = (
      pac.list_flatten(phased_array["COORDINATE_AXES"], recursive=True)
      .to_numpy()
      .reshape(-1, len(CARTESIAN_POS_LABEL_LOCAL), len(CARTESIAN_POS_LABEL))
    )
    coordinate_axes_var = Variable(
      dims=("antenna_name", "cartesian_pos_label_local", "cartesian_pos_label"),
      data=coordinate_axes,
    )

    # Element offsets from their respective station positions,
    # as (3, nelements) per station
    offset_cells = _cells_as_2d_arrays(
      phased_array, "ELEMENT_OFFSET", layout, len(CARTESIAN_POS_LABEL_LOCAL)
    )
    element_count = np.array([cell.shape[1] for cell in offset_cells], dtype=np.int32)
    element_offset = _stack_padded(offset_cells, fill_value=np.nan)
    element_offset_var = Variable(
      dims=("antenna_name", "cartesian_pos_label_local", "element_id"),
      data=element_offset,
      attrs={"coordinate_system": "topocentric", "origin": "ANTENNA_POSITION"},
    )
    max_elements_per_station = element_offset.shape[-1]

    # Element flags, as (nreceptors, nelements) per station
    flag_cells = _cells_as_2d_arrays(phased_array, "ELEMENT_FLAG", layout, nreceptors)
    element_flag = _stack_padded(flag_cells, fill_value=True)
    element_flag = element_flag.astype(bool)  # uint8 is not schema-compliant

    element_flag_var = Variable(
      dims=("antenna_name", "receptor_label", "element_id"),
      data=element_flag,
    )

    coder_factory = MSv2CoderFactory.from_arrow_table(phased_array)

    data_vars = {
      "PHASED_ARRAY_COORDINATE_AXES": coder_factory.create("COORDINATE_AXES").decode(
        coordinate_axes_var
      ),
      "PHASED_ARRAY_ELEMENT_OFFSET": coder_factory.create("ELEMENT_OFFSET").decode(
        element_offset_var
      ),
      "PHASED_ARRAY_ELEMENT_FLAG": coder_factory.create("ELEMENT_FLAG").decode(
        element_flag_var
      ),
      "PHASED_ARRAY_ELEMENT_COUNT": Variable(
        dims=("antenna_name",),
        data=element_count,
      ),
    }

    # Hardcoding every attribute according to the MSv4 schema
    data_vars["PHASED_ARRAY_COORDINATE_AXES"].attrs = {
      "units": "dimensionless",
      "type": "rotation_matrix",
    }

    coords = {
      "antenna_name": selection.antenna_names,
      "receptor_label": receptor_label,
      "polarization_type": polarization_type,
      "cartesian_pos_label": CARTESIAN_POS_LABEL,
      "cartesian_pos_label_local": CARTESIAN_POS_LABEL_LOCAL,
      "element_id": np.arange(max_elements_per_station),
    }

    return Dataset(
      data_vars=data_vars,
      coords=coords,
      attrs={"type": "phased_array"},
    )


def _check_required_columns(phased_array: pa.Table) -> None:
  """Check that the PHASED_ARRAY table has every column in
  :data:`REQUIRED_COLUMNS`.

  Parameters
  ----------
  phased_array : pa.Table
    The whole PHASED_ARRAY table.

  Raises
  ------
  InvalidMeasurementSet
    If any required column is missing.
  """
  missing = [c for c in REQUIRED_COLUMNS if c not in phased_array.column_names]
  if missing:
    raise InvalidMeasurementSet(f"PHASED_ARRAY table is missing the columns {missing}")


def _cell_shape(cell: pa.ListScalar, column: str, row: int) -> Tuple[int, int | None]:
  """Return the (outer, inner) shape of a 2D PHASED_ARRAY cell.

  A cell is the value of one column in one row (one station). arcae
  returns a 2D cell as a list of lists, so its shape is the number of
  inner lists and the length of the first one. For example, an
  ``ELEMENT_OFFSET`` cell ``[[x0, x1], [y0, y1], [z0, z1]]`` has shape (3, 2).

  An empty cell (no inner lists) has no first inner list to measure. Its
  inner length then comes from the arrow type if that is a fixed-size list,
  and is ``None`` (unknown) otherwise. This happens for a station with
  zero elements in the ``element_first`` layout.

  Parameters
  ----------
  cell : pa.ListScalar
    The list-of-lists cell to measure.
  column : str
    The column of the cell, for error messages.
  row : int
    The row of the cell, for error messages.

  Returns
  -------
  Tuple[int, int | None]
    The (outer, inner) shape of the cell.

  Raises
  ------
  InvalidMeasurementSet
    If the cell, or its first inner list, is null.
  """
  if not cell.is_valid:
    raise InvalidMeasurementSet(f"PHASED_ARRAY::{column} is undefined in row {row}")

  if len(cell) == 0:
    inner_type = cell.type.value_type
    if pa.types.is_fixed_size_list(inner_type):
      return 0, inner_type.list_size
    return 0, None

  # arcae builds each cell from a regular casacore array,
  # so the first inner list gives the inner length of every one
  first = cell[0]
  if not first.is_valid:
    raise InvalidMeasurementSet(
      f"PHASED_ARRAY::{column} in row {row} has an undefined inner list"
    )
  return len(cell), len(first)


def _element_layout(phased_array_factory: SubtableFactory) -> PhasedArrayLayout:
  """Return the element layout of the PHASED_ARRAY table, detecting it
  once per table: every partition of a Measurement Set shares the
  ``phased_array_factory``, so they share the cached layout too.

  Parameters
  ----------
  phased_array_factory : SubtableFactory
    The factory producing the whole PHASED_ARRAY table.

  Returns
  -------
  PhasedArrayLayout
    The element layout, from :func:`_detect_element_layout`.
  """
  return Multiton(_detect_factory_element_layout, phased_array_factory).instance


def _detect_factory_element_layout(
  phased_array_factory: SubtableFactory,
) -> PhasedArrayLayout:
  """:class:`Multiton` factory function for :func:`_element_layout`"""
  return _detect_element_layout(phased_array_factory.instance)


def _detect_element_layout(phased_array: pa.Table) -> PhasedArrayLayout:
  """Decide the element layout of the PHASED_ARRAY table from the
  shapes of its ``ELEMENT_OFFSET`` and ``ELEMENT_FLAG`` cells.

  The two columns share the element axis, and ``ELEMENT_OFFSET`` has
  3 on the other one, so the layout follows from the cell shapes alone,
  independent of the receptor count of any partition. ``ELEMENT_OFFSET``
  alone is ambiguous for stations with 3 elements, so both columns are
  checked together. Only a station with 3 elements and 3 receptors,
  i.e. two (3, 3) cells, fits both layouts. One layout is decided for
  the whole table, as a table is written by a single writer.

  Parameters
  ----------
  phased_array : pa.Table
    The whole PHASED_ARRAY table.

  Returns
  -------
  PhasedArrayLayout
    The element layout of the table. ``"element_last"`` if both
    layouts fit every row, with a :class:`ColumnShapeImputationWarning`.

  Raises
  ------
  InvalidMeasurementSet
    If no single layout fits every row, or a cell is null.
  """
  offset_column = phased_array["ELEMENT_OFFSET"]
  flag_column = phased_array["ELEMENT_FLAG"]
  ncartesian = len(CARTESIAN_POS_LABEL_LOCAL)
  candidates: Set[PhasedArrayLayout] = {"element_last", "element_first"}

  for row in range(len(phased_array)):
    offset_outer, offset_inner = _cell_shape(offset_column[row], "ELEMENT_OFFSET", row)
    flag_outer, flag_inner = _cell_shape(flag_column[row], "ELEMENT_FLAG", row)
    row_candidates: Set[PhasedArrayLayout] = set()
    # (3, nelements) and (nreceptors, nelements)
    if offset_outer == ncartesian and offset_inner == flag_inner:
      row_candidates.add("element_last")
    # (nelements, 3) and (nelements, nreceptors). The inner length of an
    # empty (zero element) cell is unknown if the column is variably shaped
    if offset_outer == flag_outer and offset_inner in (ncartesian, None):
      row_candidates.add("element_first")
    candidates &= row_candidates

    if not candidates:
      raise InvalidMeasurementSet(
        "Unable to determine the element layout of the PHASED_ARRAY table: "
        f"row {row} has an ELEMENT_OFFSET of shape {(offset_outer, offset_inner)} "
        f"and an ELEMENT_FLAG of shape {(flag_outer, flag_inner)}, "
        "which do not match the layout of the other rows, or either of "
        "(3, nelements) and (nreceptors, nelements), "
        "or (nelements, 3) and (nelements, nreceptors)"
      )

  if len(candidates) == 2:
    warnings.warn(
      "The element layout of the PHASED_ARRAY table is ambiguous, "
      "as every station has 3 elements and 3 receptors. "
      "Assuming ELEMENT_OFFSET is (3, nelements) and "
      "ELEMENT_FLAG is (nreceptors, nelements)",
      ColumnShapeImputationWarning,
    )
    return "element_last"

  return candidates.pop()


def _cells_as_2d_arrays(
  phased_array: pa.Table, column: str, layout: PhasedArrayLayout, middle_dim: int
) -> List[npt.NDArray]:
  """Convert each ELEMENT_OFFSET or ELEMENT_FLAG cell into a 2D array
  of shape (middle_dim, nelements), transposing the ``element_first`` layout.

  Parameters
  ----------
  phased_array : pa.Table
    The PHASED_ARRAY rows of the partition.
  column : str
    The column to convert: ``"ELEMENT_OFFSET"`` or ``"ELEMENT_FLAG"``.
  layout : PhasedArrayLayout
    The element layout of the table.
  middle_dim : int
    The expected non-element dimension of each cell:
    3 for ELEMENT_OFFSET and nreceptors for ELEMENT_FLAG.

  Returns
  -------
  List[npt.NDArray]
    One array per row (station), of shape (middle_dim, nelements).

  Raises
  ------
  InvalidMeasurementSet
    If a cell does not have ``middle_dim`` on its non-element dimension,
    e.g. an ELEMENT_FLAG whose receptor count differs from the partition's FEED.
  """
  import pyarrow.compute as pac

  antenna_ids = phased_array["ANTENNA_ID"].to_numpy()
  cells = []
  for row, cell in enumerate(phased_array[column]):
    outer, inner = _cell_shape(cell, column, row)
    # Only an empty cell has an unknown inner length
    shape = (outer, middle_dim if inner is None else inner)
    array = pac.list_flatten(cell, recursive=True).to_numpy(zero_copy_only=False)
    array = array.reshape(shape)
    if layout == "element_first":
      array = array.T
    if array.shape[0] != middle_dim:
      raise InvalidMeasurementSet(
        f"PHASED_ARRAY::{column} of antenna {antenna_ids[row]} has shape {shape}, "
        f"which does not have {middle_dim} on its non-element dimension "
        f"in the {layout} layout"
      )
    cells.append(array)
  return cells


def _stack_padded(cells: List[npt.NDArray], fill_value) -> npt.NDArray:
  """Stack nstations arrays, each of shape (middle_dim, nelements),
  where nelements varies per station, into a
  (nstations, middle_dim, max_nelements) array padded with ``fill_value``.

  Parameters
  ----------
  cells : List[npt.NDArray]
    One array per station, of shape (middle_dim, nelements).
  fill_value
    The value padding the elements a station does not have.

  Returns
  -------
  npt.NDArray
    The stacked array, of shape (nstations, middle_dim, max_nelements).
  """
  nstations = len(cells)
  middle_dim = cells[0].shape[0]
  max_nelements = max(cell.shape[1] for cell in cells)
  result = np.full((nstations, middle_dim, max_nelements), fill_value)
  for i, cell in enumerate(cells):
    result[i, :, : cell.shape[1]] = cell
  return result
