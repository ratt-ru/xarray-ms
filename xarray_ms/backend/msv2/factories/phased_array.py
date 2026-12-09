import warnings
from typing import List, Literal, Set, Tuple

import numpy as np
import numpy.typing as npt
import pyarrow as pa
from xarray import DataArray, Dataset, Variable

from xarray_ms.backend.msv2.antenna_selection import PartitionAntennaSelection
from xarray_ms.backend.msv2.factories.core import DatasetFactory
from xarray_ms.backend.msv2.measures_encoders import MSv2CoderFactory
from xarray_ms.errors import ColumnShapeImputationWarning, InvalidMeasurementSet

PhasedArrayLayout = Literal["element_last", "element_first"]
"""Cell layouts of PHASED_ARRAY::ELEMENT_OFFSET and ELEMENT_FLAG,
in numpy (C) order, i.e. reversed with respect to casacore:

- ``"element_last"``: (3, num_elements) and (num_receptors, num_elements),
  written by OSKAR <= 2.12 and DP3
- ``"element_first"``: (num_elements, 3) and (num_elements, num_receptors),
  written by OSKAR >= 2.13, following the MSv3 draft
  ([3, num_elements] in casacore order)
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

    # Decide the element layout from the whole table, before taking the
    # partition's rows, so that every partition agrees on it.
    num_receptors = len(receptor_label)
    layout = _detect_element_layout(phased_array, num_receptors)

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
    # as (3, num_elements) per station
    offset_cells = _cells_as_2d_arrays(phased_array, "ELEMENT_OFFSET", layout)
    element_count = np.array([cell.shape[1] for cell in offset_cells], dtype=np.int32)
    element_offset = _stack_padded(offset_cells, fill_value=np.nan)
    element_offset_var = Variable(
      dims=("antenna_name", "cartesian_pos_label_local", "element_id"),
      data=element_offset,
      attrs={"coordinate_system": "topocentric", "origin": "ANTENNA_POSITION"},
    )
    max_elements_per_station = element_offset.shape[-1]

    # Element flags, as (num_receptors, num_elements) per station
    flag_cells = _cells_as_2d_arrays(phased_array, "ELEMENT_FLAG", layout)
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


def _cell_shape(cell: pa.ListScalar) -> Tuple[int, int]:
  """Return the (outer, inner) shape of a 2D PHASED_ARRAY cell.

  A cell is the value of one column in one row (one station). arcae
  returns a 2D cell as a list of lists, so its shape is the number of
  inner lists and the length of the first one.

  Parameters
  ----------
  cell : pa.ListScalar
    The list-of-lists cell to measure.

  Returns
  -------
  Tuple[int, int]
    The (outer, inner) shape of the cell.
  """
  # arcae builds each cell from a regular casacore array, so its inner
  # lists are never null and the first one gives the inner length
  return len(cell), len(cell[0])


def _detect_element_layout(
  phased_array: pa.Table, num_receptors: int
) -> PhasedArrayLayout:
  """Decide the element layout of the PHASED_ARRAY table.

  ``ELEMENT_OFFSET`` alone is ambiguous for stations with 3 elements,
  and ``ELEMENT_FLAG`` alone for stations with ``num_receptors`` elements,
  so both columns are checked together. One layout is decided for the
  whole table, as a table is written by a single writer.

  Parameters
  ----------
  phased_array : pa.Table
    The whole PHASED_ARRAY table.
  num_receptors : int
    The number of receptors per station.

  Returns
  -------
  PhasedArrayLayout
    The element layout of the table. ``"element_last"`` if both
    layouts fit every row, with a :class:`ColumnShapeImputationWarning`.

  Raises
  ------
  InvalidMeasurementSet
    If no single layout fits every row.
  """
  offset_column = phased_array["ELEMENT_OFFSET"]
  flag_column = phased_array["ELEMENT_FLAG"]
  num_cartesian_pos_label_local = len(CARTESIAN_POS_LABEL_LOCAL)
  candidates: Set[PhasedArrayLayout] = {"element_last", "element_first"}

  for row in range(len(phased_array)):
    offset_outer, offset_inner = _cell_shape(offset_column[row])
    flag_outer, flag_inner = _cell_shape(flag_column[row])
    row_candidates: Set[PhasedArrayLayout] = set()
    # (3, num_elements) and (num_receptors, num_elements)
    if (
      offset_outer == num_cartesian_pos_label_local
      and flag_outer == num_receptors
      and offset_inner == flag_inner
    ):
      row_candidates.add("element_last")
    # (num_elements, 3) and (num_elements, num_receptors)
    if (
      offset_inner == num_cartesian_pos_label_local
      and flag_inner == num_receptors
      and offset_outer == flag_outer
    ):
      row_candidates.add("element_first")
    candidates &= row_candidates

    if not candidates:
      raise InvalidMeasurementSet(
        "Unable to determine the element layout of the PHASED_ARRAY table "
        f"with {num_receptors} receptors: row {row} has an ELEMENT_OFFSET "
        f"of shape {(offset_outer, offset_inner)} and an ELEMENT_FLAG of shape "
        f"{(flag_outer, flag_inner)}, which do not match the layout of the "
        "other rows, or either of (3, num_elements) and "
        f"({num_receptors}, num_elements), or (num_elements, 3) and "
        f"(num_elements, {num_receptors})"
      )

  if len(candidates) == 2:
    warnings.warn(
      "The element layout of the PHASED_ARRAY table is ambiguous, "
      f"as every station has 3 elements and {num_receptors} receptors. "
      "Assuming ELEMENT_OFFSET is (3, num_elements) and "
      "ELEMENT_FLAG is (num_receptors, num_elements)",
      ColumnShapeImputationWarning,
    )
    return "element_last"

  return candidates.pop()


def _cells_as_2d_arrays(
  phased_array: pa.Table, column: str, layout: PhasedArrayLayout
) -> List[npt.NDArray]:
  """Convert each ELEMENT_OFFSET or ELEMENT_FLAG cell into a 2D array
  of shape (middle_dim, num_elements), transposing the ``element_first`` layout.

  Parameters
  ----------
  phased_array : pa.Table
    The PHASED_ARRAY rows of the partition.
  column : str
    The column to convert: ``"ELEMENT_OFFSET"`` or ``"ELEMENT_FLAG"``.
  layout : PhasedArrayLayout
    The element layout of the table.

  Returns
  -------
  List[npt.NDArray]
    One array per row (station), of shape (middle_dim, num_elements),
    where middle_dim is 3 for ELEMENT_OFFSET and num_receptors for ELEMENT_FLAG.
  """
  import pyarrow.compute as pac

  cells = []
  for cell in phased_array[column]:
    shape = _cell_shape(cell)
    array = pac.list_flatten(cell, recursive=True).to_numpy().reshape(shape)
    cells.append(array.T if layout == "element_first" else array)
  return cells


def _stack_padded(cells: List[npt.NDArray], fill_value) -> npt.NDArray:
  """Stack num_stations arrays, each of shape (middle_dim, num_elements),
  where num_elements varies per station, into a
  (num_stations, middle_dim, max_nelements) array padded with ``fill_value``.

  Parameters
  ----------
  cells : List[npt.NDArray]
    One array per station, of shape (middle_dim, num_elements).
  fill_value
    The value padding the elements a station does not have.

  Returns
  -------
  npt.NDArray
    The stacked array, of shape (num_stations, middle_dim, max_nelements).
  """
  num_stations = len(cells)
  middle_dim = cells[0].shape[0]
  max_elements = max(cell.shape[1] for cell in cells)
  result = np.full((num_stations, middle_dim, max_elements), fill_value)
  for i, cell in enumerate(cells):
    result[i, :, : cell.shape[1]] = cell
  return result
