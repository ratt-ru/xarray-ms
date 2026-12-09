import numpy as np
import numpy.testing as npt
import pyarrow as pa
import pytest
import xarray

from xarray_ms.backend.msv2.factories.phased_array import (
  REQUIRED_COLUMNS,
  _check_required_columns,
  _detect_element_layout,
)
from xarray_ms.errors import ColumnShapeImputationWarning, InvalidMeasurementSet

NANTENNA = 4
NRECEPTORS = 2

# Elements per antenna. A station with 3 elements makes ELEMENT_OFFSET
# ambiguous on its own, and one with NRECEPTORS elements ELEMENT_FLAG.
ELEMENT_COUNTS = {
  "varied": [1, 2, 3, 4],
  "all_three": [3] * NANTENNA,
  "all_nreceptors": [NRECEPTORS] * NANTENNA,
}


def expected_elements(num_elements, num_receptors, layout="element_last"):
  """Element offsets and flags written by the simulator, in the given layout:
  (3, num_elements) and (num_receptors, num_elements) for ``element_last``,
  (num_elements, 3) and (num_elements, num_receptors) for ``element_first``"""
  element = np.arange(num_elements)
  offset = np.stack([axis * 1000.0 + element for axis in range(3)])
  flag = np.stack([(element + receptor) % 2 == 1 for receptor in range(num_receptors)])
  if layout == "element_first":
    return offset.T, flag.T
  return offset, flag


@pytest.mark.parametrize(
  "simmed_ms",
  [
    {
      "name": f"phased_array_{layout}_{counts}.ms",
      "nantenna": NANTENNA,
      "phased_array": True,
      "phased_array_layout": layout,
      "phased_array_elements": ELEMENT_COUNTS[counts],
    }
    for layout in ("element_last", "element_first")
    for counts in ELEMENT_COUNTS
  ],
  ids=lambda p: p["name"].removesuffix(".ms"),
  indirect=True,
)
def test_phased_array_dataset(simmed_ms, request):
  element_counts = request.node.callspec.params["simmed_ms"]["phased_array_elements"]
  max_elements = max(element_counts)
  datatree = xarray.open_datatree(simmed_ms).load()
  partition = next(iter(datatree.children.values()))
  phased_array = partition["phased_array_xds"].dataset
  antenna = partition["antenna_xds"].dataset
  num_receptors = len(antenna.receptor_label)

  assert {
    dimension: phased_array.sizes[dimension]
    for dimension in (
      "antenna_name",
      "cartesian_pos_label_local",
      "cartesian_pos_label",
      "receptor_label",
      "element_id",
    )
  } == {
    "antenna_name": NANTENNA,
    "cartesian_pos_label_local": 3,
    "cartesian_pos_label": 3,
    "receptor_label": NRECEPTORS,
    "element_id": max_elements,
  }
  npt.assert_array_equal(phased_array.antenna_name, antenna.antenna_name)
  npt.assert_array_equal(phased_array.receptor_label, antenna.receptor_label)
  npt.assert_array_equal(phased_array.polarization_type, antenna.polarization_type)
  npt.assert_array_equal(phased_array.element_id, np.arange(max_elements))

  expected_coordinate_axes = np.stack(
    [(antenna_id + 1) * np.eye(3) for antenna_id in range(NANTENNA)]
  )
  expected_element_offsets = np.full(
    (NANTENNA, 3, max_elements), np.nan, dtype=np.float64
  )
  expected_element_flags = np.full(
    (NANTENNA, num_receptors, max_elements), True, dtype=bool
  )
  for antenna_id, num_elements in enumerate(element_counts):
    offset, flag = expected_elements(num_elements, num_receptors)
    expected_element_offsets[antenna_id, :, :num_elements] = offset
    expected_element_flags[antenna_id, :, :num_elements] = flag

  npt.assert_array_equal(
    phased_array["PHASED_ARRAY_ELEMENT_COUNT"],
    element_counts,
  )

  npt.assert_allclose(
    phased_array["PHASED_ARRAY_COORDINATE_AXES"],
    expected_coordinate_axes,
  )
  npt.assert_allclose(
    phased_array["PHASED_ARRAY_ELEMENT_OFFSET"],
    expected_element_offsets,
    equal_nan=True,
  )
  npt.assert_array_equal(
    phased_array["PHASED_ARRAY_ELEMENT_FLAG"],
    expected_element_flags,
  )

  assert phased_array.attrs == {"type": "phased_array"}
  assert phased_array["PHASED_ARRAY_COORDINATE_AXES"].attrs == {
    "units": "dimensionless",
    "type": "rotation_matrix",
  }
  assert phased_array["PHASED_ARRAY_ELEMENT_OFFSET"].attrs == {
    "frame": "ITRS",
    "units": "m",
    "type": "location",
    "coordinate_system": "topocentric",
    "origin": "ANTENNA_POSITION",
  }


def test_phased_array_dataset_is_absent_when_ms_table_absent(simmed_ms):
  datatree = xarray.open_datatree(simmed_ms).load()
  partition = next(iter(datatree.children.values()))
  assert "phased_array_xds" not in partition


def phased_array_table(cells):
  """A PHASED_ARRAY arrow table from (ELEMENT_OFFSET, ELEMENT_FLAG) cells"""
  return pa.table(
    {
      "ELEMENT_OFFSET": pa.array([offset.tolist() for offset, _ in cells]),
      "ELEMENT_FLAG": pa.array([flag.tolist() for _, flag in cells]),
    }
  )


@pytest.mark.parametrize("layout", ["element_last", "element_first"])
def test_element_layout_detection(layout):
  cells = [expected_elements(n, NRECEPTORS, layout) for n in (1, 2, 3, 4)]
  assert _detect_element_layout(phased_array_table(cells), NRECEPTORS) == layout


def test_element_layout_ambiguous_warns():
  # With 3 receptors, stations of 3 elements fit both layouts
  num_receptors = 3
  cells = [expected_elements(3, num_receptors)] * 2
  with pytest.warns(ColumnShapeImputationWarning, match="ambiguous"):
    layout = _detect_element_layout(phased_array_table(cells), num_receptors)
  assert layout == "element_last"


def test_element_layout_ambiguous_rows_settled_by_other_rows():
  # The first row fits both layouts, the second only element_first
  num_receptors = 3
  cells = [
    expected_elements(3, num_receptors, "element_first"),
    expected_elements(4, num_receptors, "element_first"),
  ]
  assert _detect_element_layout(phased_array_table(cells), num_receptors) == (
    "element_first"
  )


def test_element_layout_mixed_rows_raise():
  cells = [
    expected_elements(4, NRECEPTORS, "element_last"),
    expected_elements(4, NRECEPTORS, "element_first"),
  ]
  with pytest.raises(InvalidMeasurementSet, match="row 1"):
    _detect_element_layout(phased_array_table(cells), NRECEPTORS)


def test_element_layout_unknown_shape_raises():
  offset, _ = expected_elements(4, NRECEPTORS)
  # ELEMENT_FLAG with the wrong number of receptors
  _, flag = expected_elements(4, NRECEPTORS + 3)
  with pytest.raises(InvalidMeasurementSet, match="row 0"):
    _detect_element_layout(phased_array_table([(offset, flag)]), NRECEPTORS)


def test_required_columns_present():
  table = pa.table({c: pa.array([1]) for c in REQUIRED_COLUMNS})
  _check_required_columns(table)


@pytest.mark.parametrize("missing", REQUIRED_COLUMNS)
def test_required_column_missing_raises(missing):
  table = pa.table({c: pa.array([1]) for c in REQUIRED_COLUMNS if c != missing})
  with pytest.raises(InvalidMeasurementSet, match=missing):
    _check_required_columns(table)
