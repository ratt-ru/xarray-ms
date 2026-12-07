import pytest
import xarray

SIMMED_MS = {
  "name": "processing_set.ms",
  "data_description": [(8, ["XX", "XY", "YX", "YY"]), (4, ["RR", "LL"])],
}


@pytest.mark.filterwarnings("ignore:.*?matched multiple partitions")
# The third-party accessors under test still use the deprecated DataTree.ds
@pytest.mark.filterwarnings("ignore:DataTree.ds is deprecated:FutureWarning")
@pytest.mark.parametrize("simmed_ms", [SIMMED_MS], indirect=True)
def test_measurement_set_accessors(simmed_ms):
  """Data groups resolve their field_and_source dataset from the partition node"""
  pytest.importorskip("xradio.measurement_set")

  with xarray.open_datatree(simmed_ms) as dt:
    assert len(dt.children) == 2

    for node in dt.children.values():
      for name in node.attrs["data_groups"]:
        fns = node.xr_ms.get_field_and_source_xds(name)
        assert fns.attrs["type"] == "field_and_source"

      info = node.xr_ms.get_partition_info()
      assert info["field_name"] == ["FIELD-0"]
      assert info["source_name"] == ["SOURCE-0"]


@pytest.mark.filterwarnings("ignore:.*?matched multiple partitions")
# The third-party accessors under test still use the deprecated DataTree.ds
@pytest.mark.filterwarnings("ignore:DataTree.ds is deprecated:FutureWarning")
@pytest.mark.parametrize("simmed_ms", [SIMMED_MS], indirect=True)
def test_processing_set_summary(simmed_ms):
  """The processing set summary describes each partition"""
  pytest.importorskip("xradio.measurement_set")
  pytest.importorskip("astropy")

  with xarray.open_datatree(simmed_ms) as dt:
    summary = dt.xr_ps.summary()
    assert sorted(summary["name"]) == sorted(dt.children)
