import dataclasses
import os
import tempfile
import typing
from collections.abc import Callable
from itertools import product
from typing import (
  Any,
  Dict,
  Generator,
  List,
  Literal,
  Tuple,
)

import numpy as np
import numpy.typing as npt
from arcae.lib.arrow_tables import Table, ms_descriptor

from xarray_ms.backend.msv2.factories.phased_array import PhasedArrayLayout
from xarray_ms.casa_types import DataDescArgType, DataDescription, Feed

# First of February 2023
FIRST_FEB_2023_MJDS = 2459976.50000 * 86400

# Default simulation parameters
DEFAULT_SIM_PARAMS = {"ntime": 5, "data_description": [(8, ["XX", "XY", "YX", "YY"])]}

# Standard DATA Columns
STANDARD_DATA_COLUMNS = {
  "DATA": {
    "_c_order": True,
    "comment": "DATA column",
    "dataManagerGroup": "StandardStMan",
    "dataManagerType": "StandardStMan",
    "keywords": {},
    "maxlen": 0,
    "ndim": 2,
    "option": 0,
    # 'shape': ...,  # Variably shaped
    "valueType": "COMPLEX",
  },
  "WEIGHT_SPECTRUM": {
    "_c_order": True,
    "comment": "WEIGHT_SPECTRUM column",
    "dataManagerGroup": "StandardStMan",
    "dataManagerType": "StandardStMan",
    "keywords": {},
    "maxlen": 0,
    "ndim": 2,
    "option": 0,
    # 'shape': ...,  # Variably shaped
    "valueType": "FLOAT",
  },
}


@dataclasses.dataclass
class PartitionDescriptor:
  """
  Describes a partition of data to be simulated, mostly containing
  value ranges for the Measurement Set indexing columns.
  These ranges are broadcast against each other to form the
  full Measurement Set index for the partition. So for e.g.
  they could be:

  .. code-block:: python

      desc = PartitionDescriptor(
          DATA_DESC_ID=[0],
          OBSERVATION_ID=[0, 1, 2],
          FIELD_ID=[0, 1],
          ...
      )
  """

  DATA_DESC_ID: npt.NDArray[np.int32]
  PROCESSOR_ID: npt.NDArray[np.int32]
  OBSERVATION_ID: npt.NDArray[np.int32]
  FIELD_ID: npt.NDArray[np.int32]
  ANTENNA1: npt.NDArray[np.int32]
  ANTENNA2: npt.NDArray[np.int32]
  FEED1: npt.NDArray[np.int32]
  FEED2: npt.NDArray[np.int32]
  TIME: npt.NDArray[np.float64]
  data_description: DataDescription
  feed_map: Dict[Tuple[str], Feed]

  chunk_id: int
  simulate_data: bool = False
  auto_corrs: bool = True
  dump_rate: float = 8.0


DDIDArgType = List[Tuple[npt.NDArray[np.float64], List[str]]]
PartitionDataType = Dict[str, Tuple[Tuple[str, ...], npt.NDArray]]
ChunkDescriptorTransformerT = Callable[[PartitionDescriptor], PartitionDescriptor]
DataTransformerT = Callable[[PartitionDescriptor, PartitionDataType], PartitionDataType]


class MSStructureSimulator:
  """
  Simulates the a Measurement Set with a valid indexing schema for both
  the main table and subtables. Other data is generated with ramp functions.

  This simulator is suitable for generating small test datasets and should
  not be used for large or real data.
  """

  ntime: int
  nantenna: int
  nfield: int
  nproc: int
  nstate: int
  auto_corrs: bool
  phased_array: bool
  phased_array_layout: PhasedArrayLayout
  phased_array_elements: List[int] | None
  pointing: bool
  syscal: bool
  weather: Literal["antenna", "station"] | None
  dump_rate: float
  time_chunks: int
  time_start: float
  partition_names: List[str]
  partition_indices: npt.NDArray[np.int32]
  simulate_data: bool
  table_desc: Dict[str, Any]
  model: Dict[str, Any]
  data_description: DataDescription
  transform_chunk_desc: ChunkDescriptorTransformerT | None
  transform_data: DataTransformerT | None

  def __init__(
    self,
    ntime: int,
    time_chunks: int = 10,
    dump_rate: float = 8,
    time_start: float = FIRST_FEB_2023_MJDS,
    nobs: int = 1,
    nfield: int = 1,
    nstate: int = 1,
    nproc: int = 1,
    nantenna: int = 3,
    data_description: DataDescArgType | None = None,
    partition: Tuple[str, ...] = (
      "PROCESSOR_ID",
      "OBSERVATION_ID",
      "FIELD_ID",
      "DATA_DESC_ID",
    ),
    auto_corrs: bool = True,
    pointing: bool = False,
    syscal: bool = False,
    weather: Literal["antenna", "station"] | None = None,
    simulate_data: bool = True,
    phased_array: bool = False,
    phased_array_layout: PhasedArrayLayout = "element_last",
    phased_array_elements: List[int] | None = None,
    table_desc: Dict[str, Any] | None = None,
    transform_chunk_desc: ChunkDescriptorTransformerT | None = None,
    transform_data: DataTransformerT | None = None,
  ):
    assert ntime >= 1
    assert time_chunks > 0
    assert dump_rate > 0
    assert nobs >= 1
    assert nfield >= 1
    assert nantenna >= 1
    assert nproc >= 1

    self.data_description = DataDescription.from_spw_corr_pairs(data_description)
    self.feeds = self.data_description.polarisation_set().feed_map()

    # Generate antenna1 and antenna2 from a range of antenna ids
    antenna_id = np.arange(nantenna, dtype=np.int32)
    antenna_square = antenna_id - antenna_id[:, None]
    ant1, ant2 = np.triu_indices_from(antenna_square, 0 if auto_corrs else 1)
    ant1, ant2 = ant1.astype(np.int32), ant2.astype(np.int32)

    # Generate feed1 and feed2 from a range of feed ids
    feed_id = np.arange(self.nfeed, dtype=np.int32)
    feed_square = feed_id - feed_id[:, None]
    feed1, feed2 = np.triu_indices_from(feed_square, 0)
    feed1, feed2 = feed1.astype(np.int32), feed2.astype(np.int32)

    valid_partitions = {
      "PROCESSOR_ID": np.arange(nproc, dtype=np.int32),
      "OBSERVATION_ID": np.arange(nobs, dtype=np.int32),
      "FIELD_ID": np.arange(nfield, dtype=np.int32),
      "DATA_DESC_ID": np.arange(len(self.data_description), dtype=np.int32),
      "ANTENNA1": ant1,
      "ANTENNA2": ant2,
      "FEED1": feed1,
      "FEED2": feed2,
    }

    try:
      partition_indices = [(p, valid_partitions[p]) for p in partition]
    except KeyError as e:
      raise ValueError(f"{e} is not a valid partitioning index") from e

    bp_names, bp_indices = zip(*partition_indices)
    cbp_names = typing.cast(List[str], bp_names)
    cbp_indices = typing.cast(List[npt.NDArray[np.int32]], bp_indices)
    bcbp_indices = typing.cast(
      npt.NDArray, self.broadcast_partition_indices(cbp_indices)
    )

    self.ntime = ntime
    self.nantenna = nantenna
    self.nfield = nfield
    self.nobs = nobs
    self.nstate = nstate
    self.nproc = nproc
    self.auto_corrs = auto_corrs
    self.pointing = pointing
    self.syscal = syscal
    self.weather = weather
    self.phased_array = phased_array
    self.phased_array_layout = phased_array_layout
    self.phased_array_elements = phased_array_elements
    self.dump_rate = dump_rate
    self.time_chunks = time_chunks
    self.time_start = time_start
    self.simulate_data = simulate_data
    self.table_desc = STANDARD_DATA_COLUMNS if table_desc is None else table_desc
    self.partition_names = cbp_names
    self.partition_indices = bcbp_indices
    self.transform_chunk_desc = transform_chunk_desc
    self.transform_data = transform_data
    self.model = {
      "data_description": self.data_description,
      "feed_map": self.feeds,
      "dump_rate": dump_rate,
      **valid_partitions,
    }

  @property
  def nfeed(self) -> int:
    return len(self.feeds)

  def simulate_ms(self, output_ms: str) -> None:
    """Simulate data into the given measurement set name"""

    # Generate descriptors, create simulated data from the descriptors
    # and write simulated data to the main Measurement Set
    table_desc = {**ms_descriptor("MAIN"), **STANDARD_DATA_COLUMNS, **self.table_desc}
    table_desc["UVW"]["keywords"]["MEASINFO"]["Ref"] = "J2000"
    for c in table_desc.pop("__remove_columns__", []):
      table_desc.pop(c, None)

    with Table.ms_from_descriptor(output_ms, "MAIN", table_desc) as T:
      startrow = 0

      for chunk_desc in self.generate_descriptors():
        # Apply any chunk descriptor transforms
        if self.transform_chunk_desc is not None:
          chunk_desc = self.transform_chunk_desc(chunk_desc)

        # Generate the chunk data
        data_dict = self.data_factory(chunk_desc)

        # Apply any data transforms
        if self.transform_data is not None:
          data_dict = self.transform_data(chunk_desc, data_dict)
        (nrow,) = data_dict["TIME"][1].shape
        T.addrows(nrow)

        for column, (_, data) in data_dict.items():
          T.putcol(column, data, index=(slice(startrow, startrow + nrow),))

        startrow += nrow

    kw = {"readonly": False}
    nddid = len(self.data_description)

    with Table.from_filename(f"{output_ms}::FEED", **kw) as T:
      ant_id_feeds = list(product(range(self.nantenna), enumerate(self.feeds.values())))
      T.addrows(len(ant_id_feeds))
      for r, (antenna_id, (feed_id, feed)) in enumerate(ant_id_feeds):
        i = (np.array([r]),)
        T.putcol("FEED_ID", np.array([feed_id]), index=i)
        T.putcol("ANTENNA_ID", np.array([antenna_id]), index=i)
        # Feed setup applies to all SPW's
        T.putcol("SPECTRAL_WINDOW_ID", np.array([-1]), index=i)
        T.putcol("NUM_RECEPTORS", np.array([feed.nreceptors]), index=i)
        T.putcol("BEAM_OFFSET", np.full((1, 2, feed.nreceptors), 0.1), index=i)
        T.putcol("RECEPTOR_ANGLE", np.full((1, feed.nreceptors), 0.1), index=i)
        T.putcol(
          "POLARIZATION_TYPE", np.array(feed.polarisation_types())[None, :], index=i
        )
        T.putcol(
          "POL_RESPONSE",
          np.full((1, feed.nreceptors, feed.nreceptors), 0.1 + 0.1j, np.complex64),
          index=i,
        )

    # Populate the main DATA_DESCRIPTION table
    # For simplicity we have a new spw and pol id's in each row
    with Table.from_filename(f"{output_ms}::DATA_DESCRIPTION", **kw) as T:
      T.addrows(nddid)
      T.putcol("SPECTRAL_WINDOW_ID", np.arange(nddid))
      T.putcol("POLARIZATION_ID", np.arange(nddid))

    # Partially populate the SPECTRAL_WINDOW table
    with Table.from_filename(f"{output_ms}::SPECTRAL_WINDOW", **kw) as T:
      T.addrows(nddid)
      for r, (chan_freq, _) in enumerate(self.data_description):
        (nchan,) = chan_freq.shape
        index = (np.array([r]),)
        chan_width = np.full(nchan, (chan_freq[-1] - chan_freq[0]) / nchan)
        ref_freq = chan_freq[0] + chan_freq[-1] / 2
        T.putcol("NUM_CHAN", np.array([nchan]), index=index)
        T.putcol("CHAN_FREQ", chan_freq[None, :], index=index)
        T.putcol("CHAN_WIDTH", chan_width[None, :], index=index)
        T.putcol("RESOLUTION", chan_freq[None, :], index=index)
        T.putcol("EFFECTIVE_BW", chan_width[None, :], index=index)
        T.putcol("REF_FREQUENCY", ref_freq[None], index=index)

    # Partially populate the POLARIZATION table
    with Table.from_filename(f"{output_ms}::POLARIZATION", **kw) as T:
      T.addrows(nddid)
      for r, (_, corrs) in enumerate(self.data_description):
        ncorr = len(corrs)
        index = (np.array([r]),)
        corr_type = corrs.to_numpy()[None, :]
        T.putcol("NUM_CORR", np.array([ncorr]), index=index)
        T.putcol("CORR_TYPE", corr_type, index=index)
        T.putcol(
          "CORR_PRODUCT",
          np.asarray(corrs.corr_product())[None, :],
          index=index,
        )

    # Partially populate the ANTENNA table
    with Table.from_filename(f"{output_ms}::ANTENNA", **kw) as T:
      T.addrows(self.nantenna)
      position = np.arange(self.nantenna * 3, dtype=np.float64).reshape(
        self.nantenna, 3
      )
      T.putcol("POSITION", position)
      T.putcol("OFFSET", position)  # Use a ramp here too
      T.putcol("DISH_DIAMETER", np.asarray([13.5] * self.nantenna))
      T.putcol("NAME", np.asarray([f"ANTENNA-{i}" for i in range(self.nantenna)]))
      T.putcol("MOUNT", np.asarray(["ALT-AZ" for _ in range(self.nantenna)]))
      T.putcol("STATION", np.asarray([f"STATION-{i}" for i in range(self.nantenna)]))

    with Table.from_filename(f"{output_ms}::FIELD", **kw) as T:
      T.addrows(self.nfield)
      T.putcol("NAME", np.asarray([f"FIELD-{i}" for i in range(self.nfield)]))
      T.putcol("SOURCE_ID", np.arange(self.nfield))
      T.putcol("NUM_POLY", np.zeros(self.nfield))
      T.putcol("PHASE_DIR", np.asarray([[[0], [0]] * self.nfield]))

    with Table.from_filename(f"{output_ms}::PROCESSOR", **kw) as T:
      T.addrows(self.nproc)
      T.putcol("TYPE", np.asarray(["CORRELATOR"] * self.nproc))
      T.putcol("SUB_TYPE", np.asarray(["MEERKAT"] * self.nproc))

    with Table.from_filename(f"{output_ms}::STATE", **kw) as T:
      T.addrows(self.nstate)
      T.putcol("SUB_SCAN", np.arange(self.nstate))
      T.putcol("OBS_MODE", np.asarray(["CALIBRATE_AMPL#OFF_SOURCE"] * self.nstate))

    with Table.from_filename(f"{output_ms}::OBSERVATION", **kw) as T:
      T.addrows(self.nobs)
      T.putcol("TELESCOPE_NAME", np.asarray(["telescope"] * self.nobs))
      T.putcol("OBSERVER", np.asarray(["observed"] * self.nobs))
      T.putcol("PROJECT", np.asarray(["project"] * self.nobs))
      # TODO(sjperkins). Make this physical
      T.putcol("RELEASE_DATE", np.asarray([0.0] * self.nobs))

    source_table_desc = ms_descriptor("SOURCE", complete=True)
    with Table.ms_from_descriptor(
      output_ms, "SOURCE", table_desc=source_table_desc
    ) as T:
      T.addrows(self.nfield)
      T.putcol("TIME", np.asarray([1.0] * self.nfield))
      T.putcol("INTERVAL", np.asarray([1.0] * self.nfield))
      T.putcol("SPECTRAL_WINDOW_ID", np.asarray([-1.0] * self.nfield))
      T.putcol("NUM_LINES", np.asarray([1] * self.nfield))
      T.putcol(
        "TRANSITION", np.asarray([[f"TRANSITION-{i}"] for i in range(self.nfield)])
      )
      T.putcol("NAME", np.asarray([f"SOURCE-{i}" for i in range(self.nfield)]))

    if self.phased_array:
      self._write_phased_array(output_ms)

    if self.pointing:
      self._write_pointing(output_ms)

    if self.syscal:
      self._write_syscal(output_ms)

    if self.weather is not None:
      self._write_weather(output_ms, self.weather)

  def _write_phased_array(self, output_ms: str) -> None:
    """Write a small PHASED_ARRAY table with variable-sized element arrays.

    Antenna ``a`` has ``phased_array_elements[a]`` elements, by default ``a + 1``.
    Element values come from :meth:`phased_array_element_values`.
    ``phased_array_layout`` selects the cell layout, in numpy order:
    ``element_last`` writes (3, nelements) and (nreceptors, nelements),
    as OSKAR <= 2.12 does, and ``element_first`` writes
    (nelements, 3) and (nelements, nreceptors), as OSKAR >= 2.13 does."""
    phased_array_table_desc = ms_descriptor("MSV3_PHASED_ARRAY")
    with Table.ms_from_descriptor(
      output_ms, "MSV3_PHASED_ARRAY", table_desc=phased_array_table_desc
    ) as T:
      T.addrows(self.nantenna)

      # Reverse the table order to test that antenna_xds and phased_array_xds
      # are still aligned by antenna_name, not by row index.
      antenna_ids = np.arange(self.nantenna - 1, -1, -1, dtype=np.int32)
      T.putcol("ANTENNA_ID", antenna_ids)

      position = np.arange(self.nantenna * 3, dtype=np.float64).reshape(
        self.nantenna, 3
      )
      T.putcol("POSITION", position[antenna_ids])

      nreceptors = next(iter(self.feeds.values())).nreceptors
      for row, antenna_id in enumerate(antenna_ids):
        index = ([row],)
        coordinate_axes = (antenna_id + 1) * np.eye(3)
        T.putcol("COORDINATE_AXES", coordinate_axes[None, ...], index=index)

        if self.phased_array_elements is None:
          nelements = antenna_id + 1
        else:
          nelements = self.phased_array_elements[antenna_id]
        element_offset, element_flag = self.phased_array_element_values(
          nelements, nreceptors
        )
        if self.phased_array_layout == "element_first":
          element_offset, element_flag = element_offset.T, element_flag.T
        T.putcol("ELEMENT_OFFSET", element_offset[None, ...], index=index)
        T.putcol("ELEMENT_FLAG", element_flag[None, ...], index=index)

  @staticmethod
  def phased_array_element_values(
    nelements: int, nreceptors: int
  ) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Return the (3, nelements) element offsets and (nreceptors, nelements)
    element flags that the simulator writes for a station.

    Element offsets are ``axis * 1000 + element`` along axis 0, 1, 2,
    and element ``e`` is flagged for receptor ``r`` if
    ``(e * nreceptors + r) % 3 == 1``. Both change when transposed,
    even when square (3 or ``nreceptors`` elements), so a transposed read fails."""
    element = np.arange(nelements)
    element_offset = (np.arange(3)[:, None] * 1000 + element[None, :]).astype(
      np.float64
    )
    receptor = np.arange(nreceptors)
    element_flag = (element[None, :] * nreceptors + receptor[:, None]) % 3 == 1
    return element_offset, element_flag

  def _write_pointing(self, output_ms: str) -> None:
    """Write a POINTING table sampled at twice the MAIN table dump rate.

    The POINTING timesteps extend a timestep before and after the
    MAIN timesteps, and the last antenna is only present
    at every second POINTING timestep.
    """
    interval = self.dump_rate / 2
    ntime = 2 * self.ntime + 4
    time = self.time_start - 2 * interval + np.arange(ntime) * interval
    time_index, antenna_id = np.meshgrid(
      np.arange(ntime), np.arange(self.nantenna), indexing="ij"
    )
    time_index, antenna_id = time_index.ravel(), antenna_id.ravel()
    keep = (antenna_id != self.nantenna - 1) | (time_index % 2 == 0)
    time_index, antenna_id = time_index[keep], antenna_id[keep]
    nrow = time_index.size

    direction = np.stack([time_index * 0.01, antenna_id * 0.1], axis=-1)

    pointing_table_desc = ms_descriptor("POINTING", complete=True)
    pointing_table_desc["DIRECTION"]["keywords"]["MEASINFO"]["Ref"] = "AZELGEO"
    pointing_table_desc["ENCODER"]["keywords"]["MEASINFO"]["Ref"] = "AZELGEO"
    with Table.ms_from_descriptor(
      output_ms, "POINTING", table_desc=pointing_table_desc
    ) as T:
      T.addrows(nrow)
      T.putcol("ANTENNA_ID", antenna_id.astype(np.int32))
      T.putcol("TIME", time[time_index])
      T.putcol("INTERVAL", np.full(nrow, interval))
      T.putcol("NUM_POLY", np.zeros(nrow, np.int32))
      T.putcol("DIRECTION", direction[:, None, :])
      T.putcol("TARGET", direction[:, None, :])
      T.putcol("ENCODER", direction + 0.001)
      T.putcol("OVER_THE_TOP", np.zeros(nrow, bool))

  #: Number of channels in simulated SYSCAL spectra
  SYSCAL_NCHAN = 3

  def _write_syscal(self, output_ms: str) -> None:
    """Write a SYSCAL table sampled at every second MAIN timestep,
    extending two samples before and after the MAIN timesteps,
    for every antenna and spectral window.

    Values are ``spw * 100 + antenna * 10 + sample + receptor * 0.1``
    (+ ``chan * 0.01`` for spectra). TANT_SPECTRUM is left undefined."""
    interval = 2 * self.dump_rate
    sample = np.arange(-2, (self.ntime + 1) // 2 + 2)
    nreceptors = next(iter(self.feeds.values())).nreceptors
    spw, antenna, sample = (
      a.ravel()
      for a in np.meshgrid(
        np.arange(len(self.data_description)),
        np.arange(self.nantenna),
        sample,
        indexing="ij",
      )
    )
    nrow = spw.size
    base = spw * 100.0 + antenna * 10.0 + sample
    receptor = np.arange(nreceptors) * 0.1
    chan = np.arange(self.SYSCAL_NCHAN) * 0.01
    tsys_spectrum = base[:, None, None] + chan[None, :, None] + receptor[None, None, :]

    syscal_table_desc = ms_descriptor("SYSCAL", complete=True)
    with Table.ms_from_descriptor(
      output_ms, "SYSCAL", table_desc=syscal_table_desc
    ) as T:
      T.addrows(nrow)
      T.putcol("ANTENNA_ID", antenna.astype(np.int32))
      T.putcol("FEED_ID", np.zeros(nrow, np.int32))
      T.putcol("SPECTRAL_WINDOW_ID", spw.astype(np.int32))
      T.putcol("TIME", self.time_start + sample * interval)
      T.putcol("INTERVAL", np.full(nrow, interval))
      T.putcol("TSYS_SPECTRUM", tsys_spectrum.astype(np.float32))
      T.putcol("TRX", (base[:, None] + receptor[None, :]).astype(np.float32))
      T.putcol("PHASE_DIFF", base.astype(np.float32))

  def _write_weather(self, output_ms: str, mode: Literal["antenna", "station"]):
    """Write a WEATHER table sampled at every third MAIN timestep,
    with zero intervals.

    In ``antenna`` mode, rows are identified by ``ANTENNA_ID``
    and the last antenna has no rows. In ``station`` mode, rows are
    identified by ``NS_WX_STATION_ID`` (2 stations, ids 5 and 7),
    ``ANTENNA_ID`` is -1, and ``NS_WX_STATION_POSITION`` is provided.

    PRESSURE is ``1000 + key + sample`` hPa."""
    sample = np.arange((self.ntime + 2) // 3 + 1)
    keys = np.arange(self.nantenna - 1) if mode == "antenna" else np.array([5, 7])
    key, sample = (a.ravel() for a in np.meshgrid(keys, sample, indexing="ij"))
    nrow = key.size

    weather_table_desc = ms_descriptor("WEATHER", complete=True)
    if mode == "station":
      weather_table_desc["NS_WX_STATION_ID"] = {
        **weather_table_desc["ANTENNA_ID"],
        "comment": "Weather station id",
      }
      weather_table_desc["NS_WX_STATION_POSITION"] = {
        "valueType": "double",
        "dataManagerType": "StandardStMan",
        "dataManagerGroup": "StandardStMan",
        "option": 5,
        "maxlen": 0,
        "ndim": 1,
        "shape": [3],
        "comment": "Weather station position",
        "keywords": {},
      }

    with Table.ms_from_descriptor(
      output_ms, "WEATHER", table_desc=weather_table_desc
    ) as T:
      T.addrows(nrow)
      T.putcol("TIME", self.time_start + sample * 3 * self.dump_rate)
      T.putcol("INTERVAL", np.zeros(nrow))
      T.putcol("PRESSURE", (1000.0 + key + sample).astype(np.float32))
      T.putcol("TEMPERATURE", (280.0 + key + sample).astype(np.float32))
      if mode == "antenna":
        T.putcol("ANTENNA_ID", key.astype(np.int32))
      else:
        T.putcol("ANTENNA_ID", np.full(nrow, -1, np.int32))
        T.putcol("NS_WX_STATION_ID", key.astype(np.int32))
        position = np.stack([key * 1.0, key * 2.0, key * 3.0], axis=-1)
        T.putcol("NS_WX_STATION_POSITION", position)

  def generate_descriptors(self) -> Generator[PartitionDescriptor, None, None]:
    """Generates a sequence of descriptors, each corresponding to a partition"""
    chunk_id = 0

    for partition_index in self.partition_indices:
      partition = [
        (n, np.array([p], np.int32))
        for n, p in zip(self.partition_names, partition_index)
      ]
      tstart: float = self.time_start

      for t in range(0, self.ntime, self.time_chunks):
        ndumps = min(self.ntime - t, self.time_chunks)
        time = np.arange(ndumps, dtype=np.float64) * self.dump_rate + tstart
        yield PartitionDescriptor(
          **{
            "TIME": time,
            "chunk_id": chunk_id,
            "simulate_data": self.simulate_data,
            "auto_corrs": self.auto_corrs,
            **self.model,
            **dict(partition),
          }
        )
        tstart += ndumps * self.dump_rate
        chunk_id += 1

  @staticmethod
  def broadcast_partition_indices(
    partitions: List[npt.NDArray[np.int32]],
  ) -> npt.NDArray[np.int32]:
    partition_index = list(range(len(partitions)))
    bparts = [
      partition[tuple(slice(None) if p == i else None for i in partition_index)]
      for p, partition in enumerate(partitions)
    ]
    return np.stack([a.ravel() for a in np.broadcast_arrays(*bparts)], axis=1)

  @staticmethod
  def data_factory(desc: PartitionDescriptor) -> PartitionDataType:
    """Creates simulated MS data from a partition descriptor"""
    try:
      ddid = desc.DATA_DESC_ID.item()
    except ValueError as e:
      raise ValueError(
        f"Only single DATA_DESC_ID per partition allowed {desc.DATA_DESC_ID}"
      ) from e

    try:
      chan_freq, corrs = desc.data_description[ddid]
    except ValueError:
      raise ValueError(f"Unable to find a descriptor for DATA_DESC_ID={ddid}")

    # Use on FEED for this ddid
    feed = desc.feed_map[tuple(corrs.polarisation_types())]

    array_groups: List[Tuple[List[str], List[npt.NDArray]]] = [
      (["PROCESSOR_ID"], [desc.PROCESSOR_ID]),
      (["OBSERVATION_ID"], [desc.OBSERVATION_ID]),
      (["FIELD_ID"], [desc.FIELD_ID]),
      (["DATA_DESC_ID"], [desc.DATA_DESC_ID]),
      (["TIME"], [desc.TIME]),
      (["FEED1", "FEED2"], [np.asarray([feed.feed_id])] * 2),
      (["ANTENNA1", "ANTENNA2"], [desc.ANTENNA1, desc.ANTENNA2]),
    ]

    # Broadcast indexing columns against each other
    barrays: List[Tuple[str, npt.NDArray]] = []
    columns: Any
    arrays: Any

    for i, (columns, arrays) in enumerate(array_groups):
      assert len(columns) == len(arrays)
      index = tuple(slice(None) if i == ii else None for ii in range(len(array_groups)))
      barrays.extend((c, a[index]) for c, a in zip(columns, arrays))

    columns, arrays = zip(*barrays)
    arrays = np.broadcast_arrays(*arrays)
    np_arrays: List[Tuple[str, Tuple[str, ...], npt.NDArray]] = [
      (n, ("row",), a.ravel()) for n, a in zip(columns, arrays)
    ]

    # Dimensions
    nrows = len(next(iter(np_arrays))[2])
    (nchan,) = chan_freq.shape
    ncorr = len(corrs)

    # Add the INTERVAL column
    interval = np.full(nrows, desc.dump_rate, dtype=np.float64)
    np_arrays.append(("INTERVAL", ("row",), interval))

    if desc.simulate_data:
      # ramps
      uvw = np.arange(nrows * 3, dtype=np.float64).reshape(nrows, 3)
      data = np.arange(nrows * nchan * ncorr, dtype=np.complex64).reshape(
        nrows, nchan, ncorr
      )
      data.imag = data.real

      # Alternating flags
      flag = np.zeros(nrows * nchan * ncorr, dtype=bool)
      flag[::2] = 1
      flag = flag.reshape(nrows, nchan, ncorr)

      np_arrays.extend(
        [
          ("UVW", ("row", "uvw"), uvw),
          ("DATA", ("row", "chan", "corr"), data),
          ("FLAG", ("row", "chan", "corr"), flag),
          ("WEIGHT_SPECTRUM", ("row", "chan", "corr"), data.real),
        ]
      )

    return {column: (dims, data) for column, dims, data in np_arrays}


def simulate(name=None, **sim_params) -> str:
  """
  Create a Measurement Set in a temporary directory,
  with the given simulation parameters.
  Return the directory
  """
  tmpdir = tempfile.mkdtemp()
  ms_path = os.path.join(tmpdir, name or "simulated.ms")
  simulator = MSStructureSimulator(**{**DEFAULT_SIM_PARAMS, **sim_params})
  simulator.simulate_ms(ms_path)
  return ms_path
