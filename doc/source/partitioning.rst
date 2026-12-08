.. _partitioning-guide:

Partitioning Guide
==================

`Measurement Set v4.0 <msv4-spec_>`_ specifies a series of datasets with
``time``, ``baseline_id`` and ``frequency`` coordinates where
``time`` and ``frequency`` have associated ``integration_time`` and
``channel_width`` attributes.
In the best case, this represents monotonic, equidistant values along
``time`` and ``frequency`` and the standard quadratic relation between
antennas in the case of ``baseline_id``.
Observational data recorded directly off an interferometer and stored
for archival purposes will commonly follow a
``(time, baseline_id, frequency)`` ordering.

The usefulness of this representation and ordering is that it is
simple and easy for software to reason about.
This is desirable as it simplifies our software.

The challenge in converting from MSv2 to MSv4 is formulating a
partitioning strategy to handle irregularity in an MSv2 dataset.

Measurement Set v2.0 irregularity
---------------------------------

By contrast the `Measurement Set v2.0 <msv2-spec_>`_ is a tabular format that
does not enforce any notion of regularity (although much software assumes it).
The ``TIME`` and ``INTERVAL`` columns in the MAIN MSv2 table
describe the midpoint in time at which a sample was measured
and the amount of time (integration time) taken to measure the sample,
while the ``ANTENNA1`` and ``ANTENNA2`` columns define the baseline along
which the sample was measured.
``TIME``, ``ANTENNA1`` and ``ANTENNA2`` are *keys* in the tabular MAIN table
and there is no requirement that the measurements they index are ordered,
or even form a regular ``(time, baseline_id)`` grid.
Additionally, the ``DATA_DESC_ID`` column establishes a relation to the
``SPECTRAL_WINDOW::CHAN_FREQ`` and ``SPECTRAL_WINDOW::CHAN_WIDTH`` columns
representing the frequency centroid and bandwidth of the sample, respectively.

The challenge that MSv2 poses to radio astronomy software in the worst case
is that it can represent overlapped or disjoint measurements in time and frequency
for one or more baselines.
However, most observational data is well-behaved:
Measurements are commonly ordered by ``TIME, ANTENNA1, ANTENNA2``
and ``CHAN_FREQ`` commonly increases monotonically with
equidistant values (i.e. ``CHAN_WIDTH`` values are uniform) but this cannot
always be assumed.
Any regularity in an MSv2 MS is achieved through convention rather
than enforcement.


Choosing a partitioning strategy
--------------------------------

By default, MSv2 measurements are partitioned by ``DATA_DESC_ID``,
``OBSERVATION_ID``, ``PROCESSOR_ID`` and the
``STATE::OBS_MODE`` (via ``STATE_ID``) columns.

.. autodata:: xarray_ms.backend.msv2.structure.DEFAULT_PARTITION_COLUMNS

For example, it follows from the previous section that,
in order to achieve regularity in frequency, *partition*
MSv2 measurements by the ``DATA_DESC_ID`` column.

Partitioning always uses these columns, but additional columns can be
selected if finer grained partitioning is required:

.. autodata:: xarray_ms.backend.msv2.structure.VALID_PARTITION_COLUMNS

Note that ``OBS_MODE`` and ``SUB_SCAN_NUMBER`` are columns in the ``STATE``
subtable, while ``SOURCE_ID`` is a column of the ``FIELD`` subtable.
Partitioning on these columns is achieved by joining on the ``STATE_ID``
and ``FIELD_ID`` columns, respectively.


Within these partitions, measurements are sorted by
``TIME``, ``ANTENNA1`` and ``ANTENNA2``
to form a grid.

.. _time-partitioning:

Partitioning in time
++++++++++++++++++++

Compared to frequency, achieving regularity in time requires more thought
as it depends on identifying partitions of MSv2 where data:

1. contains monotonically increasing ``TIME`` (after ordering).
2. is dumped with a uniform ``INTERVAL``.
3. ideally contains no gaps: i.e. ``(TIME - INTERVAL)[1:] == (TIME + INTERVAL)[:-1]``.

For example, ``OBS_MODE`` specifying ``STATE::OBS_MODE`` via ``STATE_ID``
is a good default partitioner, as it represents a shift in the
interferometer's mode of operation: It identifies when
the interferometer is e.g. slewing/observing a calibrator/observing a target.

Other valid partitioning columns are:

- ``FIELD_ID``: Observing a field for a period of time.
- ``SOURCE_ID``: Observing a source within a field for a period of time.
- ``SCAN_NUMBER``: A coarse, logical number (i.e. scan) associated with the data.
- ``SUB_SCAN_NUMBER``: A finer, logical number (i.e. scan) associated with the data.
  This specifies ``STATE::SUB_SCAN_NUMBER`` (via ``STATE_ID``).
- ``STATE_ID``: The state of an interferometer.

as these columns frequently identify measurement groupings where
the interferometer is consistently dumping.

.. code-block:: python

    import xarray_ms
    import xarray

    # Also partition by SCAN_NUMBER and FIELD_ID
    dt = xarray.open_datatree(ms, partition_schema=["SCAN_NUMBER", "FIELD_ID"])

.. _missing-baselines:

Missing Baselines
-----------------

Baselines can be missing for distinct ``TIME`` values.
This can occur when Measurement Sets are passed through the
CASA ``split`` task with ``keepflags=False`` set, for instance.

Having all baselines present can be useful
for simplifying calibration algorithms and cases where
auto-correlations are requested, but none are present in the data.

``xarray-ms`` will impute these missing data points with default values
(``nan`` in the case of data, ``1`` in the case of flags).

.. _baseline-orientation:

Baseline Orientation
--------------------

Baselines are always presented in upper-triangular order:
``baseline_antenna1_name`` precedes ``baseline_antenna2_name`` in the
antenna ordering, and ``baseline_id`` follows ``numpy.triu_indices``.

Some Measurement Sets store rows as ``ANTENNA1 > ANTENNA2``.
Such a row holds data measured on the *reversed* baseline, which
``xarray-ms`` converts to the upper-triangular orientation on read.
As the visibilities of the reversed baseline are the Hermitian transpose
of the 2x2 correlation matrix, :math:`V_{qp} = V_{pq}^H`,
each variable is transformed according to its
:class:`~xarray_ms.casa_types.BaselineOrientation`:

.. list-table::
  :header-rows: 1

  * - Orientation
    - Transform
    - Variables
  * - ``hermitian``
    - Cross-hand correlations are swapped (``XY`` ↔ ``YX``, ``RL`` ↔ ``LR``)
      and complex values are conjugated
    - ``VISIBILITY``, ``FLAG``, ``WEIGHT``, ``SIGMA_SPECTRUM``,
      ``VISIBILITY_CORRECTED``, ``VISIBILITY_MODEL``, ``FLOAT_DATA``,
      ``CORRECTED_WEIGHT_SPECTRUM``
  * - ``antisymmetric``
    - Values are negated
    - ``UVW`` and columns with ``uvw`` measures
  * - ``invariant``
    - None
    - ``TIME_CENTROID``, ``EFFECTIVE_INTEGRATION_TIME``, ``TIME``,
      ``INTEGRATION_TIME``

Weights, sigmas and flags are not conjugated, as they are real,
but their cross-hands are swapped.
If a cross-hand is present without its partner, for example ``XY`` without
``YX``, it is padded on reversed baselines with ``nan`` and flagged,
and a :class:`~xarray_ms.errors.BaselineOrientationWarning` is issued.

The orientation of other, non-standard, columns cannot be inferred from
their type or shape: a real-valued per-baseline phase must be negated,
while a real-valued weight must not.
Such columns are omitted, with a
:class:`~xarray_ms.errors.BaselineOrientationWarning`,
from partitions that contain baselines stored as ``ANTENNA1 > ANTENNA2``.
Their orientation can be declared to retain them:

.. code-block:: python

  dt = xarray.open_datatree(
    ms, baseline_orientation={"BASELINE_PHASE": "antisymmetric"}
  )

A baseline may be stored in different orientations at different times,
as each ``(time, baseline_id)`` cell is converted independently.
A baseline stored in both orientations at the *same* time
raises a :class:`~xarray_ms.errors.PartitioningError`.

Writes apply the same conversion, as every orientation is its own inverse:
values written on the upper-triangular baseline are stored in the
orientation of the existing row.
As data cannot be omitted on write, a
:class:`~xarray_ms.errors.BaselineOrientationError` is raised
when writing to partitions that contain baselines stored as
``ANTENNA1 > ANTENNA2``:

* a column whose orientation is unknown. Declare it with
  ``baseline_orientation`` when opening the Measurement Set,
  even if the column will only be created on write.
* a cross-hand correlation whose partner is absent, for example ``XY``
  without ``YX``.

.. _time-keyed-datasets:

Pointing, System Calibration and Weather
----------------------------------------

The ``POINTING``, ``SYSCAL`` and ``WEATHER`` subtables are keyed on antenna
(or weather station) and time, and are presented per partition as the
``pointing_xds``, ``system_calibration_xds`` and ``weather_xds``
child datasets.
Each contains the subtable rows that are valid during the partition's
time span: a row is valid for ``INTERVAL`` around its ``TIME``.
Rows with a negligible ``INTERVAL`` describe instantaneous samples,
and are treated as valid until the next sample.
``SYSCAL`` rows are also selected by the partition's spectral window,
and ``WEATHER`` rows are keyed on ``NS_WX_STATION_ID`` if it is present
and populated, else on ``ANTENNA_ID``.

By default, these datasets keep the subtable's own timesteps,
on the ``time_pointing``, ``time_system_cal`` and ``time_weather`` axes.
The ``interpolate`` argument instead presents them on the correlated
dataset's ``time`` axis, where each timestep takes the most recently
valid row:

.. code-block:: python

  dt = xarray.open_datatree(ms, interpolate="pointing")
  dt = xarray.open_datatree(ms, interpolate=["pointing", "sys_cal", "weather"])

These subtables can be much larger than the MAIN table.
Only the columns needed to select rows are read when the Measurement
Set is opened. Data columns are read lazily.

If several selected rows share the same time and antenna (or station),
they can't be placed on a grid.
A :class:`~xarray_ms.errors.DuplicateSubtableRowWarning` is issued and
the dataset is omitted from that partition, rather than failing to open.

Irregular Grid Warnings
-----------------------

Given the specified partitioning schema, ``xarray-ms`` will partition
the MSv2 by the supplied columns and attempt to establish a regular
``(time, baseline_id, frequency)`` grid.
If this is not possible, three classes of warning can be issued,
related to each of the three dimensions.
A fourth relates to the time-keyed sub-datasets.

:class:`~xarray_ms.errors.IrregularTimeGridWarning`
+++++++++++++++++++++++++++++++++++++++++++++++++++

This warning is raised when it is impossible
to identify a unique ``INTERVAL`` value for a partition.
This is required to assign a single ``integration_time``
attribute to the ``time`` coordinate.

The above check is relaxed slightly by excluding the last time
in the partition (to handle averaged data) and by allowing
a degree of jitter in the ``INTERVAL`` column.

Generally, this happens if the requested partitioning schema
does not satisfy the criteria described in :ref:`time-partitioning`.
The solution is to experiment with other partitioning columns.

Should the user wish to continue with this case,
``xarray-ms`` sets ``integration_time=nan``
and adds ``(time, baseline_id)``-shaped,
``TIME`` and ``INTEGRATION_TIME`` columns.
Downstream applications should account for this.

:class:`~xarray_ms.errors.IrregularChannelGridWarning`
++++++++++++++++++++++++++++++++++++++++++++++++++++++

This warning is raised when it is impossible to identify a unique
``CHAN_WIDTH`` value for the partition.
This is required to assign a single ``channel_width``
attribute to the ``frequency`` coordinate.

Should the user wish to continue with this
case ``xarray-ms`` sets ``channel_width=nan``
and adds ``(frequency,)``-shaped ``CHANNEL_WIDTH`` columns.
Downstream application should account for this.

:class:`~xarray_ms.errors.IrregularBaselineGridWarning`
+++++++++++++++++++++++++++++++++++++++++++++++++++++++

This warning is raised when baselines were missing for a
particular timestep.
This is a relatively benign warning as ``xarray-ms`` will
impute missing values (See :ref:`missing-baselines`).

:class:`~xarray_ms.errors.IrregularSubtableGridWarning`
+++++++++++++++++++++++++++++++++++++++++++++++++++++++

This warning is raised when a ``pointing_xds``, ``system_calibration_xds``
or ``weather_xds`` has no value for some combinations of time and
antenna (or station). As with missing baselines, the missing values
are imputed with defaults (See :ref:`time-keyed-datasets`).
