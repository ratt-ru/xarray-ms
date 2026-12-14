:tocdepth: 1

Changelog
=========

0.5.16 (14-12-2026)
------------------
* Support xarray 2026.12.0: access ``DataTree.dataset`` rather than the
  deprecated ``DataTree.ds`` (:pr:`211`).
* Rewrite ``AGENTS.md`` as a contributor guide, document internal contracts
  in docstrings, and document the ``pointing_xds``, ``system_calibration_xds``
  and ``weather_xds`` behaviour in the partitioning guide.
* Read ``phased_array_xds`` from both cell layouts of ``PHASED_ARRAY``:
  ``ELEMENT_OFFSET`` and ``ELEMENT_FLAG`` cells of shape
  ``(3, nelements)`` and ``(nreceptors, nelements)``, as written by
  OSKAR <= 2.12 and DP3, or ``(nelements, 3)`` and
  ``(nelements, nreceptors)``, as written by OSKAR >= 2.13.
  The layout is decided once for the whole table from the shapes of both
  columns, so every partition agrees on it.
  Tables that fit neither layout, or whose ``ELEMENT_FLAG`` receptors
  differ from ``FEED``, raise ``InvalidMeasurementSet``, and
  tables that fit both emit a ``ColumnShapeImputationWarning`` and are read
  in the first layout. A ``PHASED_ARRAY`` table missing any of the columns
  read into ``phased_array_xds`` raises ``InvalidMeasurementSet`` (:pr:`214`).

0.5.15 (30-11-2026)
------------------
* Set the ``type`` attribute of the DataTree root to ``processing_set``
  (:pr:`205`).
* Refer to each data group's ``field_and_source`` dataset by its name relative
  to the partition node, e.g. ``field_and_source_base_xds``, rather than by
  its path from the DataTree root.
  **Breaking**: resolve it from the partition node, ``node[name]``,
  rather than from the root, ``dt[name]`` (:pr:`206`).
* Bump the MSv4 ``schema_version`` to ``4.0.1``. Its addition,
  ``PHASED_ARRAY_ELEMENT_COUNT``, is already present in ``phased_array_xds``
  (:pr:`207`).
* Present boolean columns, such as ``FLAG``, as ``bool`` rather than ``uint8``,
  so that ``~FLAG`` inverts the flags (:pr:`209`).

0.5.14 (09-11-2026)
------------------
* Add the standard ``corrected`` and ``model`` data groups to correlated
  datasets if the ``CORRECTED_DATA`` and ``MODEL_DATA`` columns are present.
  **Breaking**: these columns are now presented as the ``VISIBILITY_CORRECTED``
  and ``VISIBILITY_MODEL`` variables, instead of under their MSv2 names.
  Add a ``data_groups`` argument to ``open_dataset`` and ``open_datatree``
  that adds custom data groups, or overrides standard data groups,
  via strings, ``(data_group_name, correlated_data_column)`` tuples,
  lists of these, or mappings.
  ``(source, destination)`` tuples in this argument rename non-standard
  columns, e.g. ``("RESIDUAL_DATA", "VISIBILITY_RESIDUAL")``.
  Each data group refers to its own ``field_and_source_<data_group>_xds``.
  ``open_dataset`` now also presents the ``data_groups`` attribute (:pr:`203`).
* Convert rows stored as ``ANTENNA1 > ANTENNA2`` to their upper-triangular
  baseline on read: ``VISIBILITY`` is conjugated with its cross-hand
  correlations swapped, ``UVW`` is negated, and the cross-hands of ``FLAG``,
  ``WEIGHT`` and ``SIGMA_SPECTRUM`` are swapped. Previously these baselines were
  labelled upper-triangular, but their data was returned in the stored orientation.
  Non-standard columns are omitted from affected partitions unless their
  orientation is declared with ``baseline_orientation``.
  A baseline stored in both orientations at the same time now raises
  a specific ``PartitioningError`` (:issue:`199`, :pr:`201`).

0.5.13 (20-10-2026)
-------------------
* Bump the minimum ``arcae`` version to 0.5.8 (:pr:`196`).
* Expose the ``SIGMA_SPECTRUM`` variable on the correlated dataset, read from
  ``MAIN::SIGMA_SPECTRUM`` or, if it is missing, broadcast from ``MAIN::SIGMA``
  over frequency, as ``WEIGHT`` is. Fix integer selections, e.g. ``isel(baseline_id=1)``,
  on broadcast variables (:pr:`195`).
* Re-introduce the simulator's ``phased_array`` option, so that the ``PHASED_ARRAY``
  sub-table is only simulated on request and no longer clutters the documentation (:pr:`194`).
* Re-enable the documentation's navigation sidebar, listing every page,
  and narrow both sidebars to give more space to the page content (:issue:`20`, :pr:`193`).
* Fix ``IndexError`` when selecting correlated data with arrays along both
  ``time`` and ``baseline_id``, e.g. ``isel(time=[0, 2], baseline_id=[0, 1])`` (:pr:`191`).
* List each antenna once in ``antenna_xds``, using its first FEED row, when the FEED
  table has multiple rows per antenna, e.g. one per feed or time. Emit a
  ``HeterogeneousFeedWarning`` if ``RECEPTOR_ANGLE``, ``POLARIZATION_TYPE`` or
  ``FOCUS_LENGTH`` differ between these rows. Prefer FEED rows matching the
  partition's ``SPECTRAL_WINDOW_ID`` over global (``-1``) rows (:issue:`186`, :pr:`187`).
* Check that secondary columns have a single row shape in linear time,
  instead of sorting all row shapes with ``np.unique``, and only read the
  first row's shape of fixed shape columns. This reduces the time to open
  a 4.6 million row MeerKAT Measurement Set with three secondary columns
  by about 14 seconds.
* Reduce CI minutes: test multiple python versions per runner with uv and pytest-xdist,
  test a reduced matrix on PRs, cancel superseded PR runs and fix the matrix OS
  being ignored. Make MSv4 test corpus downloads atomic (:pr:`181`).
* Add ``pointing_xds`` support, from the ``POINTING`` sub-table.
  POINTING rows overlapping each partition's time span are presented on their
  native ``time_pointing`` axis, or on the correlated ``time`` axis
  when ``interpolate="pointing"`` is passed to ``open_datatree``.
  Only the indexing columns of ``POINTING`` are read in full and
  POINTING data is read lazily. POINTING rows sharing a ``(TIME, ANTENNA_ID)``
  key cannot be gridded: a ``DuplicateSubtableRowWarning`` is emitted and the
  ``pointing_xds`` is omitted, rather than failing to open (:pr:`185`).
* Add ``system_calibration_xds`` and ``weather_xds`` support, from the ``SYSCAL``
  and ``WEATHER`` sub-tables, also accepting ``interpolate="sys_cal"`` and
  ``interpolate="weather"``. Weather stations are identified by ``NS_WX_STATION_ID``,
  where present and populated, and otherwise by ``ANTENNA_ID``. Only stations with
  rows relevant to the partition are included. Sub-table rows with intervals
  less than a tenth of their antenna's sampling cadence are considered
  instantaneous samples, valid until the next sample (:pr:`190`).

0.5.12 (02-10-2026)
------------------
* Require ``zarr >= 3`` for tests and roundtrip Zarr v3 consolidated metadata (:pr:`180`).
* Upgrade to rarg-python-patterns 0.0.5 (:pr:`179`).
* Add ``phased_array_xds`` support, from the optional ``PHASED_ARRAY`` sub-table (:pr:`176`, :pr:`178`).

0.5.11 (22-09-2026)
-------------------
* Add an ``AGENTS.MD`` (:pr:`175`).
* Upgrade to arcae 0.5.5 (:pr:`174`) which supports:

  - The ``MSV3_PHASED_ARRAY`` sub-table descriptor .
  - A fix for deadlocks that could occur when closing arcae Tables.

0.5.9 (14-09-2026)
------------------
* Fix ``arcae.Table`` file descriptor leaks (:pr:`172`).

0.5.8 (23-07-2026)
------------------
* Upgrade to arcae 0.5.4, which bounds the previously unbounded tiled
  storage-manager caches (:pr:`169`)
* Add ``driver`` and ``driver_kwargs`` arguments to ``open_dataset`` and
  ``open_datatree``. ``driver_kwargs`` defaults to ``{"cache_size": 256}``,
  bounding the caches of the main table and all subtables (including large
  subtables such as ``POINTING``), with per-table overrides under the reserved
  ``"table_overrides"`` key (:pr:`169`)
* Deprecate the ``ninstances`` argument in favour of
  ``driver_kwargs={"table_overrides": {"MAIN": {"ninstances": N}}}``. It is still
  respected for now but will not be in a future release (:pr:`169`)

0.5.7 (21-07-2026)
------------------
* Default epoch to "" to avoid re-initialisation of MSv2Structures
  on every xarray.open_datatree call (:pr:`167`)

0.5.6 (26-06-2026)
------------------
* Resolve ``file://`` URIs to local filesystem paths (:pr:`164`)
* Introduce ``pytest != 9.1.0`` version restriction (:pr:`162`)

0.5.5 (12-06-2026)
------------------
* Upgrade to arcae 0.5.2 (:pr:`161`)
* Documentation fixes (:pr:`160`)
* Replace ``xarray_ms.multiton.Multiton`` with ``rarg-python-patterns.multiton.Multiton`` (:pr:`159`)
* Move development dependencies in dependency groups (:pr:`158`)
* Remove ``*kwargs`` from ``MSv2EntryPoint`` methods (:pr:`156`)
* Revert: Allow unsupported arguments in entrypoint methods (#154) (:pr:`155`)

0.5.4 (20-05-2026)
------------------
* Allow unsupported arguments in entrypoint methods (:pr:`154`)

0.5.3 (11-05-2026)
------------------
* Expand standard msv2 columns supported during reads (:pr:`153`)
* Handle duplicate antenna name (:pr:`151`)
* Deprecate python 3.10 support (:pr:`150`)
* Add python 3.14 to CI testing matrix (:pr:`150`)
* Test more comprehensively in pull requests (:pr:`150`)
* Depend on arcae ``>= 0.5.1, < 0.6.0`` (:pr:`149`)

0.5.1 (06-03-2026)
------------------
* Correct ``BroadcastMSv2Array`` initialisation of ``MSv2Array`` base class
  which resulted in unpickleable ``BroadcastMSv2Array`` instances. (:pr:`147`)
* Depend on xradio to test xarray-ms MSv4 Datatree compliance (:pr:`148`)

0.5.0 (02-03-2026)
------------------
* Fix ``VisibilityCoder`` typo (:pr:`145`)
* Raise an exception if no MSv4 Frame Type is available in ``EpochCoder.decode`` (:pr:`145`)
* Replace an assert with an ``InvalidMeasurementSet`` exception if the
  number of ``TabRefTypes`` doesn't match the ``TabRefCodes`` (:pr:`145`)
* Guard frame inference in a dictionary with a KeyError (:pr:`145`)

0.3.9 (18-02-2026)
------------------
* Define and use an ``OnMissingLiteralType`` (:pr:`144`)
* Correct exception name from ComplexMeasuremetSet to ComplexMeasurementSet (:pr:`143`)
* Remove poetry-specific installation documentation (:pr:`140`)

0.3.8 (17-10-2025)
------------------
* Synchronise with v4.0.0 schema version (:pr:`139`)
* Remove ``correlated_xds.scan_number`` coordinate (:pr:`139`)
* Remove ``correlated_xds.sub_scan_number`` coordinate (:pr:`139`)
* Add ``correlated_xds.scan_name`` coordinate (:pr:`139`)
* Add ``correlated_xds.frequency.spectral_window_intents`` coordinate attribute (:pr:`139`)
* Remove ``correlated_xds.observation_info["intents"]`` (:pr:`139`)
* Rename ``correlated_xds.observation_info["project"]`` to ``"project_UID"`` (:pr:`139`)
* Fix construction of ``field_and_source_xds`` to use unique partition field id values (:pr:`138`)
* Formalise measures handling (:pr:`138`)
* Remove xarray version restriction (:pr:`137`)

0.3.7 (03-10-2025)
------------------
* Documentation updates (:pr:`134`)
* Add ``MsV2EntryPoint.supports_groups=True`` (:pr:`136`)
* Temporarily restrict xarray to \< 2025.9.1 (:pr:`136`) until
  `xarray#10808 <https://github.com/pydata/xarray/issues/10808_>`_
  is resolved.
* Restrict arcae to \< 0.4.0 to prevent
  API-breaking write support changes (:pr:`136`)
* Provide a physically realistic SPECTRAL_WINDOW::REF_FREQUENCY in simulated data (:pr:`133`)

0.3.6 (22-09-2025)
------------------
* Document Partitioning Strategies and Irregular Grid Handling (:pr:`132`)
* Document MSv4 compliance and roadmap (:pr:`131`)

0.3.5 (17-09-2025)
------------------
* Remove deploy to test-pypi (:pr:`130`)

0.3.4 (17-09-2025)
------------------
* Add user-agent headers to urlib.request.urlopen (:pr:`129`)

0.3.3 (17-09-2025)
------------------
* Support non-standard columns (:pr:`126`)
* Test on macos-15 (:pr:`127`)
* Correct MSv4 schema issues (:pr:`125`)
* Support TAI Measure encoding in time data (:pr:`124`)
* Distinguish between time, baseline and channel irregularity (:pr:`123`)
* Test xarray-ms against the full MSv4 Test Corpus (:pr:`120`)
* Handle negative SOURCE_IDs in the FIELD subtable (:pr:`122`)
* Cleanup Dataset Factories (:pr:`118`)
* Add field_and_source_xds (:pr:`114`, :pr:`119`, :pr:`122`)
* Fix integer selection (:pr:`117`)
* Correct clamp of the slice stop to be min(shape[d], s.stop) (:pr:`115`)
* Rename deprecated ``repository_url`` to ``repository-url`` (:pr:`112`)
* Use trusted publishing when publishing to pypi (:pr:`111`)
* Update pre-commit hooks (:pr:`110`)
* Implement PEP 621 in pyproject.toml (:pr:`109`)

0.3.2 (21-06-2025)
------------------
* Upgrade to arcae 0.3.0 (:pr:`108`)
* Call MSv2Array.__getitem__ rather than MSv2Array._getitem which is not guaranteed to be present (:pr:`107`)

0.3.1 (11-06-2025)
------------------
* Fix low-resolution broadcasting (:pr:`106`)

0.3.0 (10-06-2025)
------------------
* Upgrade to arcae 0.2.9 to elide selection checks on ignored rows (:pr:`105`)

0.2.9 (02-06-2025)
------------------
* Handle negative foreign keys during imputation of subtables (:pr:`102`)
* Fix documentation typo (:pr:`99`)
* Update Work in Progress documentation (:pr:`98`)
* Remove stray test case print (:pr:`97`)

0.2.8 (01-04-2025)
------------------
* Update copyright to reflect NRF and RATT in
  both the BSD3 license and documentation (:pr:`96`)

0.2.7 (01-04-2025)
------------------
* Fix changelog formatting (:pr:`95`)
* Add ``PROCESSOR_ID`` to the default partitioning columns (:pr:`94`)
* Support ``processor_info`` on the correlated dataset (:pr:`94`)

0.2.6 (31-03-2025)
------------------
* Allow some jitter in the ``INTERVAL`` column when setting ``time.integration_time`` (:pr:`93`)
* Impute missing ``FIELD``, ``STATE`` and ``OBSERVATION`` subtable data (:pr:`92`)
* Increase MSv2Structure cache timeout from 1 to 5 minutes (:pr:`91`)
* Check for ``TIME`` and ``INTEGRATION_TIME`` in the case of multiple ``INTERVAL`` values (:pr:`90`)

0.2.5 (24-03-2025)
------------------
* Support ``field_name``, ``scan_number`` and ``sub_scan_number`` coordinates
  on the Correlated Dataset  (:pr:`88`)
* Support fallback to ``WEIGHT`` if ``WEIGHT_SPECTRUM`` is not present (:pr:`87`)

0.2.4 (19-03-2025)
------------------
* Fix no-autocorrelation case when constructing partition row maps (:pr:`85`)
* Default auto correlations to `False` (:pr:`85`)
* Refactor dataset factories into `factories` subpackage (:pr:`83`, :pr:`86`)
* Use a ``CommonStoreArgs`` class to default initialise common store arguments (:pr:`83`)
* Release resources when datasets or datatrees are closed (:pr:`81`)
* Use creator attribute to record xarray-ms version (:pr:`80`)
* Generalise the TableFactory class into a Multiton class (:pr:`79`)
* Refactor partitioning logic to be more robust (:pr:`78`)
* The set of antennas related to a partition in the ``FEED`` table is
  used to create the antenna dataset for that partition (:pr:`78`)
* Metadata extraction moved to dataset factories (:pr:`78`)
* Extend the antenna dataset implementation (:pr:`77`)
* Fix MSv2Store._partition_key typing (:pr:`76`)
* Add observation_info attribute (:pr:`74`)
* Add ``ANTENNA_DISH_DIAMETER`` variable to antenna dataset (:pr:`73`)
* Add cartesian_pos_label labels to antenna dataset (:pr:`72`)
* Allow fallback to string values in partition keys (:pr:`71`)
* Report irregular channel widths with an IrregularGridWarning (:pr:`70`)
* Tighten ``SOURCE_ID`` partitioning checks (:pr:`69`)
* Check that each partition has a unique feed index pair (:pr:`68`)
* Remove unused and commented out test cases (:pr:`67`)


0.2.3 (28-02-2025)
------------------
* Remove superfluous hollow DataTree node containing the Measurement Set name.
  Visibility partition structure changes to ``msname_partition_000``. (:pr:`66`)

0.2.2 (27-02-2025)
------------------
* Add u, v and w labels to the uvw_label coordinate (:pr:`65`)
* Remove ellipsoid_pos_label from ANTENNA_POSITION component coordinate (:pr:`64`)
* Move README content into the Documentation (:pr:`62`)
* Allow varying intervals in the last timestep of a partition (:pr:`61`)
* Rename ANTENNA dataset to antenna_xds (:pr:`60`)
* Depend on arcae ^0.2.7 (:pr:`59`)
* Fix test cases that succeeded after attributes changed (:pr:`57`)
* Make MSv2Array transform a property (:pr:`56`)
* Further partitioning improvement and alignment with MSv4 (:pr:`55`)
* Use epoch to distinguish multiple instances of the same dataset (:pr:`54`)
* Use np.logical_or.reduce for generating diffs over more than 2 partitioning arrays (:pr:`53`)
* Improve Missing Column error (:pr:`52`)
* Fix ``open_datatree`` instructions in the README (:pr:`51`)
* Skip test case that segfaults on numpy 2.2.2 (:pr:`50`)
* Upgrade to xarray 2025.1.1 (:pr:`49`)
* Add documentation link to MSv2EntryPoint class (:pr:`47`)
* Change visibility partition structure to ``msname/partition-001`` (:pr:`46`)
* Rename ``baseline`` dimension to ``baseline_id`` (:pr:`44`)
* Loosen xarray version requirement to \>= 2024.9.0 (:pr:`44`)
* Change ``partition_chunks`` to ``preferred_chunks`` (:pr:`44`)
* Allow arcae to vary in the 0.2.x range (:pr:`42`)
* Pin xarray to 2024.9.0 (:pr:`42`)
* Add test case for irregular grids (:pr:`39`, :pr:`40`, :pr:`41`)
* Rename MSv2PartitionEntryPoint to MSv2EntryPoint (:pr:`38`)
* Move ``chunks`` kwarg functionality in MSv2PartitionEntryPoint.open_datatree
  to ``partition_chunks`` (:pr:`37`)
* Set MSv4 version to 4.0.0 (:pr:`34`)
* Fix changelog highlighting in install instructions (:pr:`33`)
* Add basic read tests (:pr:`32`)
* Fix Dataset and DataTree equivalence checks in test cases (:pr:`31`)

0.2.1 (04-10-2024)
------------------
* Parallelise row partitioning (:pr:`28`, :pr:`30`)
* Upgrade to arcae 0.2.5 (:pr:`29`)
* Rename antenna{1,2}_name to baseline_antenna{1,2}_name (:pr:`26`)
* Update Cloud Storage write documentation (:pr:`25`, :pr:`27`)
* Use datatree as the primary representation (:pr:`24`)
* Remove unnecessary coordinate attributes (:pr:`23`)
* Disable navigation sidebars (:pr:`19`)
* Add Github Issue and PR templates (:pr:`17`)
* Improve key resolution (:pr:`15`)
* Add a basic tutorial (:pr:`13`)

0.2.0 (11-09-2024)
------------------

* Initial release
