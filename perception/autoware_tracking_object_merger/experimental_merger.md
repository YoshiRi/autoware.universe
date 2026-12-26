# LiDAR and Radar integration

Use the existing LiDAR main and Radar sub topics. To compare on a bag, run the legacy
launch in a separate namespace and use distinct output topics. The new launch reuses
the existing component, remappings, TF transforms, diagnostics and gate matrices. It
sets `use_lidar_radar_core=true`. The original launch still selects the legacy algorithm.

```bash
colcon build --packages-up-to autoware_tracking_object_merger --cmake-args -DBUILD_TESTING=ON
source install/setup.bash
colcon test --packages-select autoware_tracking_object_merger --event-handlers console_direct+
colcon test-result --verbose
ros2 launch autoware_tracking_object_merger lidar_radar_merger.launch.xml \
  input/main_object:=/lidar/tracked_objects \
  input/sub_object:=/radar/tracked_objects \
  output:=/experiment/lidar_radar
```

Replace the example topic names with the recorded topics. Supply TF to the merge
frame (default map). Both inputs and the output are TrackedObjects. A missing LiDAR
message produces no output. An empty LiDAR array advances the lifecycle.

## Processing and differences from the legacy path

- The node handles TF and publication. LidarRadarPipeline takes transformed messages
  and injected DataAssociation matrices. RadarAlignment buffers Radar stamps in order.
  It consumes the newest unused snapshot at or before each LiDAR timestamp. Matching
  nonzero IDs on either side allow interpolation. Otherwise it uses constant velocity.
  Future-only detections wait for a later LiDAR cycle. The lower endpoint must be within
  both time_sync_threshold and sub_object_timeout_sec. Input timestamps must advance.
  Restart the component on bag rewind.
- Each source is assigned once with muSSP using predicted references. LiDAR is processed
  first. The three existing matrices gate class, distance, orientation, IoU and speed.
  Matching recent UUIDs get a bonus only after gating. Global IDs have a per-run prefix.
- The most recent LiDAR geometry and classification persist for less than max_dt.
  Radar may replace longitudinal velocity in the LiDAR object's local frame. Opposing
  velocity vectors are rejected. The projected variance replaces the longitudinal
  variance and cross-source covariance terms are zeroed. The model assumes local
  planar twists. Prediction does not propagate covariance.
- Radar-only tracks can spawn by default. Pass radar_spawn:=false to disable new
  Radar-only IDs. Radar can still support confirmed tracks. radar_velocity_ttl_sec
  defaults to 0.3 seconds. Source ages start at the aligned snapshot and upstream
  predictions are indistinguishable from new observations in TrackedObjects.
- Confidence decays once per LiDAR interval. Fresh inputs impose the configured
  source-specific probability floors. The default decay_per_second is ten times
  tracker_state_parameter.decay_rate to approximate one decay step per 10 Hz cycle.
  Override decay_per_second in the node parameter YAML for another rate. The existing
  publish and remove thresholds apply separately. Unsupported tracks coast until
  publication stops and expire below the remove threshold or at max_dt.

## Replay checks

Compare old and new outputs at equal LiDAR stamps. Check per-scene duplicate counts,
ID continuity (not literal UUID equality), velocity jumps, position error during gaps,
and elapsed time from last sensor support to last publication. Include crossing vehicles,
Radar-only approaches, delayed Radar, empty arrays and TF loss. The test suite includes
standalone scenarios and a ROS message integration test using synthetic matrices and
the real solver. Vehicle-specific thresholds and replay performance need validation.

## Earlier exact-stamp experiment


The existing decorative component and launch defaults are unchanged. Build with
`colcon build --packages-up-to autoware_tracking_object_merger`, source the workspace and run

```bash
ros2 run autoware_tracking_object_merger track_merger_node --ros-args \
  -r ~/input/primary:=/ml/tracks \
  -r ~/input/secondary:=/mot/tracks \
  -r ~/output/objects:=/experiment/merged
```

All topics use autoware_perception_msgs/msg/TrackedObjects. Supply the same fixed frame and
exact stamp. The primary drives output. A missing primary message produces no output, whereas
an empty primary array permits secondary fallback. The queue waits up to 30 ms of wall time
plus timer scheduling delay for a pair, with early eviction at 20 entries. Restart on bag rewind.

The header-only core processes increasing snapshots in configured priority order. It uses
one assignment per source, a planar distance gate (gate_m, default 2 m), and a bonus for
recent matching nonzero source IDs. The node supplies muSSP. No motion compensation is
performed. Choose the gate with inter-frame displacement in mind. Primary geometry, class
and motion are selected together. Secondary tracks can sustain existing confirmed IDs.
Set secondary_spawn to true to allow new secondary objects. Without fresh matches, output
stops immediately and identity expires at retention_ms (default 300 ms). Upstream predicted
tracks count as fresh input. Global IDs use a per-run random prefix and a core counter.

Run the standalone scenarios from this package directory with

```bash
g++ -std=c++17 -Iinclude test/merger_scenarios.cpp -o /tmp/merger_scenarios
/tmp/merger_scenarios
```

The test injects a single-row solver. ROS transport, production assignment, asynchronous
fusion, dense crossings and real driving performance require separate validation.
