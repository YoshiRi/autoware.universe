# Experimental track merger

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
