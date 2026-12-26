// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#include "autoware/tracking_object_merger/radar_alignment.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace
{
using namespace std::chrono_literals;
namespace core = autoware::tracking_object_merger::core;

// Minimal value types for the fields used by the core. The integration test uses ROS messages.
struct Vector
{
  double x = 0;
  double y = 0;
  double z = 0;
  double w = 1;
};

struct Object
{
  struct
  {
    core::Id uuid{};
  } object_id;
  struct
  {
    struct
    {
      struct
      {
        Vector position;
        Vector orientation;
      } pose;
    } pose_with_covariance;
    struct
    {
      struct
      {
        Vector linear;
      } twist;
      std::array<double, 36> covariance{};
    } twist_with_covariance;
  } kinematics;
  float existence_probability = 0;
  int label = 0;
};

using Engine = core::LidarRadarMerger<Object>;

void check(bool ok, const char * message)
{
  if (!ok) {
    throw std::runtime_error(message);
  }
}

double x(const Object & obj)
{
  return obj.kinematics.pose_with_covariance.pose.position.x;
}

double vx(const Object & obj)
{
  return obj.kinematics.twist_with_covariance.twist.linear.x;
}

Object make(uint8_t id, double position, double speed)
{
  Object obj;
  obj.object_id.uuid[0] = id;
  obj.kinematics.pose_with_covariance.pose.position.x = position;
  obj.kinematics.twist_with_covariance.twist.linear.x = speed;
  obj.label = id;
  return obj;
}

Engine::Batch batch(const Object & obj)
{
  return std::vector<core::Observation<Object>>{core::Motion<Object>::sample(obj)};
}

auto run(Engine & engine, core::Stamp now, Engine::Batch lidar, Engine::Batch radar)
{
  return engine.process(
    now, {lidar, radar},
    [](size_t, bool, const Object & a, const Object & b) {
      return std::abs(x(a) - x(b)) < 0.5 ? 1.0 : 0.0;
    },
    [](const core::Scores & scores) {
      check(scores.size() == 1 && scores[0].size() == 1, "unexpected candidate count");
      return core::Matches{{0, 0}};
    });
}

void alignment()
{
  core::RadarAlignment<Object> buffer(500ms, 120ms);
  const auto interpolate = [](const auto & a, const auto & b, double weight) {
    return make(1, x(a) + weight * (x(b) - x(a)), vx(a));
  };
  buffer.push(200ms, {make(1, 4, 10)});
  check(!buffer.take(80ms, interpolate), "future-only observation");
  buffer.push(0ms, {make(1, 0, 10), make(2, 10, 10)});
  const auto result = buffer.take(100ms, interpolate);
  check(result && result->size() == 2 && x(result->at(0)) == 2, "interpolation");
  check(x(result->at(1)) == 11, "forward prediction sign");
  buffer.push(0ms, {make(1, 0, 10)});
  check(!buffer.take(150ms, interpolate), "reused radar evidence");
  check(buffer.take(200ms, interpolate)->size() == 1, "exact match");
  buffer.push(300ms, {make(2, 4, 10)});
  check(!buffer.take(421ms, interpolate), "stale radar accepted");
}

void fusion()
{
  auto lidar = make(1, 0, 3);
  auto radar = make(2, 0, -4);
  check(!core::RadarFusion<Object>::applyVelocity(lidar, radar), "opposing motion");
  auto & q = radar.kinematics.pose_with_covariance.pose.orientation;
  q.w = q.z = std::sqrt(0.5);
  radar.kinematics.twist_with_covariance.twist.linear.y = -7;
  radar.kinematics.twist_with_covariance.covariance[7] = 3;
  check(core::RadarFusion<Object>::applyVelocity(lidar, radar), "velocity rejected");
  check(std::abs(vx(lidar) - 7) < 1e-9, "local frame projection");
  const auto & cov = lidar.kinematics.twist_with_covariance.covariance;
  check(std::abs(cov[0] - 3) < 1e-9, "projected covariance");
}

void sequence()
{
  core::RadarConfig config;
  config.velocity_ttl = 100ms;
  Engine engine(config);
  const auto first = run(engine, 0ms, batch(make(1, 0, 20)), batch(make(2, 0, 22)));
  check(first.size() == 1 && first[0].object.label == 1, "LiDAR geometry priority");
  check(vx(first[0].object) == 22, "Radar velocity missing");
  const auto id = first[0].global_id;
  const auto next = run(engine, 100ms, batch(make(1, 2.2, 20)), {});
  check(next.at(0).global_id == id && vx(next[0].object) == 22, "prediction or TTL boundary");
  const auto fallback = run(engine, 200ms, batch(make(1, 4.4, 20)), {});
  check(vx(fallback.at(0).object) == 20, "stale velocity retained");
  const auto gap = run(engine, 400ms, {}, {});
  check(gap.size() == 1 && std::abs(x(gap[0].object) - 8.4) < 1e-9, "coasting");
  check(std::abs(gap[0].object.existence_probability - 0.5) < 1e-6, "decay");
  check(run(engine, 500ms, {}, {}).empty(), "publish threshold");
  const auto back = run(engine, 550ms, batch(make(3, 11.4, 20)), {});
  check(back.at(0).global_id == id, "retained identity");
  check(run(engine, 1000ms, {}, {}).empty(), "remove threshold");
  const auto fresh = run(engine, 1050ms, batch(make(3, 21.4, 20)), {});
  check(fresh.at(0).global_id != id, "removed identity resurrected");
}

void radarOnly()
{
  core::RadarConfig config;
  config.radar_spawn = false;
  Engine off(config);
  const auto radar = batch(make(2, 0, 0));
  check(run(off, 0ms, {}, radar).empty(), "radar spawn disabled");
  config.radar_spawn = true;
  Engine on(config);
  const auto first = run(on, 0ms, {}, radar);
  check(first.size() == 1 && first[0].winner == 1, "radar spawn");
  const auto both = run(on, 100ms, batch(make(1, 0, 0)), radar);
  check(both.size() == 1 && both[0].global_id == first[0].global_id, "LiDAR handover");
  const auto keep = run(on, 200ms, {}, radar);
  check(keep.at(0).winner == 0, "lost LiDAR shape");
  for (int ms = 300; ms <= 1000; ms += 100) {
    run(on, std::chrono::milliseconds(ms), {}, radar);
  }
  const auto expired = run(on, 1100ms, {}, radar);
  check(expired.at(0).winner == 1, "expired LiDAR geometry retained");
}
}  // namespace

int main()
{
  alignment();
  fusion();
  sequence();
  radarOnly();
  return 0;
}
