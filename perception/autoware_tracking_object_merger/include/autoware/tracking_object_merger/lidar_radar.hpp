// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#ifndef AUTOWARE__TRACKING_OBJECT_MERGER__LIDAR_RADAR_HPP_
#define AUTOWARE__TRACKING_OBJECT_MERGER__LIDAR_RADAR_HPP_

#include "autoware/tracking_object_merger/merger.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace autoware::tracking_object_merger::core
{
struct RadarConfig
{
  double lidar = 0.7;
  double radar = 0.6;
  double publish = 0.5;
  double remove = 0.3;
  double decay_per_second = 1.0;
  Stamp retention = std::chrono::seconds(1);
  Stamp velocity_ttl = std::chrono::milliseconds(300);
  bool radar_spawn = true;
};

inline double seconds(Stamp dt)
{
  return std::chrono::duration<double>(dt).count();
}

class Existence
{
public:
  explicit Existence(RadarConfig config) : config_(config)
  {
    const auto valid = [](double p) { return p >= 0 && p <= 1; };
    if (
      !valid(config.lidar) || !valid(config.radar) || !valid(config.publish) ||
      !valid(config.remove) || config.remove > config.publish ||
      !std::isfinite(config.decay_per_second) || config.decay_per_second < 0 ||
      config.velocity_ttl.count() < 0 || config.retention.count() <= 0) {
      throw std::invalid_argument("invalid LiDAR/Radar lifecycle parameters");
    }
  }

  double update(double previous, Stamp elapsed, const Decision & decision) const
  {
    double value = std::max(0.0, previous - seconds(elapsed) * config_.decay_per_second);
    for (const auto source : decision.eligible) {
      value = std::max(value, source == 0 ? config_.lidar : config_.radar);
    }
    return value;
  }

  bool publish(double p) const { return p + 1e-12 >= config_.publish; }
  bool remove(double p) const { return p + 1e-12 < config_.remove; }

private:
  RadarConfig config_;
};

// Operations on TrackedObject fields, independent of node, TF and clock APIs.
template <class Object>
class Motion
{
public:
  static double yaw(const Object & obj)
  {
    const auto & q = obj.kinematics.pose_with_covariance.pose.orientation;
    return std::atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z));
  }

  static Object predict(Object obj, Stamp dt)
  {
    auto & p = obj.kinematics.pose_with_covariance.pose.position;
    const auto & v = obj.kinematics.twist_with_covariance.twist.linear;
    const double c = std::cos(yaw(obj));
    const double s = std::sin(yaw(obj));
    p.x += (c * v.x - s * v.y) * seconds(dt);
    p.y += (s * v.x + c * v.y) * seconds(dt);
    return obj;
  }

  static Observation<Object> sample(const Object & obj)
  {
    const auto & p = obj.kinematics.pose_with_covariance.pose.position;
    return {obj.object_id.uuid, p.x, p.y, obj};
  }
};

template <class Object>
class RadarFusion
{
public:
  explicit RadarFusion(Stamp ttl) : ttl_(ttl) {}

  static bool applyVelocity(Object & lidar, const Object & radar)
  {
    auto & target = lidar.kinematics.twist_with_covariance;
    const auto & src = radar.kinematics.twist_with_covariance;
    const double angle = Motion<Object>::yaw(radar) - Motion<Object>::yaw(lidar);
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double vx = c * src.twist.linear.x - s * src.twist.linear.y;
    const double vy = s * src.twist.linear.x + c * src.twist.linear.y;
    const auto & v = target.twist.linear;
    const auto & cov = src.covariance;
    const double variance = c * c * cov[0] + s * s * cov[7] - c * s * (cov[1] + cov[6]);
    if (
      !std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(variance) || variance < 0 ||
      vx * v.x + vy * v.y < 0) {
      return false;
    }
    target.twist.linear.x = vx;
    // Unknown cross-source correlations are not copied from the LiDAR estimate.
    target.covariance[0] = variance;
    for (size_t i = 1; i < 6; ++i) {
      target.covariance[i] = target.covariance[6 * i] = 0.0;
    }
    return true;
  }

  Object fuse(const Track<Object> & track, Stamp now, Stamp retention) const
  {
    const auto lidar = track.history.find(0);
    const auto radar = track.history.find(1);
    if (lidar == track.history.end() || now - lidar->second.stamp >= retention) {
      const auto & last = track.history.at(1);
      return Motion<Object>::predict(last.sample.object, now - last.stamp);
    }
    const auto & last = lidar->second;
    Object obj = last.sample.object;
    if (track.estimate && last.stamp < now && track.estimate->stamp >= last.stamp) {
      // Integrate the last fused velocity, then restore LiDAR attributes for fallback.
      const auto predicted = Motion<Object>::predict(
        track.estimate->sample.object, now - track.estimate->stamp);
      obj.kinematics.pose_with_covariance.pose.position =
        predicted.kinematics.pose_with_covariance.pose.position;
    }
    if (radar != track.history.end() && now - radar->second.stamp <= ttl_) {
      applyVelocity(obj, radar->second.sample.object);
    }
    return obj;
  }

private:
  Stamp ttl_;
};

template <class Object>
class LidarRadarMerger
{
public:
  using Engine = Merger<Object>;
  using Batch = typename Engine::Batch;

  explicit LidarRadarMerger(const RadarConfig & config)
  : config_(config),
    existence_(config),
    fusion_(config.velocity_ttl),
    association_(Config{{}, 1.0, config.retention}),
    engine_(Config{{{}, {config.radar_spawn, true, true}}, 1.0, config.retention})
  {
  }

  // Score selects the LiDAR/LiDAR, LiDAR/Radar or Radar/Radar matrix.
  template <class Score, class Solver>
  std::vector<Result<Object>> process(
    Stamp now, const std::vector<Batch> & inputs, Score score, Solver solve)
  {
    const auto assign = [&](const auto & tracks, size_t source, const auto & batch) {
      // Cache one prediction per track, not one payload copy per candidate pair.
      std::vector<Object> references;
      if (!batch.empty()) {
        references.reserve(tracks.size());
        for (const auto & track : tracks) {
          const auto lidar = track.history.find(0);
          if (lidar != track.history.end() && lidar->second.stamp == now) {
            references.push_back(lidar->second.sample.object);
          } else {
            const auto & last = track.estimate.value();
            references.push_back(Motion<Object>::predict(last.sample.object, now - last.stamp));
          }
        }
      }
      return association_.assignWithScore(
        tracks, source, batch, now, solve, [&](size_t index, const auto & track, const auto & obs) {
          const auto lidar = track.history.find(0);
          const bool has_lidar =
            lidar != track.history.end() && now - lidar->second.stamp < config_.retention;
          return score(source, has_lidar, obs.object, references[index]);
        });
    };
    const auto finish = [&](Track<Object> & track, const Decision & decision)
      -> std::optional<Result<Object>> {
      const Stamp dt = track.estimate ? now - track.estimate->stamp : Stamp::zero();
      track.probability = existence_.update(track.probability, dt, decision);
      auto obj = fusion_.fuse(track, now, config_.retention);
      obj.existence_probability = static_cast<float>(track.probability);
      track.estimate = Entry<Object>{Motion<Object>::sample(obj), now};
      track.x = track.estimate->sample.x;
      track.y = track.estimate->sample.y;
      if (!existence_.publish(track.probability)) {
        return std::nullopt;
      }
      const auto lidar = track.history.find(0);
      const bool has_lidar =
        lidar != track.history.end() && now - lidar->second.stamp < config_.retention;
      return Result<Object>{track.id, has_lidar ? 0U : 1U, std::move(obj)};
    };
    return engine_.processWith(now, inputs, assign, finish, [&](const auto & track) {
      return existence_.remove(track.probability);
    });
  }

private:
  RadarConfig config_;
  Existence existence_;
  RadarFusion<Object> fusion_;
  Association association_;
  Engine engine_;
};
}  // namespace autoware::tracking_object_merger::core

#endif  // AUTOWARE__TRACKING_OBJECT_MERGER__LIDAR_RADAR_HPP_
