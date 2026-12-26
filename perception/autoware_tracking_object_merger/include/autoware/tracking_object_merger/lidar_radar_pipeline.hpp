// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#ifndef AUTOWARE__TRACKING_OBJECT_MERGER__LIDAR_RADAR_PIPELINE_HPP_
#define AUTOWARE__TRACKING_OBJECT_MERGER__LIDAR_RADAR_PIPELINE_HPP_

#include "autoware/tracking_object_merger/association/data_association.hpp"
#include "autoware/tracking_object_merger/radar_alignment.hpp"
#include "autoware/tracking_object_merger/utils/utils.hpp"

#include <memory>
#include <random>
#include <string>
#include <unordered_map>

namespace autoware::tracking_object_merger
{
class LidarRadarPipeline
{
public:
  using Gates = std::unordered_map<std::string, std::unique_ptr<DataAssociation>>;
  using Engine = core::LidarRadarMerger<TrackedObject>;
  struct Output
  {
    TrackedObjects merged;
    std::optional<TrackedObjects> radar;
  };

  static core::Stamp duration(double value)
  {
    if (!std::isfinite(value) || value < 0 || value > 1e9) {
      throw std::invalid_argument("invalid duration in seconds");
    }
    return std::chrono::duration_cast<core::Stamp>(std::chrono::duration<double>(value));
  }

  LidarRadarPipeline(
    const core::RadarConfig & config, double timeout, double tolerance, const Gates & gates)
  : alignment_(duration(timeout), duration(tolerance)), engine_(config), gates_(gates)
  {
    std::random_device random;
    for (size_t i = 0; i < 8; ++i) {
      prefix_[i] = static_cast<uint8_t>(random());
    }
  }

  void pushRadar(const TrackedObjects & frame)
  {
    alignment_.push(stamp(frame), frame.objects);
  }

  std::optional<Output> process(const TrackedObjects & lidar)
  {
    const auto now = stamp(lidar);
    if (last_ && now <= *last_) {
      return std::nullopt;
    }
    last_ = now;
    Output out;
    out.merged.header = lidar.header;
    auto radar = alignment_.take(now, [](const auto & a, const auto & b, double weight) {
      return utils::linearInterpolationForTrackedObject(a, b, weight);
    });
    std::vector<Engine::Batch> inputs(2);
    inputs[0] = observations(lidar);
    if (radar) {
      auto & debug = out.radar.emplace();
      debug.header = lidar.header;
      debug.objects = std::move(*radar);
      inputs[1] = observations(debug);
    }
    const auto score = [&](size_t source, bool has_lidar, const auto & obj, const auto & ref) {
      const char * key = source == 0 ? (has_lidar ? "lidar-lidar" : "lidar-radar")
                                     : (has_lidar ? "lidar-radar" : "radar-radar");
      return gates_.at(key)->calcScoreBetweenObjects(obj, ref);
    };
    const auto solve = [&](const core::Scores & scores) {
      Eigen::MatrixXd matrix(
        static_cast<Eigen::Index>(scores.size()), static_cast<Eigen::Index>(scores.front().size()));
      for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
        for (Eigen::Index j = 0; j < matrix.cols(); ++j) {
          matrix(i, j) = scores[static_cast<size_t>(i)][static_cast<size_t>(j)];
        }
      }
      std::unordered_map<int, int> direct;
      std::unordered_map<int, int> reverse;
      gates_.at("lidar-lidar")->assign(matrix, direct, reverse);
      return core::Matches(direct.begin(), direct.end());
    };
    for (auto & result : engine_.process(now, inputs, score, solve)) {
      auto & id = result.object.object_id.uuid;
      id = prefix_;
      for (size_t i = 0; i < 8; ++i) {
        id[8 + i] = static_cast<uint8_t>(result.global_id >> (8 * i));
      }
      out.merged.objects.push_back(std::move(result.object));
    }
    return out;
  }

private:
  static core::Stamp stamp(const TrackedObjects & frame)
  {
    const auto & time = frame.header.stamp;
    return std::chrono::seconds(time.sec) + core::Stamp(time.nanosec);
  }

  static Engine::Batch observations(const TrackedObjects & frame)
  {
    std::vector<core::Observation<TrackedObject>> batch;
    batch.reserve(frame.objects.size());
    for (const auto & obj : frame.objects) {
      const auto & p = obj.kinematics.pose_with_covariance.pose.position;
      const auto & v = obj.kinematics.twist_with_covariance.twist.linear;
      if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(v.x) && std::isfinite(v.y)) {
        batch.push_back(core::Motion<TrackedObject>::sample(obj));
      }
    }
    return batch;
  }

  core::RadarAlignment<TrackedObject> alignment_;
  Engine engine_;
  const Gates & gates_;
  core::Id prefix_{};
  std::optional<core::Stamp> last_;
};
}  // namespace autoware::tracking_object_merger

#endif  // AUTOWARE__TRACKING_OBJECT_MERGER__LIDAR_RADAR_PIPELINE_HPP_
