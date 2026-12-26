// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#include "autoware/tracking_object_merger/merger.hpp"

#include <autoware_perception_msgs/msg/tracked_objects.hpp>
#include <mussp/mussp.h>
#include <rclcpp/rclcpp.hpp>

#include <chrono>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace autoware::tracking_object_merger
{
using namespace std::chrono_literals;
using Objects = autoware_perception_msgs::msg::TrackedObjects;
using Engine = core::Merger<autoware_perception_msgs::msg::TrackedObject>;

core::Matches assign(const core::Scores & scores)
{
  std::unordered_map<int, int> direct;
  std::unordered_map<int, int> reverse;
  solve_muSSP(scores, &direct, &reverse);
  return {direct.begin(), direct.end()};
}

class TrackMergerNode : public rclcpp::Node
{
public:
  TrackMergerNode()
  : Node("track_merger"),
    engine_(core::Config{
      {{true, true, true}, {declare_parameter<bool>("secondary_spawn", false), true, true}},
      declare_parameter<double>("gate_m", 2.0),
      std::chrono::milliseconds(declare_parameter<int>("retention_ms", 300))})
  {
    std::random_device random;
    for (size_t i = 0; i < 8; ++i) {
      prefix_[i] = static_cast<uint8_t>(random());
    }
    output_ = create_publisher<Objects>("~/output/objects", 1);
    for (size_t i = 0; i < 2; ++i) {
      inputs_.push_back(create_subscription<Objects>(
        i == 0 ? "~/input/primary" : "~/input/secondary", rclcpp::QoS(5).best_effort(),
        [this, i](Objects::ConstSharedPtr msg) {
          const core::Stamp stamp{rclcpp::Time(msg->header.stamp).nanoseconds()};
          if (last_ && stamp <= *last_) {
            return;
          }
          pending_[stamp].messages[i] = msg;
          flush();
        }));
    }
    timer_ = create_wall_timer(5ms, [this]() { flush(); });
  }

private:
  struct Frame
  {
    std::chrono::steady_clock::time_point arrival = std::chrono::steady_clock::now();
    std::array<Objects::ConstSharedPtr, 2> messages{};
  };

  void flush()
  {
    while (!pending_.empty()) {
      const auto & [stamp, frame] = *pending_.begin();
      const auto & messages = frame.messages;
      if (
        (!messages[0] || !messages[1]) && pending_.size() < 20 &&
        std::chrono::steady_clock::now() - frame.arrival < 30ms) {
        return;
      }
      if (messages[0] && !messages[0]->header.frame_id.empty()) {
        publishFrame(stamp, frame);
        last_ = stamp;
      }
      pending_.erase(pending_.begin());
    }
  }

  void publishFrame(core::Stamp stamp, const Frame & frame)
  {
    Objects output;
    output.header = frame.messages[0]->header;
    if (frame_id_.empty()) {
      frame_id_ = output.header.frame_id;
    }
    if (output.header.frame_id != frame_id_) {
      RCLCPP_ERROR(get_logger(), "Primary frame changed, dropping snapshot");
      return;
    }
    std::vector<Engine::Batch> batches(2);
    for (size_t i = 0; i < batches.size(); ++i) {
      const auto & msg = frame.messages[i];
      if (!msg) {
        continue;
      }
      if (msg->header.frame_id != frame_id_) {
        RCLCPP_WARN(get_logger(), "Skipping secondary in another frame");
        continue;
      }
      auto & batch = batches[i].emplace();
      for (const auto & object : msg->objects) {
        const auto & p = object.kinematics.pose_with_covariance.pose.position;
        batch.push_back({object.object_id.uuid, p.x, p.y, object});
      }
    }
    for (auto & result : engine_.process(stamp, batches, assign)) {
      auto & id = result.object.object_id.uuid;
      id = prefix_;
      for (size_t i = 0; i < 8; ++i) {
        id[8 + i] = static_cast<uint8_t>(result.global_id >> (8 * i));
      }
      output.objects.push_back(std::move(result.object));
    }
    output_->publish(output);
  }

  Engine engine_;
  core::Id prefix_{};
  std::string frame_id_;
  std::optional<core::Stamp> last_;
  std::map<core::Stamp, Frame> pending_;
  std::vector<rclcpp::Subscription<Objects>::SharedPtr> inputs_;
  rclcpp::Publisher<Objects>::SharedPtr output_;
  rclcpp::TimerBase::SharedPtr timer_;
};
}  // namespace autoware::tracking_object_merger

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<autoware::tracking_object_merger::TrackMergerNode>());
  rclcpp::shutdown();
  return 0;
}
