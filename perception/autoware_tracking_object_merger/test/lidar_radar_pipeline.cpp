// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#include "autoware/tracking_object_merger/lidar_radar_pipeline.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{
using autoware::tracking_object_merger::DataAssociation;
using autoware::tracking_object_merger::LidarRadarPipeline;
using autoware::tracking_object_merger::TrackedObject;
using autoware::tracking_object_merger::TrackedObjects;

void check(bool ok, const char * message)
{
  if (!ok) {
    throw std::runtime_error(message);
  }
}

TrackedObjects frame(uint32_t ms, uint8_t id, double x, double speed, double length)
{
  TrackedObjects msg;
  msg.header.frame_id = "map";
  msg.header.stamp.nanosec = ms * 1000000U;
  TrackedObject obj;
  obj.object_id.uuid[0] = id;
  obj.classification.emplace_back();
  obj.classification.front().label = 1;
  obj.classification.front().probability = 1.0F;
  obj.shape.type = autoware_perception_msgs::msg::Shape::BOUNDING_BOX;
  obj.shape.dimensions.x = length;
  obj.shape.dimensions.y = 2.0;
  obj.shape.dimensions.z = 1.5;
  obj.kinematics.pose_with_covariance.pose.position.x = x;
  obj.kinematics.pose_with_covariance.pose.orientation.w = 1.0;
  obj.kinematics.twist_with_covariance.twist.linear.x = speed;
  msg.objects.push_back(obj);
  return msg;
}
}  // namespace

int main()
{
  LidarRadarPipeline::Gates gates;
  for (const auto * key : {"lidar-lidar", "lidar-radar", "radar-radar"}) {
    gates.emplace(
      key, std::make_unique<DataAssociation>(
        std::vector<int>(100, 1), std::vector<double>(100, 2.0),
        std::vector<double>(100, 3.15), std::vector<double>(100, 0.0),
        std::vector<double>(100, 4.0)));
  }
  LidarRadarPipeline pipeline({}, 0.8, 0.2, gates);
  pipeline.pushRadar(frame(0, 2, 0, 11, 1));
  pipeline.pushRadar(frame(200, 2, 2, 11, 1));
  const auto first = pipeline.process(frame(100, 1, 1, 10, 4));
  check(first && first->radar && first->merged.objects.size() == 1, "initial matching");
  const auto & obj = first->merged.objects.front();
  check(obj.shape.dimensions.x == 4, "wrong geometry");
  check(obj.kinematics.twist_with_covariance.twist.linear.x == 11, "wrong velocity");
  check(first->radar->objects.at(0).kinematics.pose_with_covariance.pose.position.x == 1, "sync");
  check(!pipeline.process(frame(100, 1, 1, 10, 4)), "duplicate stamp");
  auto empty = frame(200, 1, 0, 0, 4);
  empty.objects.clear();
  const auto second = pipeline.process(empty);
  check(second && second->merged.objects.size() == 1, "radar support");
  check(second->merged.objects.front().object_id == obj.object_id, "ID changed");
  check(second->merged.objects.front().shape.dimensions.x == 4, "shape lost");

  LidarRadarPipeline separate({}, 0.8, 0.2, gates);
  separate.pushRadar(frame(0, 2, 0, 30, 1));
  const auto split = separate.process(frame(0, 1, 0, 10, 4));
  check(split && split->merged.objects.size() == 2, "velocity gate ignored");
  return 0;
}
