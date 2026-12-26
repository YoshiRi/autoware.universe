// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#ifndef AUTOWARE__TRACKING_OBJECT_MERGER__RADAR_ALIGNMENT_HPP_
#define AUTOWARE__TRACKING_OBJECT_MERGER__RADAR_ALIGNMENT_HPP_

#include "autoware/tracking_object_merger/lidar_radar.hpp"

#include <iterator>
#include <map>
#include <optional>
#include <vector>

namespace autoware::tracking_object_merger::core
{
// The lower endpoint is the evidence. The upper endpoint refines its position only.
// Never generate a hit twice from the same lower endpoint or spawn future-only objects.
template <class Object>
class RadarAlignment
{
public:
  using Frame = std::vector<Object>;

  RadarAlignment(Stamp timeout, Stamp tolerance) : timeout_(timeout), tolerance_(tolerance)
  {
    if (timeout.count() <= 0 || tolerance.count() < 0) {
      throw std::invalid_argument("invalid radar timing");
    }
  }

  void push(Stamp stamp, const Frame & objects)
  {
    if (consumed_ && stamp <= *consumed_) {
      return;
    }
    buffer_.insert_or_assign(stamp, objects);
    const auto newest = buffer_.rbegin()->first;
    while (newest - buffer_.begin()->first > timeout_ || buffer_.size() > 256) {
      buffer_.erase(buffer_.begin());
    }
  }

  template <class Interpolate>
  std::optional<Frame> take(Stamp now, Interpolate interpolate)
  {
    const auto next = buffer_.upper_bound(now);
    if (next == buffer_.begin()) {
      return std::nullopt;
    }
    const auto & [stamp, objects] = *std::prev(next);
    const auto age = now - stamp;
    consumed_ = stamp;
    std::optional<Frame> result;
    if (age <= tolerance_ && age <= timeout_) {
      auto & aligned = result.emplace();
      for (const auto & obj : objects) {
        if (age.count() > 0 && next != buffer_.end() && next->first - now <= tolerance_ &&
          obj.object_id.uuid != Id{}) {
          const auto & future = next->second;
          const auto match = std::find_if(future.begin(), future.end(), [&](const auto & other) {
            return other.object_id.uuid == obj.object_id.uuid;
          });
          if (match != future.end()) {
            aligned.push_back(interpolate(obj, *match, seconds(age) / seconds(next->first - stamp)));
            continue;
          }
        }
        aligned.push_back(Motion<Object>::predict(obj, age));
      }
    }
    buffer_.erase(buffer_.begin(), next);
    return result;
  }

private:
  Stamp timeout_;
  Stamp tolerance_;
  std::optional<Stamp> consumed_;
  std::map<Stamp, Frame> buffer_;
};
}  // namespace autoware::tracking_object_merger::core

#endif  // AUTOWARE__TRACKING_OBJECT_MERGER__RADAR_ALIGNMENT_HPP_
