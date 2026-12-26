// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#ifndef AUTOWARE__TRACKING_OBJECT_MERGER__FUSION_HPP_
#define AUTOWARE__TRACKING_OBJECT_MERGER__FUSION_HPP_

#include "autoware/tracking_object_merger/merger_types.hpp"

#include <algorithm>

namespace autoware::tracking_object_merger::core
{
class Fusion
{
public:
  // Lower source indices have priority. Keep the complete payload coherent.
  template <class Payload>
  std::optional<Result<Payload>> fuse(
    const Track<Payload> & track, const std::vector<size_t> & eligible, Stamp now) const
  {
    std::optional<size_t> winner;
    for (const auto source : eligible) {
      const auto it = track.history.find(source);
      if (it != track.history.end() && it->second.stamp == now && (!winner || source < *winner)) {
        winner = source;
      }
    }
    if (!winner) {
      return std::nullopt;
    }
    return Result<Payload>{track.id, *winner, track.history.at(*winner).sample.object};
  }
};
}  // namespace autoware::tracking_object_merger::core

#endif  // AUTOWARE__TRACKING_OBJECT_MERGER__FUSION_HPP_
