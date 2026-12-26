// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#ifndef AUTOWARE__TRACKING_OBJECT_MERGER__MERGER_HPP_
#define AUTOWARE__TRACKING_OBJECT_MERGER__MERGER_HPP_

#include "autoware/tracking_object_merger/association.hpp"
#include "autoware/tracking_object_merger/fusion.hpp"
#include "autoware/tracking_object_merger/lifecycle.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace autoware::tracking_object_merger::core
{
// Sources are ranked by index. All present batches share the same timestamp and frame.
// An absent batch means unavailable. An empty batch means observed with no tracks.
template <class Payload>
class Merger
{
public:
  using Sample = Observation<Payload>;
  using Batch = std::optional<std::vector<Sample>>;

  explicit Merger(const Config & config)
  : count_(config.sources.size()), association_(config), lifecycle_(config)
  {
    if (
      config.sources.empty() || !std::isfinite(config.gate) || config.gate <= 0 ||
      config.retention.count() <= 0) {
      throw std::invalid_argument("invalid merger configuration");
    }
  }

  void reset()
  {
    tracks_.clear();
    last_.reset();
    next_ = 1;
  }

  template <class Solver>
  std::vector<Result<Payload>> process(Stamp now, const std::vector<Batch> & input, Solver solve)
  {
    return processWith(
      now, input,
      [&](const auto & tracks, size_t source, const auto & batch) {
        return association_.assign(tracks, source, batch, now, solve);
      },
      [&](auto & track, const auto & decision) {
        auto result = fusion_.fuse(track, decision.eligible, now);
        if (result) {
          const auto & sample = track.history.at(result->winner).sample;
          track.x = sample.x;
          track.y = sample.y;
        }
        return result;
      },
      [](const auto &) { return false; });
  }

  // Inject sensor-specific scoring and output policies without exposing the track store.
  template <class Assign, class Finish, class Remove>
  std::vector<Result<Payload>> processWith(
    Stamp now, const std::vector<Batch> & input, Assign assign, Finish finish, Remove remove)
  {
    if (input.size() != count_ || (last_ && now <= *last_)) {
      throw std::invalid_argument("invalid source count or non-increasing timestamp");
    }
    last_ = now;
    tracks_.erase(
      std::remove_if(
        tracks_.begin(), tracks_.end(),
        [&](const Track<Payload> & t) { return lifecycle_.expired(now, t.support); }),
      tracks_.end());

    for (size_t source = 0; source < input.size(); ++source) {
      if (!input[source]) {
        continue;
      }
      const auto & batch = *input[source];
      const auto assignment = assign(tracks_, source, batch);
      for (const auto & [i, j] : assignment.matches) {
        tracks_.at(i).history.insert_or_assign(source, Entry<Payload>{batch[j], now});
      }
      if (!lifecycle_.canSpawn(source)) {
        continue;
      }
      for (size_t j = 0; j < batch.size(); ++j) {
        const auto & obs = batch[j];
        if (!assignment.used[j] && std::isfinite(obs.x) && std::isfinite(obs.y)) {
          Track<Payload> track{next_++, obs.x, obs.y, now, false, {}};
          track.history.emplace(source, Entry<Payload>{obs, now});
          tracks_.push_back(std::move(track));
        }
      }
    }

    std::vector<Result<Payload>> output;
    for (auto & track : tracks_) {
      const auto decision = lifecycle_.evaluate(track, now);
      track.support = decision.support;
      track.confirmed = decision.confirmed;
      auto result = finish(track, decision);
      if (result) {
        output.push_back(std::move(*result));
      }
    }
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), remove), tracks_.end());
    return output;
  }

private:
  size_t count_;
  Association association_;
  Lifecycle lifecycle_;
  Fusion fusion_;
  std::vector<Track<Payload>> tracks_;
  std::optional<Stamp> last_;
  uint64_t next_ = 1;
};
}  // namespace autoware::tracking_object_merger::core

#endif  // AUTOWARE__TRACKING_OBJECT_MERGER__MERGER_HPP_
