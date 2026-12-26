// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#ifndef AUTOWARE__TRACKING_OBJECT_MERGER__MERGER_HPP_
#define AUTOWARE__TRACKING_OBJECT_MERGER__MERGER_HPP_

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace autoware::tracking_object_merger::core
{
using Stamp = std::chrono::nanoseconds;
using Id = std::array<uint8_t, 16>;
using Scores = std::vector<std::vector<double>>;
using Matches = std::map<size_t, size_t>;

struct Policy
{
  bool spawn = true;
  bool confirm = true;
  bool sustain = true;
};

struct Config
{
  std::vector<Policy> sources;
  double gate = 2.0;
  Stamp retention = std::chrono::milliseconds(300);
};

template <class Payload>
struct Observation
{
  Id id;
  double x;
  double y;
  Payload object;
};

template <class Payload>
struct Result
{
  uint64_t global_id;
  size_t winner;
  Payload object;
};

// Sources are ranked by index. All present batches share the same timestamp and frame.
// An absent batch means unavailable. An empty batch means observed with no tracks.
template <class Payload>
class Merger
{
public:
  using Sample = Observation<Payload>;
  using Batch = std::optional<std::vector<Sample>>;

  explicit Merger(Config config) : config_(std::move(config))
  {
    if (
      config_.sources.empty() || !std::isfinite(config_.gate) || config_.gate <= 0 ||
      config_.retention.count() <= 0) {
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
    if (input.size() != config_.sources.size() || (last_ && now <= *last_)) {
      throw std::invalid_argument("invalid source count or non-increasing timestamp");
    }
    last_ = now;
    tracks_.erase(
      std::remove_if(
        tracks_.begin(), tracks_.end(),
        [&](const Track & t) { return now - t.support >= config_.retention; }),
      tracks_.end());

    for (auto & track : tracks_) {
      track.winner.reset();
    }
    for (size_t source = 0; source < input.size(); ++source) {
      if (input[source]) {
        associate(source, *input[source], now, solve);
      }
    }

    std::vector<Result<Payload>> output;
    for (auto & track : tracks_) {
      // Retain identity during gaps, never publish stale geometry.
      if (!track.winner) {
        continue;
      }
      const auto winner = *track.winner;
      const auto & sample = track.history.at(winner).sample;
      track.x = sample.x;
      track.y = sample.y;
      if (track.confirmed) {
        output.push_back({track.id, winner, sample.object});
      }
    }
    return output;
  }

private:
  struct Entry
  {
    Sample sample;
    Stamp stamp;
  };

  struct Track
  {
    uint64_t id;
    double x;
    double y;
    Stamp support;
    bool confirmed;
    std::optional<size_t> winner;
    std::map<size_t, Entry> history;
  };

  template <class Solver>
  void associate(size_t source, const std::vector<Sample> & batch, Stamp now, Solver & solve)
  {
    const auto policy = config_.sources[source];
    Scores scores(tracks_.size(), std::vector<double>(batch.size()));
    for (size_t i = 0; i < tracks_.size(); ++i) {
      const auto & track = tracks_[i];
      const auto it = track.history.find(source);
      for (size_t j = 0; j < batch.size(); ++j) {
        const auto & obs = batch[j];
        const double distance = std::hypot(track.x - obs.x, track.y - obs.y);
        if (distance < config_.gate) {
          const bool known = it != track.history.end() && now - it->second.stamp < config_.retention &&
            obs.id != Id{} && it->second.sample.id == obs.id;
          scores[i][j] = 1.0 - distance / config_.gate + (known ? 1.0 : 0.0);
        }
      }
    }

    const auto matches = scores.empty() || batch.empty() ? Matches{} : solve(scores);
    std::vector<bool> used(batch.size());
    for (const auto & [i, j] : matches) {
      if (scores.at(i).at(j) <= 0 || used.at(j)) {
        continue;
      }
      used[j] = true;
      auto & track = tracks_.at(i);
      track.history.insert_or_assign(source, Entry{batch[j], now});
      if ((!track.confirmed && policy.confirm) || (track.confirmed && policy.sustain)) {
        track.confirmed = true;
        track.support = now;
        if (!track.winner) {
          track.winner = source;
        }
      }
    }

    for (size_t j = 0; j < batch.size(); ++j) {
      const auto & obs = batch[j];
      if (!used[j] && policy.spawn && std::isfinite(obs.x) && std::isfinite(obs.y)) {
        Track track{next_++, obs.x, obs.y, now, policy.confirm, std::nullopt, {}};
        if (policy.confirm) {
          track.winner = source;
        }
        track.history.emplace(source, Entry{obs, now});
        tracks_.push_back(std::move(track));
      }
    }
  }

  Config config_;
  std::vector<Track> tracks_;
  std::optional<Stamp> last_;
  uint64_t next_ = 1;
};
}  // namespace autoware::tracking_object_merger::core

#endif  // AUTOWARE__TRACKING_OBJECT_MERGER__MERGER_HPP_
