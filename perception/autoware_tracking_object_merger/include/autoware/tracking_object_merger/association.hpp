// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#ifndef AUTOWARE__TRACKING_OBJECT_MERGER__ASSOCIATION_HPP_
#define AUTOWARE__TRACKING_OBJECT_MERGER__ASSOCIATION_HPP_

#include "autoware/tracking_object_merger/merger_types.hpp"

#include <cmath>

namespace autoware::tracking_object_merger::core
{
struct Assignment
{
  Matches matches;
  std::vector<bool> used;
};

class Association
{
public:
  explicit Association(const Config & config) : gate_(config.gate), retention_(config.retention) {}

  template <class Payload, class Solver>
  Assignment assign(
    const std::vector<Track<Payload>> & tracks, size_t source,
    const std::vector<Observation<Payload>> & batch, Stamp now, Solver && solve) const
  {
    return assignWithScore(
      tracks, source, batch, now, solve, [&](size_t, const auto & track, const auto & obs) {
        const double distance = std::hypot(track.x - obs.x, track.y - obs.y);
        return distance < gate_ ? 1.0 - distance / gate_ : 0.0;
      });
  }

  template <class Payload, class Solver, class Score>
  Assignment assignWithScore(
    const std::vector<Track<Payload>> & tracks, size_t source,
    const std::vector<Observation<Payload>> & batch, Stamp now, Solver && solve, Score score) const
  {
    Scores scores(tracks.size(), std::vector<double>(batch.size()));
    for (size_t i = 0; i < tracks.size(); ++i) {
      const auto & track = tracks[i];
      const auto it = track.history.find(source);
      for (size_t j = 0; j < batch.size(); ++j) {
        const auto & obs = batch[j];
        const double value = score(i, track, obs);
        if (std::isfinite(value) && value > 0) {
          const bool known = it != track.history.end() && now - it->second.stamp < retention_ &&
            obs.id != Id{} && it->second.sample.id == obs.id;
          scores[i][j] = value + (known ? 1.0 : 0.0);
        }
      }
    }

    const auto matches = scores.empty() || batch.empty() ? Matches{} : solve(scores);
    Assignment result{{}, std::vector<bool>(batch.size())};
    for (const auto & [i, j] : matches) {
      if (scores.at(i).at(j) <= 0 || result.used.at(j)) {
        continue;
      }
      result.used[j] = true;
      result.matches.emplace(i, j);
    }
    return result;
  }

private:
  double gate_;
  Stamp retention_;
};
}  // namespace autoware::tracking_object_merger::core

#endif  // AUTOWARE__TRACKING_OBJECT_MERGER__ASSOCIATION_HPP_
