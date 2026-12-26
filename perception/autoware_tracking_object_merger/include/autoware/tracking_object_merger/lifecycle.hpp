// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#ifndef AUTOWARE__TRACKING_OBJECT_MERGER__LIFECYCLE_HPP_
#define AUTOWARE__TRACKING_OBJECT_MERGER__LIFECYCLE_HPP_

#include "autoware/tracking_object_merger/merger_types.hpp"

namespace autoware::tracking_object_merger::core
{
struct Decision
{
  Stamp support;
  bool confirmed;
  std::vector<size_t> eligible;
};

class Lifecycle
{
public:
  explicit Lifecycle(const Config & config)
  : policies_(config.sources), retention_(config.retention) {}

  bool expired(Stamp now, Stamp support) const { return now - support >= retention_; }

  bool canSpawn(size_t source) const { return policies_.at(source).spawn; }

  // Evaluate fresh evidence once per snapshot in configured priority order.
  template <class Payload>
  Decision evaluate(const Track<Payload> & track, Stamp now) const
  {
    Decision decision{track.support, track.confirmed, {}};
    for (const auto & [source, entry] : track.history) {
      if (entry.stamp != now) {
        continue;
      }
      const auto & policy = policies_.at(source);
      if (decision.confirmed ? policy.sustain : policy.confirm) {
        decision.confirmed = true;
        decision.support = now;
        decision.eligible.push_back(source);
      }
    }
    return decision;
  }

private:
  std::vector<Policy> policies_;
  Stamp retention_;
};
}  // namespace autoware::tracking_object_merger::core

#endif  // AUTOWARE__TRACKING_OBJECT_MERGER__LIFECYCLE_HPP_
