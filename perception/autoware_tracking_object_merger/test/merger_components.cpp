// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#include "autoware/tracking_object_merger/association.hpp"
#include "autoware/tracking_object_merger/fusion.hpp"
#include "autoware/tracking_object_merger/lifecycle.hpp"
#include "autoware/tracking_object_merger/merger.hpp"

#include <chrono>
#include <stdexcept>
#include <vector>

namespace
{
using namespace std::chrono_literals;
namespace core = autoware::tracking_object_merger::core;
using Track = core::Track<int>;
using Sample = core::Observation<int>;

void check(bool condition, const char * message)
{
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void testAssociation()
{
  const core::Association association({{{}}, 2.0, 300ms});
  const Sample a{{1}, 0.0, 0.0, 10};
  const Track track{1, 0.0, 0.0, 0ms, true, {{0, {a, 0ms}}}};
  const std::vector<Track> tracks{track, track};
  const std::vector<Sample> batch{a, {{1}, 2.0, 0.0, 11}, {{}, 0.0, 0.0, 12}};
  const auto result = association.assign(
    tracks, 0, batch, 299ms, [](const core::Scores & scores) {
      check(scores.at(0).at(0) == 2.0, "recent ID bonus missing");
      check(scores.at(0).at(1) == 0.0, "UUID bypassed distance gate");
      check(scores.at(0).at(2) == 1.0, "unexpected bonus");
      return core::Matches{{0, 0}, {1, 0}};
    });
  check(result.matches.size() == 1 && result.used[0], "duplicate assignment");
  const auto expired = association.assign(
    tracks, 0, batch, 300ms, [](const core::Scores & scores) {
      check(scores.at(0).at(0) == 1.0, "expired UUID bonus");
      return core::Matches{{0, 1}};
    });
  check(expired.matches.empty() && !expired.used[1], "zero score accepted");
  const auto empty = association.assign(
    tracks, 0, std::vector<Sample>{}, 301ms, [](const core::Scores &) -> core::Matches {
      throw std::runtime_error("solver called on empty input");
    });
  check(empty.used.empty(), "empty batch consumed");
}

void testLifecycle()
{
  const core::Lifecycle lifecycle({{{true, false, true}, {false, true, false}}, 2.0, 300ms});
  check(lifecycle.canSpawn(0) && !lifecycle.canSpawn(1), "spawn policy");
  Track track{1, 0.0, 0.0, 0ms, false, {}};
  track.history.emplace(0, core::Entry<int>{{{1}, 0.0, 0.0, 10}, 10ms});
  check(!lifecycle.evaluate(track, 10ms).confirmed, "sustain alone confirmed a track");
  track.history.emplace(1, core::Entry<int>{{{2}, 0.0, 0.0, 20}, 10ms});
  const auto first = lifecycle.evaluate(track, 10ms);
  check(first.confirmed && first.eligible == std::vector<size_t>{1}, "confirmation policy");
  track.confirmed = true;
  track.support = first.support;
  track.history.at(1).stamp = 20ms;
  const auto gap = lifecycle.evaluate(track, 20ms);
  check(gap.eligible.empty() && gap.support == 10ms, "confirm-only input extended lifetime");
  track.history.at(0).stamp = 30ms;
  check(lifecycle.evaluate(track, 30ms).support == 30ms, "fresh support ignored");
  check(!lifecycle.expired(309ms, 10ms) && lifecycle.expired(310ms, 10ms), "expiry boundary");
}

void testFusion()
{
  const core::Fusion fusion;
  Track track{42, 0.0, 0.0, 10ms, true, {}};
  track.history.emplace(0, core::Entry<int>{{{1}, 0.0, 0.0, 10}, 10ms});
  track.history.emplace(1, core::Entry<int>{{{2}, 0.0, 0.0, 20}, 10ms});
  const auto both = fusion.fuse(track, {1, 0}, 10ms);
  check(both && both->winner == 0 && both->object == 10, "priority depends on input order");
  track.history.at(1).stamp = 20ms;
  const auto fallback = fusion.fuse(track, {0, 1}, 20ms);
  check(fallback && fallback->global_id == 42 && fallback->object == 20, "stale primary won");
  check(!fusion.fuse(track, {}, 20ms), "ineligible object published");
  check(!fusion.fuse(track, {0, 1}, 30ms), "stale geometry published");
}

void testThreeSources()
{
  core::Merger<int> engine({{{}, {false, true, true}, {false, true, true}}, 2.0, 300ms});
  const auto solve = [](const core::Scores &) { return core::Matches{{0, 0}}; };
  const std::vector<Sample> a{{{1}, 0.0, 0.0, 10}};
  const std::vector<Sample> b{{{2}, 0.1, 0.0, 20}};
  const std::vector<Sample> c{{{3}, 0.2, 0.0, 30}};
  const auto first = engine.process(0ms, {a, b, c}, solve);
  const auto gap = engine.process(10ms, {std::nullopt, std::nullopt, c}, solve);
  const auto back = engine.process(20ms, {a, b, c}, solve);
  check(first.size() == 1 && gap.size() == 1 && back.size() == 1, "duplicate output");
  check(first[0].winner == 0 && gap[0].winner == 2 && back[0].winner == 0, "fallback");
  check(first[0].global_id == gap[0].global_id && gap[0].global_id == back[0].global_id, "ID");
}
}  // namespace

int main()
{
  testAssociation();
  testLifecycle();
  testFusion();
  testThreeSources();
  return 0;
}
