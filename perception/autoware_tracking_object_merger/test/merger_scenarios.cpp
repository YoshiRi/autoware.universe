// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#include "autoware/tracking_object_merger/merger.hpp"

#include <chrono>
#include <stdexcept>
#include <vector>

namespace
{
using namespace std::chrono_literals;
namespace core = autoware::tracking_object_merger::core;
using Engine = core::Merger<int>;

void check(bool ok)
{
  if (!ok) {
    throw std::runtime_error("merger scenario failed");
  }
}

// Single-row fixtures isolate core behaviour from the production assignment solver.
core::Matches solve(const core::Scores & scores)
{
  check(scores.size() == 1);
  const auto & row = scores.front();
  const auto best = std::max_element(row.begin(), row.end());
  return {{0, static_cast<size_t>(best - row.begin())}};
}

Engine::Batch sample(uint8_t id, double x, int payload)
{
  return std::vector<Engine::Sample>{{{id}, x, 0.0, payload}};
}
}  // namespace

int main()
{
  Engine engine({{{}, {false, true, true}}, 2.0, 300ms});
  const Engine::Batch empty = std::vector<Engine::Sample>{};
  const auto a = sample(1, 0.0, 10);
  const auto b = sample(2, 0.3, 20);
  check(engine.process(0ms, {empty, b}, solve).empty());
  auto out = engine.process(100ms, {a, b}, solve);
  check(out.size() == 1 && out.front().object == 10);
  const auto id = out.front().global_id;
  out = engine.process(200ms, {empty, b}, solve);
  check(out.size() == 1 && out.front().global_id == id && out.front().object == 20);
  check(engine.process(300ms, {empty, std::nullopt}, solve).empty());
  out = engine.process(499ms, {sample(3, 0.5, 30), empty}, solve);
  check(out.size() == 1 && out.front().global_id == id);
  out = engine.process(799ms, {a, empty}, solve);
  check(out.size() == 1 && out.front().global_id != id);
  const auto second = out.front().global_id;
  out = engine.process(800ms, {sample(1, 20.0, 10), empty}, solve);
  check(out.size() == 1 && out.front().global_id != second);
  try {
    engine.process(800ms, {a, b}, solve);
    return 1;
  } catch (const std::invalid_argument &) {
  }
  engine.reset();
  out = engine.process(0ms, {a, empty}, solve);
  check(out.size() == 1 && out.front().global_id == id);
  const std::vector<Engine::Sample> candidates{{{4}, 0.0, 0.0, 40}, {{1}, 0.4, 0.0, 10}};
  out = engine.process(10ms, {candidates, empty}, solve);
  check(out.size() == 2 && out.front().object == 10);
  return 0;
}
