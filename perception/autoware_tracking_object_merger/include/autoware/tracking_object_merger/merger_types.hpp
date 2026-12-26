// Copyright 2026 Yoshi Ri
// SPDX-License-Identifier: Apache-2.0

#ifndef AUTOWARE__TRACKING_OBJECT_MERGER__MERGER_TYPES_HPP_
#define AUTOWARE__TRACKING_OBJECT_MERGER__MERGER_TYPES_HPP_

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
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


template <class Payload>
struct Entry
{
  Observation<Payload> sample;
  Stamp stamp;
};

template <class Payload>
struct Track
{
  uint64_t id;
  double x;
  double y;
  Stamp support;
  bool confirmed;
  std::map<size_t, Entry<Payload>> history;
  std::optional<Entry<Payload>> estimate{};
  double probability = 0.0;
};
}  // namespace autoware::tracking_object_merger::core

#endif  // AUTOWARE__TRACKING_OBJECT_MERGER__MERGER_TYPES_HPP_
