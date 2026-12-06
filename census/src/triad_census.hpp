// triad_census.hpp - global directed triad census (Batagelj & Mrvar, 2001).
//
// Counts all 16 isomorphism classes of directed 3-node subgraphs in
// O(m * max_degree) time without enumerating the (mostly empty) 003 triads.
//
// Reference: V. Batagelj and A. Mrvar, "A subquadratic triad census
// algorithm for large sparse networks with small maximum degree",
// Social Networks 23(3), 2001, pp. 237-243.
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "graph.hpp"

namespace triad {

constexpr int NUM_TRIADS = 16;

// Standard MAN names, same order as networkx.algorithms.triads.TRIAD_NAMES.
constexpr std::array<const char*, NUM_TRIADS> TRIAD_NAMES = {
    "003", "012", "102", "021D", "021U", "021C", "111D", "111U",
    "030T", "030C", "201", "120D", "120U", "120C", "210", "300"};

using Census = std::array<uint64_t, NUM_TRIADS>;

// Maps a 6-bit arc code to a triad type 0..15. For nodes (v, u, w):
//   bit 0: v->u   bit 1: u->v   bit 2: v->w
//   bit 3: w->v   bit 4: u->w   bit 5: w->u
int triad_type(int code);

// Total number of node triples C(n, 3). Throws if it does not fit in 64 bits.
uint64_t total_triads(uint64_t n);

// Global census of the whole graph. Runs in parallel when built with OpenMP;
// the result is identical for any thread count or schedule.
Census triad_census(const Graph& g);

// OpenMP controls (no-ops without OpenMP). set_threads(0) keeps the default.
// Returns the number of threads that will be used.
int set_threads(int threads);
// Loop schedule for the outer loop over nodes (the CLI default is dynamic,1024;
// static is unbalanced because low-numbered nodes do most of the work): "static", "dynamic" or
// "guided"; chunk <= 0 uses the OpenMP default chunk. Returns false if the
// name is unknown.
bool set_schedule(const std::string& kind, int chunk);

}  // namespace triad
