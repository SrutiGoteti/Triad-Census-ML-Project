// node_profile.hpp - per-node triad counts, split by the node's role.
//
// For every node x and every triad {x, y, z} that contains it, we record
// (triad type, role of x). A role is the node's out-degree and in-degree
// inside the triad, e.g. in 021U (a->b<-c) the centre b is "out0_in2" and
// the leaves a, c are "out1_in0". The 16 directed triad types have 36
// roles in total. Summing a node's roles of one type gives how many triads
// of that type it belongs to.
//
// Uses the same Batagelj-Mrvar enumeration as the global census: each
// connected triad is visited once and credited to all three nodes; triads
// with a single connected pair and empty triads are added by formula.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "graph.hpp"
#include "triad_census.hpp"

namespace triad {

constexpr int NUM_ROLES = 36;

struct RoleInfo {
    int type;          // 0..15, index into TRIAD_NAMES
    int out_deg;       // node's out-degree inside the triad (0..2)
    int in_deg;        // node's in-degree inside the triad (0..2)
    std::string name;  // e.g. "021U_out0_in2"
};

// The 36 roles, ordered by triad type, then by (out_deg, in_deg).
const std::vector<RoleInfo>& roles();

// Role of the node at position p (0 = v, 1 = u, 2 = w) in a triad with the
// 6-bit arc code used by triad_type().
int role_of(int code, int position);

struct NodeProfiles {
    uint32_t n = 0;
    std::vector<uint64_t> counts;  // row-major, n x NUM_ROLES
    uint64_t at(uint32_t v, int r) const { return counts[static_cast<size_t>(v) * NUM_ROLES + r]; }
};

NodeProfiles node_profiles(const Graph& g);

// Collapse roles to the 16 types for one node.
Census type_counts(const NodeProfiles& p, uint32_t v);

}  // namespace triad
