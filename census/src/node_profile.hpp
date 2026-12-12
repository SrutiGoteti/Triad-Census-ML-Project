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
#include <memory>
#include <utility>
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

// Allocator that leaves new elements uninitialised, so large count tables can
// be zeroed in parallel (first touch) instead of by one serial memset.
template <class T>
struct NoInitAlloc : std::allocator<T> {
    template <class U> struct rebind { using other = NoInitAlloc<U>; };
    NoInitAlloc() = default;
    template <class U> NoInitAlloc(const NoInitAlloc<U>&) {}
    template <class U> void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }
    template <class U, class... A> void construct(U* p, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};

struct NodeProfiles {
    uint32_t n = 0;
    std::vector<uint64_t, NoInitAlloc<uint64_t>> counts;  // row-major, n x NUM_ROLES
    uint64_t at(uint32_t v, int r) const { return counts[static_cast<size_t>(v) * NUM_ROLES + r]; }
};

// How threads add up counts for nodes other than the one they are processing:
//   Atomic  - one shared table, atomic adds (low memory)
//   Private - one table per thread, summed at the end (no atomics, needs
//             threads x n x 38 x 8 bytes)
//   Auto    - Private if that fits under the memory budget AND the tables are
//             small next to the work (sum of deg(v)+deg(u) over pairs), else Atomic
enum class Accum { Auto, Atomic, Private };
void set_accum(Accum a, uint64_t budget_bytes = 0);   // budget 0 keeps the current (default 2 GiB)
Accum accum_used();                                    // mode chosen by the last node_profiles() call

NodeProfiles node_profiles(const Graph& g);

// Collapse roles to the 16 types for one node.
Census type_counts(const NodeProfiles& p, uint32_t v);

}  // namespace triad
