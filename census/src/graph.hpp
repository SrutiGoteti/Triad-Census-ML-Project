// graph.hpp - directed graph stored for triad census.
//
// Each node keeps ONE sorted list of its neighbours (in- and out- merged),
// and every entry carries direction flags:
//   OUT  = this node -> neighbour
//   IN   = neighbour -> this node
//   OUT|IN = reciprocal (mutual) pair
// This is the layout the Batagelj-Mrvar algorithm wants: N(v) is the
// undirected neighbourhood, and arc directions are read from the flags.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace triad {

constexpr uint8_t OUT = 1;  // v -> u
constexpr uint8_t IN  = 2;  // u -> v

struct Neighbor {
    uint32_t id;    // internal node index (0 .. n-1)
    uint8_t  dir;   // OUT, IN or OUT|IN, seen from the owning node
};

struct LoadStats {
    uint64_t lines_read      = 0;  // data lines (edges) parsed
    uint64_t lines_skipped   = 0;  // comments, headers, blank/bad lines
    uint64_t self_loops      = 0;  // a -> a, dropped (they do not affect triads)
    uint64_t duplicate_arcs  = 0;  // repeated a -> b, counted once
    uint64_t arcs            = 0;  // distinct directed arcs kept
    uint64_t mutual_pairs    = 0;  // pairs with both a -> b and b -> a
    uint64_t isolated_nodes  = 0;  // nodes from --nodes file with no arcs
    bool     header_skipped  = false;  // first line was a "num_nodes num_edges" header
    uint64_t header_nodes    = 0;
    uint64_t header_edges    = 0;
};

class Graph {
public:
    // Optional: register node ids first (e.g. from elliptic_nodes.csv), so
    // nodes without any edge still count towards n. Call before load_edges.
    void load_node_ids(const std::string& path);

    // Edge list: one "src dst" per line. Separators: space, tab, comma or
    // semicolon. Lines starting with '#' or '%' and non-numeric header lines
    // are skipped, and so is a numeric "num_nodes num_edges" first line when
    // it matches the file. Node ids can be any 64-bit integers (they are remapped).
    void load_edges(const std::string& path);

    uint32_t num_nodes() const { return static_cast<uint32_t>(orig_id_.size()); }
    const LoadStats& stats() const { return stats_; }

    // Neighbours of v, sorted by id.
    const Neighbor* begin(uint32_t v) const { return adj_.data() + offset_[v]; }
    const Neighbor* end(uint32_t v)   const { return adj_.data() + offset_[v + 1]; }
    uint32_t degree(uint32_t v) const { return static_cast<uint32_t>(offset_[v + 1] - offset_[v]); }

    // Original id of an internal node (needed for per-node output in Phase 2).
    int64_t original_id(uint32_t v) const { return orig_id_[v]; }

private:
    uint32_t intern(int64_t raw);
    void build_csr(const std::vector<std::pair<uint32_t, uint32_t>>& arcs);

    std::vector<int64_t>  orig_id_;   // internal -> original id
    std::vector<uint64_t> offset_;    // CSR offsets, size n + 1
    std::vector<Neighbor> adj_;       // CSR neighbour entries
    LoadStats stats_;

    std::unordered_map<int64_t, uint32_t> id_map_;  // original -> internal
};

}  // namespace triad
