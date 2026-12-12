// parallel.hpp - how the outer Batagelj-Mrvar loop is split across threads.
//
// The algorithm visits every connected pair (v, u) with v < u once and walks
// N(v) U N(u). The cost of a pair is about deg(v) + deg(u), so the work per
// node is very uneven:
//   * node v only owns neighbours u > v, so low ids do more work;
//   * on heavy-tailed graphs one hub can own more work than a whole thread
//     should get, and no node-level schedule can split it.
//
// Two modes:
//   node mode  ("static", "dynamic[,c]", "guided[,c]") - OpenMP loop over v,
//              as in Phase 3.
//   edge mode  ("edge[,k]") - the list of pairs (v, u), v < u, is
//              cut into threads * k chunks of equal estimated cost
//              (sum of deg(v) + deg(u) + 1). Chunk boundaries may fall inside a
//              node's neighbour list, so a hub's pairs are spread over many
//              chunks. Chunks are handed out dynamically.
//
//   auto       (the default) - edge mode with 16 chunks per thread when the
//              total work is at least kAutoEdgeMinWork, otherwise a dynamic
//              node loop with chunks of n / (16 x threads) nodes (64..1024).
//
// Results are identical in every mode: only the order of integer additions
// changes.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "graph.hpp"

namespace triad {

struct ScheduleConfig {
    bool auto_mode = true;   // default: pick node or edge mode from the amount of work
    bool edge_mode = true;   // edge-balanced chunks
    int  chunks_per_thread = 16;
};

// Set via set_schedule() in triad_census.cpp.
const ScheduleConfig& schedule_config();

inline int thread_id() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

inline int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Chunk boundaries for edge mode. Boundary k is (node cv[k], absolute index
// ci[k] into that node's neighbour list); chunk k runs from boundary k up to,
// not including, boundary k + 1. The last boundary is (n, 0).
struct PairChunks {
    std::vector<uint32_t> first_gt;   // per node: index of first neighbour > v
    std::vector<uint32_t> cv;
    std::vector<uint32_t> ci;
    size_t size() const { return cv.empty() ? 0 : cv.size() - 1; }
};

inline PairChunks make_pair_chunks(const Graph& g, int nchunks) {
    const int64_t n = g.num_nodes();
    PairChunks pc;
    pc.first_gt.resize(static_cast<size_t>(n));
    uint64_t total = 0;
#pragma omp parallel for schedule(dynamic, 4096) reduction(+ : total)
    for (int64_t vi = 0; vi < n; ++vi) {
        const uint32_t v = static_cast<uint32_t>(vi);
        const Neighbor* b = g.begin(v);
        const Neighbor* e = g.end(v);
        const Neighbor* p = std::upper_bound(b, e, v,
            [](uint32_t x, const Neighbor& nb) { return x < nb.id; });
        pc.first_gt[v] = static_cast<uint32_t>(p - b);
        const uint64_t dv = g.degree(v);
        for (; p != e; ++p) total += dv + g.degree(p->id) + 1;
    }
    if (nchunks < 1) nchunks = 1;
    pc.cv.push_back(0);
    pc.ci.push_back(0);
    // One serial pass places the cuts (O(m), cheap next to the O(m * dmax) census).
    uint64_t acc = 0;
    int k = 1;
    uint64_t next = (total * k) / nchunks;
    for (uint32_t v = 0; v < static_cast<uint32_t>(n) && k < nchunks; ++v) {
        const Neighbor* b = g.begin(v);
        const uint64_t dv = g.degree(v);
        for (uint32_t i = pc.first_gt[v]; i < dv; ++i) {
            if (acc >= next && k < nchunks) {
                if (pc.cv.back() != v || pc.ci.back() != i) {   // skip empty chunks
                    pc.cv.push_back(v);
                    pc.ci.push_back(i);
                }
                ++k;
                next = (total * k) / nchunks;
            }
            acc += dv + g.degree(b[i].id) + 1;
        }
    }
    pc.cv.push_back(static_cast<uint32_t>(n));
    pc.ci.push_back(0);
    return pc;
}

// Calls body(tid, v, pu) for every neighbour entry pu of v with pu->id > v,
// inside an already running parallel region (all threads must call this).
template <class Body>
void for_each_pair_in_region(const Graph& g, const PairChunks* pc, Body& body) {
    const int tid = thread_id();
    if (pc) {
        const int64_t nchunks = static_cast<int64_t>(pc->size());
        const uint32_t n = g.num_nodes();
#pragma omp for schedule(dynamic, 1) nowait
        for (int64_t k = 0; k < nchunks; ++k) {
            const uint32_t v0 = pc->cv[k], v1 = pc->cv[k + 1];
            const uint32_t i0 = pc->ci[k], i1 = pc->ci[k + 1];
            for (uint32_t v = v0; v <= v1 && v < n; ++v) {
                const Neighbor* s = g.begin(v) + std::max(v == v0 ? i0 : 0u, pc->first_gt[v]);
                const Neighbor* e = (v == v1) ? g.begin(v) + i1 : g.end(v);
                for (const Neighbor* p = s; p < e; ++p) body(tid, v, p);
            }
        }
    } else {
        const int64_t n = g.num_nodes();
#pragma omp for schedule(runtime) nowait
        for (int64_t vi = 0; vi < n; ++vi) {
            const uint32_t v = static_cast<uint32_t>(vi);
            for (const Neighbor* p = g.begin(v); p != g.end(v); ++p)
                if (p->id > v) body(tid, v, p);
        }
    }
}

// Estimated total work: sum over pairs (v, u), v < u, of deg(v) + deg(u) + 1.
inline uint64_t total_pair_cost(const Graph& g) {
    const int64_t n = g.num_nodes();
    uint64_t total = 0;
#pragma omp parallel for schedule(dynamic, 4096) reduction(+ : total)
    for (int64_t vi = 0; vi < n; ++vi) {
        const uint32_t v = static_cast<uint32_t>(vi);
        const uint64_t dv = g.degree(v);
        for (const Neighbor* p = g.begin(v); p != g.end(v); ++p)
            if (p->id > v) total += dv + g.degree(p->id) + 1;
    }
    return total;
}

// Below this much work (sum of deg(v)+deg(u)+1 over pairs) "auto" uses the
// node loop: building edge chunks costs a few ms, as much as the whole census
// on a graph like Elliptic (5.1M). wiki-Vote and web-Google are far above it.
constexpr uint64_t kAutoEdgeMinWork = 20'000'000;

// Partition to use for the current schedule (empty = node mode).
inline std::vector<PairChunks> make_partition(const Graph& g) {
    std::vector<PairChunks> out;
    const ScheduleConfig& sc = schedule_config();
    bool edge = sc.edge_mode;
    if (sc.auto_mode) {
        edge = total_pair_cost(g) >= kAutoEdgeMinWork;
#ifdef _OPENMP
        if (!edge) {   // dynamic node loop with at least 16 chunks per thread
            const int64_t c = std::max<int64_t>(64, int64_t(g.num_nodes()) / (16 * max_threads()));
            omp_set_schedule(omp_sched_dynamic, static_cast<int>(std::min<int64_t>(c, 1024)));
        }
#endif
    }
    if (edge) out.push_back(make_pair_chunks(g, max_threads() * sc.chunks_per_thread));
    return out;
}

}  // namespace triad
