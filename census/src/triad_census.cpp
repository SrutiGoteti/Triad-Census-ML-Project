// triad_census.cpp - Batagelj-Mrvar global triad census.
#include "triad_census.hpp"

#include <stdexcept>
#include <vector>

#include "parallel.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace triad {

namespace {

// Index constants for readability (positions in TRIAD_NAMES).
enum : int {
    T003, T012, T102, T021D, T021U, T021C, T111D, T111U,
    T030T, T030C, T201, T120D, T120U, T120C, T210, T300
};

// Classify a 6-bit arc code from the triad definitions (MAN notation),
// independently of any external lookup table.
int classify(int code) {
    // adj[a][b] = 1 if arc a->b. Nodes: 0 = v, 1 = u, 2 = w.
    int adj[3][3] = {};
    adj[0][1] = (code >> 0) & 1;
    adj[1][0] = (code >> 1) & 1;
    adj[0][2] = (code >> 2) & 1;
    adj[2][0] = (code >> 3) & 1;
    adj[1][2] = (code >> 4) & 1;
    adj[2][1] = (code >> 5) & 1;

    int M = 0, A = 0, N = 0;
    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (const auto& pr : pairs) {
        int s = adj[pr[0]][pr[1]] + adj[pr[1]][pr[0]];
        if (s == 2) ++M; else if (s == 1) ++A; else ++N;
    }
    int outdeg[3] = {}, indeg[3] = {};
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            if (adj[a][b]) { ++outdeg[a]; ++indeg[b]; }

    auto mutual = [&](int a, int b) { return adj[a][b] && adj[b][a]; };

    if (M == 0 && A == 0) return T003;
    if (M == 0 && A == 1) return T012;
    if (M == 1 && A == 0) return T102;
    if (M == 2 && A == 0) return T201;
    if (M == 2 && A == 1) return T210;
    if (M == 3)           return T300;

    if (M == 0 && A == 2) {                       // 021: two single arcs
        for (int x = 0; x < 3; ++x) if (outdeg[x] == 2) return T021D;  // a<-b->c
        for (int x = 0; x < 3; ++x) if (indeg[x] == 2)  return T021U;  // a->b<-c
        return T021C;                                                   // a->b->c
    }
    if (M == 0 && A == 3) {                       // 030: three single arcs
        for (int x = 0; x < 3; ++x) if (outdeg[x] != 1) return T030T;
        return T030C;                             // every node out 1: cycle
    }
    // Remaining classes have exactly one mutual pair (a, b) and third node c.
    int a = 0, b = 1, c = 2;
    if (mutual(0, 2)) { a = 0; b = 2; c = 1; }
    else if (mutual(1, 2)) { a = 1; b = 2; c = 0; }

    if (M == 1 && A == 1)                         // 111
        return (adj[c][a] || adj[c][b]) ? T111D   // single arc points into the pair
                                        : T111U;  // single arc points out of the pair
    // M == 1 && A == 2: 120
    if (adj[c][a] && adj[c][b]) return T120D;     // c sends to both
    if (adj[a][c] && adj[b][c]) return T120U;     // c receives from both
    return T120C;                                 // a->c->b chain
}

struct TypeTable {
    int t[64];
    TypeTable() { for (int c = 0; c < 64; ++c) t[c] = classify(c); }
};
const TypeTable kTable;

}  // namespace

int triad_type(int code) { return kTable.t[code & 63]; }

uint64_t total_triads(uint64_t n) {
    if (n < 3) return 0;
    // C(n,3) = n(n-1)(n-2)/6, computed so intermediate values stay small.
    uint64_t a = n, b = n - 1, c = n - 2;
    // Divide out 2 and 3 before multiplying.
    if (a % 2 == 0) a /= 2; else b /= 2;
    if (a % 3 == 0) a /= 3; else if (b % 3 == 0) b /= 3; else c /= 3;
    const uint64_t MAX = ~uint64_t(0);
    if (a > MAX / b) throw std::overflow_error("C(n,3) overflows 64 bits");
    uint64_t ab = a * b;
    if (ab > MAX / c) throw std::overflow_error("C(n,3) overflows 64 bits");
    return ab * c;
}

Census triad_census(const Graph& g) {
    Census census{};
    const int64_t n = static_cast<int64_t>(g.num_nodes());
    // Edge-balanced chunks by default, or an OpenMP loop over nodes
    // (see parallel.hpp). Each thread counts into its own array.
    const std::vector<PairChunks> part = make_partition(g);
    const PairChunks* pc = part.empty() ? nullptr : &part[0];

#pragma omp parallel
    {
        Census local{};
        auto body = [&](int, uint32_t v, const Neighbor* pu) {
            const uint32_t u = pu->id;            // u > v
            const Neighbor* vb = g.begin(v);
            const Neighbor* ve = g.end(v);
            const int code_vu = ((pu->dir & OUT) ? 1 : 0) | ((pu->dir & IN) ? 2 : 0);

            // Walk the union S = N(v) U N(u) \ {u, v} with a sorted merge.
            // For each w: dv = arcs between v and w, du = arcs between u and w.
            const Neighbor* a = vb;
            const Neighbor* b = g.begin(u);
            const Neighbor* bend = g.end(u);
            uint64_t s_size = 0;

            while (a != ve || b != bend) {
                uint32_t w;
                uint8_t dv = 0, du = 0;
                if (b == bend || (a != ve && a->id < b->id)) { w = a->id; dv = a->dir; ++a; }
                else if (a == ve || b->id < a->id)           { w = b->id; du = b->dir; ++b; }
                else                                         { w = a->id; dv = a->dir; du = b->dir; ++a; ++b; }

                if (w == u || w == v) continue;
                ++s_size;

                // Count this triad only from its canonical (v, u) pair.
                if (u < w || (v < w && w < u && dv == 0)) {
                    int code = code_vu
                             | ((dv & OUT) ? 4 : 0)  | ((dv & IN) ? 8 : 0)
                             | ((du & OUT) ? 16 : 0) | ((du & IN) ? 32 : 0);
                    ++local[kTable.t[code]];
                }
            }

            // Triads where (v,u) is the only connected pair: 012 or 102.
            const int dyad_type = (code_vu == 3) ? T102 : T012;
            local[dyad_type] += static_cast<uint64_t>(n) - s_size - 2;
        };
        for_each_pair_in_region(g, pc, body);
#pragma omp critical
        for (int t = 0; t < NUM_TRIADS; ++t) census[t] += local[t];
    }

    uint64_t non_empty = 0;
    for (int t = 1; t < NUM_TRIADS; ++t) non_empty += census[t];
    census[T003] = total_triads(static_cast<uint64_t>(n)) - non_empty;
    return census;
}

int set_threads(int threads) {
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
    return omp_get_max_threads();
#else
    (void)threads;
    return 1;
#endif
}

namespace {
ScheduleConfig g_sched;
}

const ScheduleConfig& schedule_config() { return g_sched; }

bool set_schedule(const std::string& kind, int chunk) {
    g_sched.auto_mode = false;
    if (kind == "auto") {
        g_sched.auto_mode = true;
        g_sched.chunks_per_thread = chunk > 0 ? chunk : 16;
        return true;
    }
    if (kind == "edge") {
        g_sched.edge_mode = true;
        g_sched.chunks_per_thread = chunk > 0 ? chunk : 16;
        return true;
    }
#ifdef _OPENMP
    omp_sched_t k;
    if (kind == "static") k = omp_sched_static;
    else if (kind == "dynamic") k = omp_sched_dynamic;
    else if (kind == "guided") k = omp_sched_guided;
    else return false;
    omp_set_schedule(k, chunk);   // chunk <= 0 means the default chunk size
    g_sched.edge_mode = false;
    return true;
#else
    (void)chunk;
    g_sched.edge_mode = false;
    return kind == "static" || kind == "dynamic" || kind == "guided";
#endif
}

}  // namespace triad
