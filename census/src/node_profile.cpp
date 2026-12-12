// node_profile.cpp - per-node triad role counts.
#include "node_profile.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "parallel.hpp"

namespace triad {

namespace {

// Out/in degree of position p inside a triad with the given arc code.
//   bit 0: v->u   bit 1: u->v   bit 2: v->w   bit 3: w->v   bit 4: u->w   bit 5: w->u
std::pair<int, int> degrees(int code, int p) {
    auto b = [&](int i) { return (code >> i) & 1; };
    switch (p) {
        case 0:  return {b(0) + b(2), b(1) + b(3)};  // v
        case 1:  return {b(1) + b(4), b(0) + b(5)};  // u
        default: return {b(3) + b(5), b(2) + b(4)};  // w
    }
}

struct RoleTables {
    std::vector<RoleInfo> list;
    int role[64][3];

    RoleTables() {
        // Collect every (type, out, in) that occurs, in sorted order.
        std::map<std::array<int, 3>, int> ids;
        for (int code = 0; code < 64; ++code)
            for (int p = 0; p < 3; ++p) {
                auto d = degrees(code, p);
                ids[{triad_type(code), d.first, d.second}] = 0;
            }
        int next = 0;
        for (auto& kv : ids) {
            kv.second = next++;
            RoleInfo r;
            r.type = kv.first[0];
            r.out_deg = kv.first[1];
            r.in_deg = kv.first[2];
            r.name = std::string(TRIAD_NAMES[r.type]) + "_out" + std::to_string(r.out_deg) +
                     "_in" + std::to_string(r.in_deg);
            list.push_back(r);
        }
        if (static_cast<int>(list.size()) != NUM_ROLES)
            throw std::logic_error("expected 36 triad roles");
        for (int code = 0; code < 64; ++code)
            for (int p = 0; p < 3; ++p) {
                auto d = degrees(code, p);
                role[code][p] = ids.at({triad_type(code), d.first, d.second});
            }
    }
};

const RoleTables& tables() {
    static const RoleTables t;
    return t;
}

}  // namespace

const std::vector<RoleInfo>& roles() { return tables().list; }
int role_of(int code, int position) { return tables().role[code & 63][position]; }

namespace {

Accum    g_accum = Accum::Auto;
uint64_t g_budget = uint64_t(2) << 30;   // 2 GiB of per-thread tables
Accum    g_used = Accum::Atomic;

constexpr int STRIDE = NUM_ROLES + 2;    // 36 roles + opp_asym + opp_mut
constexpr int OPP_A = NUM_ROLES, OPP_M = NUM_ROLES + 1;

inline void add_cell(uint64_t* cell, uint64_t k, std::true_type) {
#pragma omp atomic
    *cell += k;
}
inline void add_cell(uint64_t* cell, uint64_t k, std::false_type) { *cell += k; }

// Batagelj-Mrvar enumeration. tables[tid] is the table thread tid writes to
// (all equal to one shared table in atomic mode). Row x: 36 role counts, then
// the number of closed triads whose pair opposite x is asymmetric / mutual.
template <bool Atomic>
void enumerate(const Graph& g, const PairChunks* pc, const RoleTables& T,
               const std::vector<uint64_t*>& tables) {
    const uint64_t n = g.num_nodes();
    using Tag = std::integral_constant<bool, Atomic>;
#pragma omp parallel
    {
        uint64_t* C = tables[thread_id()];
        auto add = [C](uint32_t node, int col, uint64_t k) {
            add_cell(C + static_cast<size_t>(node) * STRIDE + col, k, Tag{});
        };
        uint64_t rv[STRIDE] = {}, ru[STRIDE] = {};   // pending updates for v and u
        auto body = [&](int, uint32_t v, const Neighbor* pu) {
            const uint32_t u = pu->id;
            const Neighbor* vb = g.begin(v);
            const Neighbor* ve = g.end(v);
            const int code_vu = ((pu->dir & OUT) ? 1 : 0) | ((pu->dir & IN) ? 2 : 0);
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
                if (u < w || (v < w && w < u && dv == 0)) {
                    const int code = code_vu
                                   | ((dv & OUT) ? 4 : 0)  | ((dv & IN) ? 8 : 0)
                                   | ((du & OUT) ? 16 : 0) | ((du & IN) ? 32 : 0);
                    ++rv[T.role[code][0]];
                    ++ru[T.role[code][1]];
                    add(w, T.role[code][2], 1);
                    if (dv && du) {  // closed triad: dyad type of the pair opposite each node
                        const int puw = ((du & OUT) ? 1 : 0) | ((du & IN) ? 2 : 0);
                        const int pvw = ((dv & OUT) ? 1 : 0) | ((dv & IN) ? 2 : 0);
                        ++rv[puw == 3 ? OPP_M : OPP_A];
                        ++ru[pvw == 3 ? OPP_M : OPP_A];
                        add(w, code_vu == 3 ? OPP_M : OPP_A, 1);
                    }
                }
            }
            // Triads where (v,u) is the only connected pair.
            const uint64_t k = n - s_size - 2;
            rv[T.role[code_vu][0]] += k;
            ru[T.role[code_vu][1]] += k;
            // v and u collect many updates per pair: add them locally and write
            // each row once. This matters for hubs, whose pairs are spread over
            // chunks that different threads process at the same time.
            for (int c = 0; c < STRIDE; ++c) {
                if (rv[c]) { add(v, c, rv[c]); rv[c] = 0; }
                if (ru[c]) { add(u, c, ru[c]); ru[c] = 0; }
            }
        };
        for_each_pair_in_region(g, pc, body);
    }
}

}  // namespace

void set_accum(Accum a, uint64_t budget_bytes) {
    g_accum = a;
    if (budget_bytes) g_budget = budget_bytes;
}
Accum accum_used() { return g_used; }

NodeProfiles node_profiles(const Graph& g) {
    const RoleTables& T = tables();
    const uint32_t n = g.num_nodes();
    const int64_t N = n;
    const int nt = max_threads();
    NodeProfiles P;
    P.n = n;

    const uint64_t private_bytes = uint64_t(nt) * n * STRIDE * sizeof(uint64_t);
    Accum mode = g_accum;
    if (mode == Accum::Auto) {
        // Private tables cost about nt * n * STRIDE memory operations to zero
        // and sum; use them only when that is small next to the enumeration
        // work and fits the memory budget. Small graphs at high thread counts
        // (e.g. Elliptic at 22 threads) therefore stay on atomics.
        const uint64_t table_ops = uint64_t(nt) * n * STRIDE;
        mode = (nt > 1 && private_bytes <= g_budget && table_ops <= total_pair_cost(g))
                   ? Accum::Private : Accum::Atomic;
    }
    if (nt == 1) mode = Accum::Private;   // one table, no atomics needed
    g_used = mode;

    const std::vector<PairChunks> part = make_partition(g);
    const PairChunks* pc = part.empty() ? nullptr : &part[0];

    // ---- 1. Enumeration into an n x STRIDE work table ----
    // Private: one table per thread, zeroed by its own thread (first touch);
    // Atomic: one shared table, zeroed in parallel.
    const int ntab = (mode == Accum::Private) ? nt : 1;
    std::vector<std::vector<uint64_t, NoInitAlloc<uint64_t>>> work(ntab);
    for (auto& w : work) w.resize(static_cast<size_t>(n) * STRIDE);
#pragma omp parallel
    {
        if (ntab > 1) {
            auto& w = work[thread_id()];
            std::fill(w.begin(), w.end(), 0);
        } else {
#pragma omp for schedule(static)
            for (int64_t x = 0; x < N; ++x)
                std::fill_n(work[0].data() + x * STRIDE, STRIDE, 0);
        }
    }
    std::vector<uint64_t*> ptrs(nt);
    for (int t = 0; t < nt; ++t) ptrs[t] = work[ntab > 1 ? t : 0].data();
    if (mode == Accum::Private) enumerate<false>(g, pc, T, ptrs);
    else                        enumerate<true>(g, pc, T, ptrs);

    // ---- 2. Asymmetric / mutual neighbour counts (parallel) ----
    std::vector<uint32_t> A(n), M(n);
    uint64_t A_tot = 0, M_tot = 0;
#pragma omp parallel for schedule(static) reduction(+ : A_tot, M_tot)
    for (int64_t xi = 0; xi < N; ++xi) {
        const uint32_t x = static_cast<uint32_t>(xi);
        uint32_t a = 0, m = 0;
        for (const Neighbor* p = g.begin(x); p != g.end(x); ++p)
            (p->dir == (OUT | IN) ? m : a)++;
        A[x] = a; M[x] = m;
        A_tot += a; M_tot += m;
    }
    A_tot /= 2;
    M_tot /= 2;

    const int role012_iso = T.role[1][2];   // code 1 = v->u, position 2 = w
    const int role102_iso = T.role[3][2];   // code 3 = v<->u
    const int role003 = T.role[0][0];
    const uint64_t total_per_node = (n >= 3) ? (uint64_t(n - 1) * (n - 2)) / 2 : 0;

    // ---- 3. Sum thread tables, add the isolated-node 012/102 roles (by
    // inclusion-exclusion) and the 003 remainder. Each row has one owner.
    P.counts.resize(static_cast<size_t>(n) * NUM_ROLES);
#pragma omp parallel for schedule(static)
    for (int64_t xi = 0; xi < N; ++xi) {
        const uint32_t x = static_cast<uint32_t>(xi);
        uint64_t row[STRIDE];
        const uint64_t* src = work[0].data() + static_cast<size_t>(x) * STRIDE;
        for (int c = 0; c < STRIDE; ++c) row[c] = src[c];
        for (int t = 1; t < ntab; ++t) {
            const uint64_t* s2 = work[t].data() + static_cast<size_t>(x) * STRIDE;
            for (int c = 0; c < STRIDE; ++c) row[c] += s2[c];
        }
        uint64_t near_a = 0, near_m = 0;
        for (const Neighbor* p = g.begin(x); p != g.end(x); ++p) {
            const bool mut = (p->dir == (OUT | IN));
            near_a += A[p->id] - (mut ? 0 : 1);
            near_m += M[p->id] - (mut ? 1 : 0);
        }
        row[role012_iso] += A_tot - A[x] - near_a + row[OPP_A];
        row[role102_iso] += M_tot - M[x] - near_m + row[OPP_M];
        uint64_t used = 0;
        for (int r = 0; r < NUM_ROLES; ++r) used += row[r];
        row[role003] += total_per_node - used;
        uint64_t* dst = P.counts.data() + static_cast<size_t>(x) * NUM_ROLES;
        for (int r = 0; r < NUM_ROLES; ++r) dst[r] = row[r];
    }
    return P;
}

Census type_counts(const NodeProfiles& p, uint32_t v) {
    Census c{};
    const auto& R = roles();
    for (int r = 0; r < NUM_ROLES; ++r) c[R[r].type] += p.at(v, r);
    return c;
}

}  // namespace triad
