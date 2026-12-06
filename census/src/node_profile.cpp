// node_profile.cpp - per-node triad role counts.
#include "node_profile.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <utility>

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

NodeProfiles node_profiles(const Graph& g) {
    const RoleTables& T = tables();
    const uint32_t n = g.num_nodes();
    NodeProfiles P;
    P.n = n;
    P.counts.assign(static_cast<size_t>(n) * NUM_ROLES, 0);
    // Several threads can credit the same node (as u or w), so updates in the
    // parallel loop are atomic. Counts are integers, so the result does not
    // depend on the order of updates or the number of threads.
    uint64_t* C = P.counts.data();
    auto add_atomic = [C](uint32_t node, int role, uint64_t k) {
        uint64_t& cell = C[static_cast<size_t>(node) * NUM_ROLES + role];
#pragma omp atomic
        cell += k;
    };
    auto add = [C](uint32_t node, int role, uint64_t k) {   // single owner
        C[static_cast<size_t>(node) * NUM_ROLES + role] += k;
    };

    // Closed triads (all three pairs connected): dyad type of the pair
    // opposite each node. Needed for the "isolated node" formula below.
    std::vector<uint64_t> opp_asym(n, 0), opp_mut(n, 0);

    uint64_t* OA = opp_asym.data();
    uint64_t* OM = opp_mut.data();

    // ---- 1. Batagelj-Mrvar enumeration (same as the global census) ----
#pragma omp parallel for schedule(runtime)
    for (int64_t vi = 0; vi < static_cast<int64_t>(n); ++vi) {
        const uint32_t v = static_cast<uint32_t>(vi);
        const Neighbor* vb = g.begin(v);
        const Neighbor* ve = g.end(v);
        for (const Neighbor* pu = vb; pu != ve; ++pu) {
            const uint32_t u = pu->id;
            if (u <= v) continue;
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
                    add_atomic(v, T.role[code][0], 1);
                    add_atomic(u, T.role[code][1], 1);
                    add_atomic(w, T.role[code][2], 1);
                    if (dv && du) {  // closed triad
                        auto mark = [OA, OM](uint32_t x, int pair_bits) {
                            uint64_t& cell = (pair_bits == 3) ? OM[x] : OA[x];
#pragma omp atomic
                            ++cell;
                        };
                        mark(v, ((du & OUT) ? 1 : 0) | ((du & IN) ? 2 : 0));   // pair u-w
                        mark(u, ((dv & OUT) ? 1 : 0) | ((dv & IN) ? 2 : 0));   // pair v-w
                        mark(w, code_vu);                                       // pair v-u
                    }
                }
            }
            // Triads where (v,u) is the only connected pair: v and u get their
            // 012/102 role once per third node w that touches neither.
            const uint64_t k = n - s_size - 2;
            add_atomic(v, T.role[code_vu][0], k);
            add_atomic(u, T.role[code_vu][1], k);
        }
    }

    // ---- 2. Node x as the unconnected node of a 012 / 102 triad ----
    // iso[x] = pairs {y,z} of that dyad type with x not in {y,z} and x adjacent
    // to neither y nor z
    //        = total - pairs touching x - sum_{y in N(x)} (pairs at y not touching x)
    //          + pairs with both ends in N(x)        (inclusion-exclusion)
    std::vector<uint32_t> A(n, 0), M(n, 0);   // asymmetric / mutual neighbours
    uint64_t A_tot = 0, M_tot = 0;
    for (uint32_t x = 0; x < n; ++x) {
        for (const Neighbor* p = g.begin(x); p != g.end(x); ++p)
            (p->dir == (OUT | IN) ? M[x] : A[x])++;
        A_tot += A[x];
        M_tot += M[x];
    }
    A_tot /= 2;
    M_tot /= 2;

    const int role012_iso = T.role[1][2];   // code 1 = v->u, position 2 = w
    const int role102_iso = T.role[3][2];   // code 3 = v<->u
    const int role003 = T.role[0][0];
    const uint64_t total_per_node = (n >= 3) ? (uint64_t(n - 1) * (n - 2)) / 2 : 0;

    // Each node's row is written only by the thread that owns x: no atomics.
#pragma omp parallel for schedule(static)
    for (int64_t xi = 0; xi < static_cast<int64_t>(n); ++xi) {
        const uint32_t x = static_cast<uint32_t>(xi);
        uint64_t near_a = 0, near_m = 0;
        for (const Neighbor* p = g.begin(x); p != g.end(x); ++p) {
            const bool mut = (p->dir == (OUT | IN));
            near_a += A[p->id] - (mut ? 0 : 1);
            near_m += M[p->id] - (mut ? 1 : 0);
        }
        add(x, role012_iso, A_tot - A[x] - near_a + opp_asym[x]);
        add(x, role102_iso, M_tot - M[x] - near_m + opp_mut[x]);

        // ---- 3. Empty triads: whatever is left of C(n-1, 2) ----
        uint64_t used = 0;
        for (int r = 0; r < NUM_ROLES; ++r) used += P.at(x, r);
        add(x, role003, total_per_node - used);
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
