// main.cpp - command-line driver for the global triad census.
//
// Usage:
//   triad_census <edges.txt> [--nodes nodes.csv] [--out census.csv]
//                [--per-node node_triads.csv] [--threads T]
//                [--schedule auto|edge|static|dynamic|guided[,chunk]]
//                [--accum auto|atomic|private] [--bench R] [--quiet]
//
// stdout: CSV "triad,count" with the 16 classes in standard order.
// stderr: load statistics and timings (suppressed by --quiet).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "graph.hpp"
#include "node_profile.hpp"
#include "triad_census.hpp"

namespace {

void usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s <edges.txt> [--nodes nodes.csv] [--out census.csv]\n"
        "          [--per-node node_triads.csv] [--threads T]\n"
        "          [--schedule auto|edge|static|dynamic|guided[,chunk]]\n"
        "          [--accum auto|atomic|private] [--bench R] [--quiet]\n"
        "  edges.txt   one 'src dst' arc per line (space, tab or comma separated)\n"
        "  --nodes     file whose first column lists node ids; adds isolated nodes\n"
        "  --out       also write the census CSV to this file\n"
        "  --per-node  write per-node triad counts (16 types + 36 roles) to this CSV\n"
        "  --threads   OpenMP threads (default: all cores)\n"
        "  --schedule  work split: auto (default) = edge on graphs with enough work,\n"
        "              else a dynamic node loop; edge[,k] = equal-cost chunks of node\n"
        "              pairs, k per thread (16); static/dynamic/guided[,c] = OpenMP\n"
        "              loop over nodes (Phase 3)\n"
        "  --accum     per-node counts: private per-thread tables, atomic adds to one\n"
        "              table, or auto (private when the tables fit in 2 GiB and are\n"
        "              small next to the work; default)\n"
        "  --bench R   timing only: run census and per-node counts R times each and\n"
        "              print one BENCH line (median and min seconds); no CSV output\n"
        "  --quiet     no statistics on stderr\n", prog);
}

void write_csv(std::ostream& os, const triad::Census& c) {
    os << "triad,count\n";
    for (int t = 0; t < triad::NUM_TRIADS; ++t)
        os << triad::TRIAD_NAMES[t] << ',' << c[t] << '\n';
}

void write_per_node(const std::string& path, const triad::Graph& g,
                    const triad::NodeProfiles& P) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::vector<char> buf(1 << 20);
    std::setvbuf(f, buf.data(), _IOFBF, buf.size());

    std::fputs("node_id", f);
    for (int t = 0; t < triad::NUM_TRIADS; ++t) std::fprintf(f, ",t_%s", triad::TRIAD_NAMES[t]);
    for (const auto& r : triad::roles()) std::fprintf(f, ",r_%s", r.name.c_str());
    std::fputc('\n', f);

    for (uint32_t v = 0; v < P.n; ++v) {
        std::fprintf(f, "%lld", (long long)g.original_id(v));
        triad::Census c = triad::type_counts(P, v);
        for (int t = 0; t < triad::NUM_TRIADS; ++t) std::fprintf(f, ",%llu", (unsigned long long)c[t]);
        for (int r = 0; r < triad::NUM_ROLES; ++r) std::fprintf(f, ",%llu", (unsigned long long)P.at(v, r));
        std::fputc('\n', f);
    }
    if (std::fclose(f) != 0) throw std::runtime_error("error writing " + path);
}

}  // namespace

int main(int argc, char** argv) {
    std::string edges_path, nodes_path, out_path, per_node_path;
    bool quiet = false;
    int threads = 0, bench = 0;
    std::string schedule = "auto";
    std::string accum = "auto";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--nodes" && i + 1 < argc)      nodes_path = argv[++i];
        else if (a == "--out" && i + 1 < argc)   out_path = argv[++i];
        else if (a == "--per-node" && i + 1 < argc) per_node_path = argv[++i];
        else if (a == "--quiet")                 quiet = true;
        else if (a == "--threads" && i + 1 < argc)  threads = std::atoi(argv[++i]);
        else if (a == "--schedule" && i + 1 < argc) schedule = argv[++i];
        else if (a == "--accum" && i + 1 < argc)    accum = argv[++i];
        else if (a == "--bench" && i + 1 < argc)    bench = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help")     { usage(argv[0]); return 0; }
        else if (!a.empty() && a[0] == '-')      { usage(argv[0]); return 2; }
        else if (edges_path.empty())             edges_path = a;
        else                                     { usage(argv[0]); return 2; }
    }
    if (edges_path.empty()) { usage(argv[0]); return 2; }

    // Schedule "kind" or "kind,chunk"
    std::string sched_kind = schedule;
    int sched_chunk = 0;
    if (auto c = schedule.find(','); c != std::string::npos) {
        sched_kind = schedule.substr(0, c);
        sched_chunk = std::atoi(schedule.c_str() + c + 1);
    }
    if (!triad::set_schedule(sched_kind, sched_chunk)) {
        std::fprintf(stderr, "error: unknown schedule '%s'\n", schedule.c_str());
        return 2;
    }
    if (accum == "auto") triad::set_accum(triad::Accum::Auto);
    else if (accum == "atomic") triad::set_accum(triad::Accum::Atomic);
    else if (accum == "private") triad::set_accum(triad::Accum::Private);
    else { std::fprintf(stderr, "error: unknown accum '%s'\n", accum.c_str()); return 2; }
    const int nthreads = triad::set_threads(threads);
    auto accum_name = [] { return triad::accum_used() == triad::Accum::Private ? "private" : "atomic"; };

    using clk = std::chrono::steady_clock;
    try {
        auto t0 = clk::now();
        triad::Graph g;
        if (!nodes_path.empty()) g.load_node_ids(nodes_path);
        g.load_edges(edges_path);
        auto t1 = clk::now();

        if (bench > 0) {
            auto secs = [](clk::time_point a, clk::time_point b) {
                return std::chrono::duration<double>(b - a).count();
            };
            uint32_t max_deg = 0;
            for (uint32_t v = 0; v < g.num_nodes(); ++v) max_deg = std::max(max_deg, g.degree(v));
            std::vector<double> tc, tn;
            uint64_t check = 0;   // keeps the work from being optimised away
            for (int r = 0; r < bench; ++r) {
                auto a = clk::now();
                triad::Census c = triad::triad_census(g);
                auto b = clk::now();
                triad::NodeProfiles P = triad::node_profiles(g);
                auto d = clk::now();
                check += c[1] + P.counts[0];
                tc.push_back(secs(a, b));
                tn.push_back(secs(b, d));
            }
            auto med = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                size_t m = v.size() / 2;
                return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
            };
            std::printf("BENCH threads=%d schedule=%s repeats=%d census_median=%.6f census_min=%.6f "
                        "pernode_median=%.6f pernode_min=%.6f accum=%s nodes=%u arcs=%llu max_degree=%u check=%llu\n",
                        nthreads, schedule.c_str(), bench, med(tc),
                        *std::min_element(tc.begin(), tc.end()), med(tn),
                        *std::min_element(tn.begin(), tn.end()), accum_name(), g.num_nodes(),
                        (unsigned long long)g.stats().arcs, max_deg, (unsigned long long)check);
            return 0;
        }
        triad::Census census = triad::triad_census(g);
        auto t2 = clk::now();
        double node_s = 0.0;
        if (!per_node_path.empty()) {
            auto t3 = clk::now();
            triad::NodeProfiles P = triad::node_profiles(g);
            node_s = std::chrono::duration<double>(clk::now() - t3).count();
            write_per_node(per_node_path, g, P);
        }

        write_csv(std::cout, census);
        if (!out_path.empty()) {
            std::ofstream f(out_path);
            if (!f) throw std::runtime_error("cannot write " + out_path);
            write_csv(f, census);
        }

        if (!quiet) {
            const auto& s = g.stats();
            if (s.header_skipped)
                std::fprintf(stderr, "header line      '%llu %llu' (num_nodes num_edges) skipped\n",
                             (unsigned long long)s.header_nodes, (unsigned long long)s.header_edges);
            if (s.header_skipped && s.header_nodes != g.num_nodes())
                std::fprintf(stderr, "WARNING          header says %llu nodes but graph has %u"
                             " (pass --nodes to include isolated nodes)\n",
                             (unsigned long long)s.header_nodes, g.num_nodes());
            double load_s   = std::chrono::duration<double>(t1 - t0).count();
            double census_s = std::chrono::duration<double>(t2 - t1).count();
            uint64_t sum = 0;
            for (auto x : census) sum += x;
            std::fprintf(stderr,
                "nodes            %u\n"
                "arcs (distinct)  %llu\n"
                "mutual pairs     %llu\n"
                "edge lines read  %llu\n"
                "lines skipped    %llu\n"
                "self-loops       %llu (dropped)\n"
                "duplicate arcs   %llu (merged)\n"
                "isolated nodes   %llu\n"
                "sum of census    %llu (= C(n,3) = %llu)\n"
                "load time        %.3f s\n"
                "census time      %.3f s\n"
                "per-node time    %.3f s%s\n"
                "threads          %d (schedule %s, per-node accum %s)\n",
                g.num_nodes(),
                (unsigned long long)s.arcs, (unsigned long long)s.mutual_pairs,
                (unsigned long long)s.lines_read, (unsigned long long)s.lines_skipped,
                (unsigned long long)s.self_loops, (unsigned long long)s.duplicate_arcs,
                (unsigned long long)s.isolated_nodes,
                (unsigned long long)sum,
                (unsigned long long)triad::total_triads(g.num_nodes()),
                load_s, census_s, node_s, per_node_path.empty() ? " (not requested)" : "",
                nthreads, schedule.c_str(), per_node_path.empty() ? "-" : accum_name());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
