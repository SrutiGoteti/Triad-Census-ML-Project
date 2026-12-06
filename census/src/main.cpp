// main.cpp - command-line driver for the global triad census.
//
// Usage:
//   triad_census <edges.txt> [--nodes nodes.csv] [--out census.csv]
//                [--per-node node_triads.csv] [--quiet]
//
// stdout: CSV "triad,count" with the 16 classes in standard order.
// stderr: load statistics and timings (suppressed by --quiet).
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
        "          [--per-node node_triads.csv] [--quiet]\n"
        "  edges.txt   one 'src dst' arc per line (space, tab or comma separated)\n"
        "  --nodes     file whose first column lists node ids; adds isolated nodes\n"
        "  --out       also write the census CSV to this file\n"
        "  --per-node  write per-node triad counts (16 types + 36 roles) to this CSV\n"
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

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--nodes" && i + 1 < argc)      nodes_path = argv[++i];
        else if (a == "--out" && i + 1 < argc)   out_path = argv[++i];
        else if (a == "--per-node" && i + 1 < argc) per_node_path = argv[++i];
        else if (a == "--quiet")                 quiet = true;
        else if (a == "-h" || a == "--help")     { usage(argv[0]); return 0; }
        else if (!a.empty() && a[0] == '-')      { usage(argv[0]); return 2; }
        else if (edges_path.empty())             edges_path = a;
        else                                     { usage(argv[0]); return 2; }
    }
    if (edges_path.empty()) { usage(argv[0]); return 2; }

    using clk = std::chrono::steady_clock;
    try {
        auto t0 = clk::now();
        triad::Graph g;
        if (!nodes_path.empty()) g.load_node_ids(nodes_path);
        g.load_edges(edges_path);
        auto t1 = clk::now();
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
                "per-node time    %.3f s%s\n",
                g.num_nodes(),
                (unsigned long long)s.arcs, (unsigned long long)s.mutual_pairs,
                (unsigned long long)s.lines_read, (unsigned long long)s.lines_skipped,
                (unsigned long long)s.self_loops, (unsigned long long)s.duplicate_arcs,
                (unsigned long long)s.isolated_nodes,
                (unsigned long long)sum,
                (unsigned long long)triad::total_triads(g.num_nodes()),
                load_s, census_s, node_s, per_node_path.empty() ? " (not requested)" : "");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
