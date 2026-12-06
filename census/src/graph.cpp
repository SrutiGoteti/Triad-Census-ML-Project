// graph.cpp - edge-list loader and CSR construction.
#include "graph.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace triad {

namespace {

std::string read_whole_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool is_sep(char c) { return c == ' ' || c == '\t' || c == ',' || c == ';' || c == '\r'; }

// Parse a signed integer starting at p (after skipping separators).
// Returns false if no integer is there. Advances p past the number.
bool parse_int(const char*& p, const char* line_end, int64_t& out) {
    while (p < line_end && is_sep(*p)) ++p;
    if (p >= line_end) return false;
    if (!(std::isdigit(static_cast<unsigned char>(*p)) || *p == '-' || *p == '+')) return false;
    char* stop = nullptr;
    errno = 0;
    long long v = std::strtoll(p, &stop, 10);
    if (stop == p || errno == ERANGE) return false;
    // The number must end at a separator or end of line (rejects "12abc", "1.5").
    if (stop < line_end && !is_sep(*stop)) return false;
    out = static_cast<int64_t>(v);
    p = stop;
    return true;
}

// Calls fn(line_begin, line_end) for every line of text.
template <class Fn>
void for_each_line(const std::string& text, Fn fn) {
    const char* p = text.data();
    const char* end = p + text.size();
    while (p < end) {
        const char* nl = static_cast<const char*>(std::memchr(p, '\n', end - p));
        const char* le = nl ? nl : end;
        fn(p, le);
        p = nl ? nl + 1 : end;
    }
}

bool is_comment_or_blank(const char* p, const char* le) {
    while (p < le && is_sep(*p)) ++p;
    return p >= le || *p == '#' || *p == '%';
}

}  // namespace

uint32_t Graph::intern(int64_t raw) {
    auto it = id_map_.find(raw);
    if (it != id_map_.end()) return it->second;
    if (orig_id_.size() >= std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("too many nodes (limit 2^32 - 1)");
    uint32_t id = static_cast<uint32_t>(orig_id_.size());
    id_map_.emplace(raw, id);
    orig_id_.push_back(raw);
    return id;
}

void Graph::load_node_ids(const std::string& path) {
    std::string text = read_whole_file(path);
    for_each_line(text, [&](const char* p, const char* le) {
        if (is_comment_or_blank(p, le)) return;
        int64_t id;
        if (parse_int(p, le, id)) intern(id);   // first column only
    });
}

void Graph::load_edges(const std::string& path) {
    const uint32_t nodes_before = num_nodes();
    std::string text = read_whole_file(path);

    // Pass 1: parse every numeric line into raw (src, dst) pairs.
    std::vector<std::pair<int64_t, int64_t>> raw;
    raw.reserve(text.size() / 12 + 16);
    for_each_line(text, [&](const char* p, const char* le) {
        if (is_comment_or_blank(p, le)) { ++stats_.lines_skipped; return; }
        int64_t a, b;
        const char* q = p;
        if (!parse_int(q, le, a) || !parse_int(q, le, b)) {
            ++stats_.lines_skipped;   // text header such as "txId1,txId2"
            return;
        }
        raw.emplace_back(a, b);
    });

    // Many C++ edge-list formats start with a numeric "num_nodes num_edges"
    // line. Treat the first pair as that header only if all of these hold:
    //   - at least 100 edge lines follow it (tiny files are ambiguous)
    //   - its second number == the number of remaining lines
    //   - every id in the remaining lines lies in [0, first number)
    // so a genuine first edge is never dropped by accident.
    size_t first = 0;
    const size_t kMinLines = 100;
    if (raw.size() > kMinLines && raw[0].first > 0 &&
        raw[0].second >= 0 && static_cast<uint64_t>(raw[0].second) == raw.size() - 1) {
        const int64_t n_hdr = raw[0].first;
        bool ids_in_range = true;
        for (size_t i = 1; i < raw.size() && ids_in_range; ++i)
            ids_in_range = raw[i].first >= 0 && raw[i].first < n_hdr &&
                           raw[i].second >= 0 && raw[i].second < n_hdr;
        if (ids_in_range) {
            first = 1;
            stats_.header_skipped = true;
            stats_.header_nodes = static_cast<uint64_t>(raw[0].first);
            stats_.header_edges = static_cast<uint64_t>(raw[0].second);
            ++stats_.lines_skipped;
        }
    }

    // Pass 2: intern ids and keep arcs.
    std::vector<std::pair<uint32_t, uint32_t>> arcs;
    arcs.reserve(raw.size());
    for (size_t i = first; i < raw.size(); ++i) {
        ++stats_.lines_read;
        uint32_t u = intern(raw[i].first);
        uint32_t v = intern(raw[i].second);
        if (u == v) { ++stats_.self_loops; continue; }
        arcs.emplace_back(u, v);
    }
    raw.clear();
    raw.shrink_to_fit();

    build_csr(arcs);

    // Nodes listed in the --nodes file but never touched by an arc.
    for (uint32_t v = 0; v < nodes_before; ++v)
        if (degree(v) == 0) ++stats_.isolated_nodes;
}

void Graph::build_csr(const std::vector<std::pair<uint32_t, uint32_t>>& arcs) {
    const uint32_t n = num_nodes();

    // 1. Count raw entries per node: each arc u->v gives one entry to u and one to v.
    std::vector<uint64_t> count(static_cast<size_t>(n) + 1, 0);
    for (const auto& e : arcs) { ++count[e.first]; ++count[e.second]; }

    std::vector<uint64_t> start(static_cast<size_t>(n) + 1, 0);
    for (uint32_t v = 0; v < n; ++v) start[v + 1] = start[v] + count[v];

    // 2. Fill raw entries.
    std::vector<Neighbor> raw(start[n]);
    std::vector<uint64_t> pos(start.begin(), start.end() - 1);
    for (const auto& e : arcs) {
        raw[pos[e.first]++]  = {e.second, OUT};  // u sees v as an out-neighbour
        raw[pos[e.second]++] = {e.first,  IN};   // v sees u as an in-neighbour
    }

    // 3. Sort each node's list and merge repeated neighbours by OR-ing flags.
    offset_.assign(static_cast<size_t>(n) + 1, 0);
    adj_.clear();
    adj_.reserve(raw.size());
    uint64_t dup_entries = 0;  // duplicate raw entries removed (each dup arc removes 2)

    for (uint32_t v = 0; v < n; ++v) {
        auto b = raw.begin() + static_cast<std::ptrdiff_t>(start[v]);
        auto e = raw.begin() + static_cast<std::ptrdiff_t>(start[v + 1]);
        std::sort(b, e, [](const Neighbor& x, const Neighbor& y) {
            return x.id < y.id || (x.id == y.id && x.dir < y.dir);
        });
        offset_[v] = adj_.size();
        for (auto it = b; it != e; ++it) {
            if (!adj_.empty() && adj_.size() > offset_[v] && adj_.back().id == it->id) {
                if (adj_.back().dir & it->dir) ++dup_entries;  // same direction seen again
                adj_.back().dir |= it->dir;
            } else {
                adj_.push_back(*it);
            }
        }
    }
    offset_[n] = adj_.size();

    // 4. Statistics.
    stats_.duplicate_arcs = dup_entries / 2;
    uint64_t arc_count = 0, mutual = 0;
    for (uint32_t v = 0; v < n; ++v)
        for (const Neighbor* p = begin(v); p != end(v); ++p) {
            if (p->dir & OUT) ++arc_count;
            if (p->dir == (OUT | IN) && v < p->id) ++mutual;
        }
    stats_.arcs = arc_count;
    stats_.mutual_pairs = mutual;
}

}  // namespace triad
