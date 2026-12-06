"""Validate the C++ per-node triad counts (--per-node).

Run from the census/ folder after building:
    python3 tests/validate_node_profiles.py
    python3 tests/validate_node_profiles.py --elliptic

Checks:
  1. small random graphs: brute force over EVERY triple of nodes; triad type
     from networkx, role = node's out/in degree inside the triad. All 52
     columns must match for every node.
  2. (--elliptic) full Elliptic graph:
     a. for each type, sum over nodes == 3 x global census (each triad has 3 nodes)
     b. each row sums to C(n-1, 2)  (number of triads containing that node)
     c. every type column == sum of its role columns
     d. independent Python count for a sample of nodes (highest degree,
        labelled illicit/licit, random), compared column by column
"""
import argparse
import csv
import itertools
import os
import random
import subprocess
import sys
import tempfile

import networkx as nx

NAMES = ["003", "012", "102", "021D", "021U", "021C", "111D", "111U",
         "030T", "030C", "201", "120D", "120U", "120C", "210", "300"]


def code_to_name_table():
    """6-bit arc code -> triad name, taken from networkx (independent of C++)."""
    arcs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
    table = {}
    for code in range(64):
        G = nx.DiGraph()
        G.add_nodes_from([0, 1, 2])
        G.add_edges_from(arcs[i] for i in range(6) if code >> i & 1)
        table[code] = next(k for k, v in nx.triadic_census(G).items() if v)
    return table


CODE_NAME = code_to_name_table()


def triad_code(G, a, b, c):
    """Arc code with a, b, c in positions v, u, w."""
    pairs = [(a, b), (b, a), (a, c), (c, a), (b, c), (c, b)]
    return sum(1 << i for i, (x, y) in enumerate(pairs) if G.has_edge(x, y))


def role_name(G, x, others):
    out_d = sum(G.has_edge(x, y) for y in others)
    in_d = sum(G.has_edge(y, x) for y in others)
    return out_d, in_d


def run_cpp(binary, edge_path, node_path, out_csv):
    cmd = [binary, edge_path, "--quiet", "--per-node", out_csv]
    if node_path:
        cmd += ["--nodes", node_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    census = {}
    for line in r.stdout.strip().splitlines()[1:]:
        k, v = line.split(",")
        census[k] = int(v)
    with open(out_csv) as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = {int(row[0]): [int(x) for x in row[1:]] for row in rd}
    return header[1:], rows, census


def brute_profiles(G, header):
    """Count (type, role) for every node over every triple."""
    col = {h: i for i, h in enumerate(header)}
    prof = {x: [0] * len(header) for x in G.nodes}
    for a, b, c in itertools.combinations(G.nodes, 3):
        name = CODE_NAME[triad_code(G, a, b, c)]
        for x, others in ((a, (b, c)), (b, (a, c)), (c, (a, b))):
            o, i = role_name(G, x, others)
            prof[x][col[f"t_{name}"]] += 1
            prof[x][col[f"r_{name}_out{o}_in{i}"]] += 1
    return prof


def compare_rows(label, header, cpp_row, ref_row):
    bad = [(h, c, r) for h, c, r in zip(header, cpp_row, ref_row) if c != r]
    if bad:
        print(f"  FAIL {label}")
        for h, c, r in bad[:8]:
            print(f"       {h:>18}: C++ {c}  reference {r}")
        return False
    return True


def check_small(binary, tmp, trials, seed):
    print(f"[1] {trials} small random graphs, brute force over all triples")
    rng = random.Random(seed)
    edge_path = os.path.join(tmp, "e.txt")
    node_path = os.path.join(tmp, "n.csv")
    out_csv = os.path.join(tmp, "pn.csv")
    ok = True
    for t in range(trials):
        n = rng.choice([3, 4, 6, 10, 20, 35])
        p = rng.choice([0.05, 0.15, 0.4, 0.8])
        recip = rng.choice([0.0, 0.3, 0.9])
        ids = rng.sample(range(1000, 100000), n)
        edges = []
        for a in ids:
            for b in ids:
                if a != b and rng.random() < p:
                    edges.append((a, b))
                    if rng.random() < recip:
                        edges.append((b, a))
        with open(edge_path, "w") as f:
            f.writelines(f"{a} {b}\n" for a, b in edges)
        with open(node_path, "w") as f:
            f.write("node_id\n")
            f.writelines(f"{v}\n" for v in ids)   # keeps isolated nodes
        header, rows, _ = run_cpp(binary, edge_path, node_path, out_csv)
        G = nx.DiGraph()
        G.add_nodes_from(ids)
        G.add_edges_from(edges)
        ref = brute_profiles(G, header)
        if set(rows) != set(ids):
            print(f"  FAIL trial {t}: node set differs")
            ok = False
            continue
        for x in ids:
            ok &= compare_rows(f"trial {t} n={n} node {x}", header, rows[x], ref[x])
    print("    ok" if ok else "    FAILED")
    return ok


# ------------------------------------------------------------- Elliptic

def read_edges(path):
    pairs = []
    with open(path) as f:
        for line in f:
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                pairs.append((int(parts[0]), int(parts[1])))
            except ValueError:
                pass
    # "num_nodes num_edges" header, same rule as the C++ loader
    if len(pairs) > 100:
        n, m = pairs[0]
        if n > 0 and m == len(pairs) - 1 and all(0 <= a < n and 0 <= b < n for a, b in pairs[1:]):
            pairs = pairs[1:]
    return pairs


def local_profile(G, U, x, header, n, dyads):
    """Independent count of every role for node x by direct enumeration.
    G: DiGraph, U: undirected view, dyads: list of (y, z, is_mutual) for all pairs."""
    col = {h: i for i, h in enumerate(header)}
    prof = [0] * len(header)

    def add(name, o, i, k=1):
        prof[col[f"t_{name}"]] += k
        prof[col[f"r_{name}_out{o}_in{i}"]] += k

    Nx = set(U[x])
    seen = set()
    for y in Nx:
        Ny = set(U[y])
        S = (Nx | Ny) - {x, y}
        # connected triads {x, y, z}: z adjacent to x or y
        for z in S:
            key = frozenset((y, z))
            if key in seen:
                continue
            seen.add(key)
            name = CODE_NAME[triad_code(G, x, y, z)]
            add(name, *role_name(G, x, (y, z)))
        # x-y is the only connected pair
        k = n - 2 - len(S)
        mutual = G.has_edge(x, y) and G.has_edge(y, x)
        if mutual:
            add("102", 1, 1, k)
        elif G.has_edge(x, y):
            add("012", 1, 0, k)
        else:
            add("012", 0, 1, k)
    # x adjacent to neither y nor z, but y-z connected
    blocked = Nx | {x}
    for y, z, mutual in dyads:
        if y in blocked or z in blocked:
            continue
        add("102" if mutual else "012", 0, 0)
    # empty triads
    rest = (n - 1) * (n - 2) // 2 - sum(prof[col[f"t_{t}"]] for t in NAMES)
    add("003", 0, 0, rest)
    return prof


def check_elliptic(binary, tmp, edge_path, node_path, sample, seed):
    print(f"[2] Elliptic per-node counts: {edge_path}")
    if not os.path.exists(edge_path):
        print("    edge file not found")
        return False
    out_csv = os.path.join(tmp, "elliptic_pn.csv")
    header, rows, census = run_cpp(binary, edge_path, node_path, out_csv)
    n = len(rows)
    tcols = {t: header.index(f"t_{t}") for t in NAMES}
    ok = True

    # a. sums over nodes = 3 x global census
    for t in NAMES:
        s = sum(r[tcols[t]] for r in rows.values())
        if s != 3 * census[t]:
            print(f"  FAIL sum {t}: {s} != 3 x {census[t]}")
            ok = False
    print("    a. type sums = 3 x global census:", "ok" if ok else "FAILED")

    # b. row sums, c. type == sum of roles
    total = (n - 1) * (n - 2) // 2
    role_idx = {t: [i for i, h in enumerate(header) if h.startswith(f"r_{t}_")] for t in NAMES}
    b_ok = c_ok = True
    for x, r in rows.items():
        if sum(r[tcols[t]] for t in NAMES) != total:
            b_ok = False
        for t in NAMES:
            if r[tcols[t]] != sum(r[i] for i in role_idx[t]):
                c_ok = False
    print("    b. every row sums to C(n-1,2):", "ok" if b_ok else "FAILED")
    print("    c. type columns = sum of role columns:", "ok" if c_ok else "FAILED")
    ok &= b_ok and c_ok

    # d. independent Python count for sampled nodes
    edges = read_edges(edge_path)
    G = nx.DiGraph()
    G.add_nodes_from(rows)
    G.add_edges_from(edges)
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    U = G.to_undirected(as_view=True)
    dyads = []
    for y, z in U.edges():
        dyads.append((y, z, G.has_edge(y, z) and G.has_edge(z, y)))

    rng = random.Random(seed)
    by_deg = sorted(rows, key=lambda v: U.degree(v), reverse=True)
    picks = by_deg[:5] + rng.sample(list(rows), sample)
    if node_path and os.path.exists(node_path):
        # a few nodes of every known label (anything except -1 / unknown / blank)
        labelled = {}
        with open(node_path) as f:
            rd = csv.DictReader(f)
            for row in rd:
                lab = str(row.get("label", "")).strip()
                if lab and lab not in ("-1", "unknown"):
                    labelled.setdefault(lab, []).append(int(row[rd.fieldnames[0]]))
        for lab in labelled.values():
            picks += rng.sample(lab, min(5, len(lab)))
    picks = list(dict.fromkeys(picks))
    d_ok = True
    for x in picks:
        ref = local_profile(G, U, x, header, n, dyads)
        d_ok &= compare_rows(f"node {x} (degree {U.degree(x)})", header, rows[x], ref)
    print(f"    d. independent count on {len(picks)} nodes (max degree {U.degree(by_deg[0])}):",
          "ok" if d_ok else "FAILED")
    return ok and d_ok


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    default_bin = os.path.join(here, "..", "build",
                               "triad_census.exe" if os.name == "nt" else "triad_census")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=default_bin)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--elliptic", action="store_true")
    ap.add_argument("--sample", type=int, default=15, help="random nodes for check 2d")
    ap.add_argument("--edges", default=os.path.join(repo, "data", "processed", "elliptic_edges.txt"))
    ap.add_argument("--nodes", default=os.path.join(repo, "data", "processed", "elliptic_nodes.csv"))
    args = ap.parse_args()

    binary = os.path.abspath(args.bin)
    if not os.path.exists(binary):
        sys.exit(f"binary not found: {binary}")
    with tempfile.TemporaryDirectory() as tmp:
        results = [check_small(binary, tmp, args.trials, args.seed)]
        if args.elliptic:
            results.append(check_elliptic(binary, tmp, args.edges, args.nodes, args.sample, args.seed))
    if all(results):
        print("\nALL CHECKS PASSED: per-node triad counts are exact")
        return 0
    print("\nSOME CHECKS FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
