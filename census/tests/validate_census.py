"""Validate the C++ triad census against networkx.triadic_census.

Run from the census/ folder after building:
    python tests/validate_census.py --bin build/triad_census
    python tests/validate_census.py --bin build/triad_census --elliptic

Checks:
  1. all 64 possible arc patterns on 3 nodes (every entry of the type table)
  2. random directed graphs of different sizes, densities and reciprocity,
     including hub-heavy graphs and isolated nodes
  3. messy input: headers, comments, commas, self-loops, duplicates, big ids
  4. (optional, --elliptic) the full Elliptic graph from data/processed/
Exit code 0 only if every check matches exactly.
"""
import argparse
import os
import random
import re
import subprocess
import sys
import tempfile
import time

import networkx as nx

NAMES = ["003", "012", "102", "021D", "021U", "021C", "111D", "111U",
         "030T", "030C", "201", "120D", "120U", "120C", "210", "300"]

SEP = re.compile(r"[\s,;]+")


def run_cpp(binary, edge_path, node_path=None):
    cmd = [binary, edge_path, "--quiet"]
    if node_path:
        cmd += ["--nodes", node_path]
    t0 = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if out.returncode != 0:
        raise RuntimeError(f"C++ failed on {edge_path}: {out.stderr}")
    lines = out.stdout.strip().splitlines()
    assert lines[0] == "triad,count", lines[0]
    census = {}
    for line in lines[1:]:
        name, count = line.split(",")
        census[name] = int(count)
    assert list(census) == NAMES, "unexpected triad order"
    return census, elapsed


def nx_census(edges, extra_nodes=()):
    G = nx.DiGraph()
    G.add_nodes_from(extra_nodes)
    G.add_edges_from(edges)
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    return dict(nx.triadic_census(G)), G


def write_edges(path, edges, sep=" "):
    with open(path, "w") as f:
        for a, b in edges:
            f.write(f"{a}{sep}{b}\n")


def write_nodes(path, nodes):
    with open(path, "w") as f:
        f.write("node_id\n")
        for v in nodes:
            f.write(f"{v}\n")


def compare(label, cpp, ref):
    bad = [k for k in NAMES if cpp[k] != ref.get(k, 0)]
    if bad:
        print(f"  FAIL {label}")
        for k in bad:
            print(f"       {k:>5}: C++ {cpp[k]}  networkx {ref.get(k, 0)}")
        return False
    return True


# ---------------------------------------------------------------- checks

def check_all_codes(binary, tmp):
    """Every 6-bit arc pattern on nodes v=0, u=1, w=2, in all 6 node orders."""
    print("[1] all 64 arc patterns x 6 node labelings")
    arcs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    ok = True
    edge_path = os.path.join(tmp, "code.txt")
    node_path = os.path.join(tmp, "code_nodes.csv")
    write_nodes(node_path, [0, 1, 2])
    for code in range(64):
        base = [arcs[i] for i in range(6) if code >> i & 1]
        for p in perms:  # relabel nodes so the C++ id order changes
            edges = [(p[a], p[b]) for a, b in base]
            write_edges(edge_path, edges)
            cpp, _ = run_cpp(binary, edge_path, node_path)
            ref, _ = nx_census(edges, [0, 1, 2])
            ok &= compare(f"code {code} perm {p}", cpp, ref)
    print("    ok" if ok else "    FAILED")
    return ok


def random_graph(n, m, recip, hubs, rng):
    nodes = list(range(n))
    weights = None
    if hubs:  # skewed degrees: a few nodes are endpoints very often
        weights = [1.0 / (i + 1) ** 0.9 for i in range(n)]
    edges = []
    for _ in range(m):
        a, b = rng.choices(nodes, weights=weights, k=2)
        edges.append((a, b))
        if rng.random() < recip:
            edges.append((b, a))
    # random raw ids so internal order != numeric order
    ids = rng.sample(range(10, 10 * n + 10), n)
    return [(ids[a], ids[b]) for a, b in edges], ids


def check_random(binary, tmp, trials, seed):
    print(f"[2] {trials} random graphs (seed {seed})")
    rng = random.Random(seed)
    configs = [
        # n,    m,     recip, hubs
        (10,    15,    0.3,   False),
        (30,    120,   0.5,   False),   # dense: many 3-arc triads
        (50,    600,   0.8,   False),   # very dense, many mutual pairs
        (200,   400,   0.1,   True),
        (1000,  3000,  0.2,   True),
        (3000,  6000,  0.05,  True),
    ]
    ok = True
    edge_path = os.path.join(tmp, "rand.txt")
    node_path = os.path.join(tmp, "rand_nodes.csv")
    for t in range(trials):
        n, m, recip, hubs = configs[t % len(configs)]
        edges, ids = random_graph(n, m, recip, hubs, rng)
        write_edges(edge_path, edges, sep=rng.choice([" ", "\t", ","]))
        write_nodes(node_path, ids)  # includes nodes with no edges
        cpp, _ = run_cpp(binary, edge_path, node_path)
        ref, _ = nx_census(edges, ids)
        ok &= compare(f"trial {t} n={n} m={m}", cpp, ref)
    print("    ok" if ok else "    FAILED")
    return ok


def check_messy(binary, tmp):
    print("[3] messy input file")
    text = (
        "# comment line\n"
        "% another comment\n"
        "txId1,txId2\n"
        "\n"
        "230425980,5530458\n"
        "5530458,230425980\n"
        "5530458, 232022460\n"
        "232022460;232022460\n"          # self-loop
        "230425980,5530458\n"            # duplicate
        "-7\t230425980\r\n"              # negative id, tab, Windows line end
        "9000000000000000000 -7\n"       # very large id
        "12abc 4\n"                      # malformed: skipped
        "232438397 230460314"            # no final newline
    )
    edge_path = os.path.join(tmp, "messy.txt")
    with open(edge_path, "w", newline="") as f:
        f.write(text)
    edges = [(230425980, 5530458), (5530458, 230425980), (5530458, 232022460),
             (232022460, 232022460), (230425980, 5530458), (-7, 230425980),
             (9000000000000000000, -7), (232438397, 230460314)]
    cpp, _ = run_cpp(binary, edge_path)
    ref, _ = nx_census(edges)
    ok = compare("messy", cpp, ref)

    # numeric "num_nodes num_edges" header must be skipped ...
    rng = random.Random(7)
    body = [(rng.randrange(300), rng.randrange(300)) for _ in range(500)]
    with open(edge_path, "w") as f:
        f.write(f"300 {len(body)}\n" + "".join(f"{a} {b}\n" for a, b in body))
    cpp, _ = run_cpp(binary, edge_path)
    ref, _ = nx_census(body)
    ok &= compare("count header skipped", cpp, ref)

    # ... but real first edges that only look similar must be kept
    for first_edge in [(250, 500), (300, 499), (299, 500)]:
        # (250,500): id 299 >= 250; (300,499): count wrong; (299,500): ids up to 299 not < 299
        lines = [first_edge] + body
        with open(edge_path, "w") as f:
            f.write("".join(f"{a} {b}\n" for a, b in lines))
        cpp, _ = run_cpp(binary, edge_path)
        ref, _ = nx_census(lines)
        ok &= compare(f"first edge {first_edge} kept", cpp, ref)

    print("    ok" if ok else "    FAILED")
    return ok


def read_edge_file(path):
    """Same rules as the C++ loader, including the "num_nodes num_edges" header."""
    pairs = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s[0] in "#%":
                continue
            parts = SEP.split(s)
            try:
                pairs.append((int(parts[0]), int(parts[1])))
            except (ValueError, IndexError):
                continue  # text header
    if is_count_header(pairs):
        print(f"    header line '{pairs[0][0]} {pairs[0][1]}' skipped")
        pairs = pairs[1:]
    return pairs


def is_count_header(pairs, min_lines=100):
    """Mirror of the C++ rule for a numeric "num_nodes num_edges" first line."""
    if len(pairs) <= min_lines:
        return False
    n, m = pairs[0]
    if n <= 0 or m != len(pairs) - 1:
        return False
    return all(0 <= a < n and 0 <= b < n for a, b in pairs[1:])


def read_node_ids(path):
    ids = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s[0] in "#%":
                continue
            try:
                ids.append(int(SEP.split(s)[0]))
            except ValueError:
                continue
    return ids


def check_elliptic(binary, edge_path, node_path):
    print(f"[4] Elliptic: {edge_path}")
    if not os.path.exists(edge_path):
        print("    edge file not found - run scripts/prepare_elliptic.py first")
        return False
    if node_path and not os.path.exists(node_path):
        node_path = None
    cpp, t_cpp = run_cpp(binary, edge_path, node_path)
    edges = read_edge_file(edge_path)
    nodes = read_node_ids(node_path) if node_path else []
    print(f"    C++ done in {t_cpp:.2f} s, running networkx (can take a few minutes)...")
    t0 = time.perf_counter()
    ref, G = nx_census(edges, nodes)
    t_nx = time.perf_counter() - t0
    print(f"    networkx done in {t_nx:.1f} s  "
          f"(nodes {G.number_of_nodes()}, arcs {G.number_of_edges()})")
    ok = compare("elliptic", cpp, ref)
    print("    triad census:")
    for k in NAMES:
        print(f"      {k:>5} {cpp[k]:>20,}")
    print(f"    speedup vs networkx: {t_nx / t_cpp:.0f}x" if ok else "    FAILED")
    return ok


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    default_bin = os.path.join(here, "..", "build",
                               "triad_census.exe" if os.name == "nt" else "triad_census")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=default_bin, help="path to the triad_census binary")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--elliptic", action="store_true", help="also check the full Elliptic graph")
    ap.add_argument("--edges", default=os.path.join(repo, "data", "processed", "elliptic_edges.txt"))
    ap.add_argument("--nodes", default=os.path.join(repo, "data", "processed", "elliptic_nodes.csv"))
    args = ap.parse_args()

    binary = os.path.abspath(args.bin)
    if not os.path.exists(binary):
        sys.exit(f"binary not found: {binary}  (build it first: see census/README.md)")

    with tempfile.TemporaryDirectory() as tmp:
        results = [
            check_all_codes(binary, tmp),
            check_random(binary, tmp, args.trials, args.seed),
            check_messy(binary, tmp),
        ]
        if args.elliptic:
            results.append(check_elliptic(binary, args.edges, args.nodes))

    if all(results):
        print("\nALL CHECKS PASSED: C++ census matches networkx exactly")
        return 0
    print("\nSOME CHECKS FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
