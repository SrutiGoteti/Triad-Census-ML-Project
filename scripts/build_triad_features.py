"""Phase 2: build the per-node triad feature file for Elliptic.

Runs the C++ program with --per-node, then joins the counts with
elliptic_nodes.csv (txId, time step, label).

Run from the repo root (WSL Ubuntu, after `make` in census/):
    python3 scripts/build_triad_features.py

Writes:
    results/elliptic_node_triads.csv            raw C++ output (node_id + 52 columns)
    data/processed/elliptic_triad_features.csv  node_id, txId, time_step, label + 52 columns
Uses only the Python standard library.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# Triad types that need no reciprocal arc and contain at least two connected
# pairs: the informative "local pattern" features for a flow graph.
SUMMARY = ["t_021D", "t_021U", "t_021C", "t_030T",
           "r_021D_out2_in0", "r_021D_out0_in1",
           "r_021U_out0_in2", "r_021U_out1_in0",
           "r_021C_out1_in1",
           "r_030T_out2_in0", "r_030T_out1_in1", "r_030T_out0_in2"]


def main():
    exe = "triad_census.exe" if os.name == "nt" else "triad_census"
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(REPO, "census", "build", exe))
    ap.add_argument("--edges", default=os.path.join(REPO, "data", "processed", "elliptic_edges.txt"))
    ap.add_argument("--nodes", default=os.path.join(REPO, "data", "processed", "elliptic_nodes.csv"))
    ap.add_argument("--raw", default=os.path.join(REPO, "results", "elliptic_node_triads.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "data", "processed", "elliptic_triad_features.csv"))
    args = ap.parse_args()

    for p in (args.bin, args.edges, args.nodes):
        if not os.path.exists(p):
            sys.exit(f"missing: {p}")
    os.makedirs(os.path.dirname(args.raw), exist_ok=True)

    # 1. C++ per-node counts
    t0 = time.perf_counter()
    r = subprocess.run([args.bin, args.edges, "--nodes", args.nodes, "--per-node", args.raw],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("C++ failed:\n" + r.stderr)
    print(r.stderr.strip())
    print(f"C++ total (incl. writing CSV): {time.perf_counter() - t0:.2f} s\n")

    # 2. read node table (first column = node id used in the edge file)
    with open(args.nodes) as f:
        rd = csv.DictReader(f)
        id_col = rd.fieldnames[0]
        meta_cols = rd.fieldnames[1:]
        meta = {int(row[id_col]): [row[c] for c in meta_cols] for row in rd}

    # 3. join and write
    with open(args.raw) as f:
        rd = csv.reader(f)
        feat_cols = next(rd)[1:]
        feats = {int(row[0]): row[1:] for row in rd}

    missing = set(meta) - set(feats)
    extra = set(feats) - set(meta)
    if missing or extra:
        sys.exit(f"node mismatch: {len(missing)} nodes without features, "
                 f"{len(extra)} feature rows without a node entry")

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([id_col] + meta_cols + feat_cols)
        for v in sorted(meta):
            w.writerow([v] + meta[v] + feats[v])
    print(f"wrote {args.out}: {len(meta)} rows x {len(feat_cols)} triad columns")

    # 4. short summary
    idx = {c: i for i, c in enumerate(feat_cols)}
    zero = [c for c in feat_cols if all(feats[v][idx[c]] == "0" for v in feats)]
    print(f"columns that are 0 for every node ({len(zero)}): {', '.join(zero)}")

    if "label" in meta_cols:
        li = meta_cols.index("label")
        groups = {}
        for v, m in meta.items():
            groups.setdefault(m[li], []).append(v)
        labels = sorted(groups)
        print("\nmean count per node, by label  (" +
              ", ".join(f"{lab}: {len(groups[lab]):,} nodes" for lab in labels) + ")")
        print(f"{'feature':>18} " + " ".join(f"{('label ' + lab):>12}" for lab in labels))
        for c in SUMMARY:
            if c not in idx:
                continue
            means = [sum(int(feats[v][idx[c]]) for v in groups[lab]) / len(groups[lab]) for lab in labels]
            print(f"{c:>18} " + " ".join(f"{m:12.3f}" for m in means))


if __name__ == "__main__":
    main()
