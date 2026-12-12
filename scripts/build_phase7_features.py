"""Phase 7: features that go beyond degree, plus a degree-only control.

Input (from earlier phases):
    data/processed/elliptic_edges.txt          edge list (first line "n m")
    data/processed/elliptic_triad_features.csv node_id, txId, time_step, label + 52 triad columns

Output:
    data/processed/elliptic_phase7_features.csv
        node_id, txId, time_step, label, then four groups of columns:

    DEG   (degree-only control, 9 columns)
          in, out, C(in,2), C(out,2), in*out, and the sums of in-degree and
          out-degree over the node's in-neighbours and over its out-neighbours.
          On a graph with no mutual arcs every open-triad role count is one of
          these minus a closed-triad correction, for example
              fan-out centre = C(out, 2) - closed triads where the node is a source
              fan-in sender  = sum over out-neighbours B of (in(B) - 1) - closed ...
          so if TRI does no better than DEG, the triads add nothing beyond degree.
          The script checks the first three identities on the real data.

    CLO   (closure, 4 columns)
          clustering = closed triads / C(in + out, 2), closed share of all
          connected triads, and the three 030T roles as shares of the node's
          closed triads (source / middle / sink).

    NBR   (neighbour-averaged triad profiles, 12 columns)
          mean over in-neighbours and over out-neighbours of 6 triad columns
          (t_021D, t_021U, t_021C, t_030T, fan-out centre, fan-in centre):
          what the triads look like one step away.

    NDEG  (control for NBR, 18 columns)
          mean over in-neighbours and over out-neighbours of the 9 DEG
          columns: neighbour-averaged degree. A neighbour's triad counts are
          degree formulas of that neighbour and its neighbours, so NBR only
          shows triad value if it beats NDEG.

    TRI columns are not repeated here; they stay in elliptic_triad_features.csv.

Run from the repo root:
    python3 scripts/build_phase7_features.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NBR_BASE = ["t_021D", "t_021U", "t_021C", "t_030T", "r_021D_out2_in0", "r_021U_out0_in2"]


def load_edges(path):
    with open(path) as f:
        first = f.readline().split()
    skip = 1 if len(first) == 2 and all(x.isdigit() for x in first) else 0
    e = pd.read_csv(path, sep=r"[\s,]+", header=None, skiprows=skip, engine="python",
                    comment="#", names=["src", "dst"], dtype=np.int64)
    e = e[e.src != e.dst].drop_duplicates()
    return e.src.values, e.dst.values


def neighbour_sum(n, a, b, values):
    """sum over arcs a -> b of values[b], collected at a"""
    return np.bincount(a, weights=values[b], minlength=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default=os.path.join(REPO, "data", "processed", "elliptic_edges.txt"))
    ap.add_argument("--triads", default=os.path.join(REPO, "data", "processed",
                                                    "elliptic_triad_features.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "data", "processed",
                                                 "elliptic_phase7_features.csv"))
    args = ap.parse_args()

    tri = pd.read_csv(args.triads)
    n = len(tri)
    if not (tri.node_id.values == np.arange(n)).all():
        sys.exit("expected node_id 0..n-1 in order in the triad file")
    src, dst = load_edges(args.edges)
    if src.max() >= n or dst.max() >= n:
        sys.exit("edge list has node ids beyond the triad file")
    pairs = set(zip(src.tolist(), dst.tolist()))
    mutual = sum((d, s) in pairs for s, d in pairs)
    print(f"{n:,} nodes, {len(src):,} arcs, {mutual // 2} mutual pairs")

    din = np.bincount(dst, minlength=n).astype(float)
    dout = np.bincount(src, minlength=n).astype(float)
    out = pd.DataFrame({"node_id": tri.node_id, "txId": tri.txId,
                        "time_step": tri.time_step, "label": tri.label})

    # ---- DEG: degree-only control ----
    out["deg_in"] = din
    out["deg_out"] = dout
    out["deg_in_pairs"] = din * (din - 1) / 2
    out["deg_out_pairs"] = dout * (dout - 1) / 2
    out["deg_in_x_out"] = din * dout
    out["deg_outnbr_in_sum"] = neighbour_sum(n, src, dst, din)     # x -> B, in(B)
    out["deg_outnbr_out_sum"] = neighbour_sum(n, src, dst, dout)   # x -> B, out(B)
    out["deg_innbr_in_sum"] = neighbour_sum(n, dst, src, din)      # B -> x, in(B)
    out["deg_innbr_out_sum"] = neighbour_sum(n, dst, src, dout)    # B -> x, out(B)

    # Check: open-triad role counts = degree formula - closed-triad correction.
    if mutual == 0:
        checks = [
            ("fan-out centre", tri.r_021D_out2_in0 + tri.r_030T_out2_in0, out.deg_out_pairs),
            ("fan-in centre", tri.r_021U_out0_in2 + tri.r_030T_out0_in2, out.deg_in_pairs),
            ("chain middle", tri.r_021C_out1_in1 + tri.r_030T_out1_in1, out.deg_in_x_out),
        ]
        for name, lhs, rhs in checks:
            ok = np.allclose(lhs.values, rhs.values)
            print(f"  check {name:<15} open + closed == degree formula: {'ok' if ok else 'FAILED'}")
            if not ok:
                sys.exit("degree identity failed - triad or edge file is out of date")

    # ---- CLO: closure ----
    closed = (tri.t_030T + tri.get("t_030C", 0)).astype(float).values
    connected = tri[[c for c in tri.columns if c.startswith("t_") and c not in
                     ("t_003", "t_012", "t_102")]].sum(axis=1).values.astype(float)
    deg = din + dout
    pairs_all = deg * (deg - 1) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        out["clo_clustering"] = np.where(pairs_all > 0, closed / pairs_all, 0.0)
        out["clo_closed_share"] = np.where(connected > 0, closed / connected, 0.0)
        for role, name in [("r_030T_out2_in0", "clo_030T_source_share"),
                           ("r_030T_out1_in1", "clo_030T_middle_share"),
                           ("r_030T_out0_in2", "clo_030T_sink_share")]:
            out[name] = np.where(closed > 0, tri[role].values / np.maximum(closed, 1), 0.0)
    out = out.drop(columns=["clo_030T_middle_share"])   # = 1 - source - sink; keep 4 columns

    # ---- NBR: neighbour-averaged triad profiles ----
    for c in NBR_BASE:
        v = tri[c].values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"nbr_in_mean_{c}"] = np.where(din > 0, neighbour_sum(n, dst, src, v) / din, 0.0)
            out[f"nbr_out_mean_{c}"] = np.where(dout > 0, neighbour_sum(n, src, dst, v) / dout, 0.0)

    # ---- NDEG: neighbour-averaged degree (control for NBR) ----
    deg_cols = [c for c in out.columns if c.startswith("deg_")]
    for c in deg_cols:
        v = out[c].values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"ndeg_in_mean_{c[4:]}"] = np.where(din > 0, neighbour_sum(n, dst, src, v) / din, 0.0)
            out[f"ndeg_out_mean_{c[4:]}"] = np.where(dout > 0, neighbour_sum(n, src, dst, v) / dout, 0.0)

    out.to_csv(args.out, index=False, float_format="%.6g")
    groups = {g: [c for c in out.columns if c.startswith(g + "_")] for g in ("deg", "clo", "nbr", "ndeg")}
    print(f"wrote {args.out}: {len(out):,} rows, "
          + ", ".join(f"{g.upper()} {len(c)}" for g, c in groups.items()))

    lab = out[out.label.isin([0, 1])]
    show = ["deg_out", "deg_in", "clo_clustering", "nbr_out_mean_r_021U_out0_in2",
            "nbr_in_mean_r_021D_out2_in0"]
    print("\nmedian / share non-zero by label:")
    print(f"  {'feature':<30}{'licit':>18}{'illicit':>18}")
    for c in show:
        a, b = lab[lab.label == 0][c], lab[lab.label == 1][c]
        print(f"  {c:<30}{a.median():>9.3g} / {a.ne(0).mean():4.0%}{b.median():>9.3g} / {b.ne(0).mean():4.0%}")


if __name__ == "__main__":
    main()
