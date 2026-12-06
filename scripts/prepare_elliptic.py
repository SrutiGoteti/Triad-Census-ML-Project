"""
Phase 0: load the Elliptic dataset, print statistics, and convert it for the C++ code.

Inputs  (data/raw/elliptic/):
    elliptic_txs_features.csv   no header; col 0 = txId, col 1 = time step, cols 2.. = features
    elliptic_txs_classes.csv    txId, class   ("1" = illicit, "2" = licit, "unknown")
    elliptic_txs_edgelist.csv   txId1, txId2  (directed: money flows txId1 -> txId2)

Outputs (data/processed/):
    elliptic_edges.txt   first line "n m", then one "src dst" per line, ids 0..n-1
    elliptic_nodes.csv   node_id, txId, time_step, label   (label: 1 illicit, 0 licit, -1 unknown)

Usage:
    python scripts/prepare_elliptic.py [--raw data/raw/elliptic] [--out data/processed]
"""
import argparse
import os
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/elliptic")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()

    f_feat = os.path.join(args.raw, "elliptic_txs_features.csv")
    f_cls = os.path.join(args.raw, "elliptic_txs_classes.csv")
    f_edge = os.path.join(args.raw, "elliptic_txs_edgelist.csv")
    for f in (f_feat, f_cls, f_edge):
        if not os.path.exists(f):
            sys.exit(f"Missing {f}. Download the dataset from Kaggle (see README).")

    print("Loading files ...")
    feats = pd.read_csv(f_feat, header=None)
    classes = pd.read_csv(f_cls)
    edges = pd.read_csv(f_edge)

    feats = feats.rename(columns={0: "txId", 1: "time_step"})
    classes.columns = ["txId", "class"]
    edges.columns = ["src", "dst"]

    # Map labels: illicit = 1, licit = 0, unknown = -1
    label_map = {"1": 1, "2": 0, "unknown": -1}
    classes["label"] = classes["class"].astype(str).map(label_map)
    if classes["label"].isna().any():
        sys.exit("Unexpected values in the class column.")

    nodes = feats[["txId", "time_step"]].merge(classes[["txId", "label"]], on="txId", how="left")
    if nodes["label"].isna().any():
        sys.exit("Some transactions have no class entry.")

    # Contiguous integer ids 0..n-1 for the C++ code
    nodes = nodes.reset_index(drop=True)
    nodes.insert(0, "node_id", range(len(nodes)))
    id_of = dict(zip(nodes["txId"], nodes["node_id"]))

    missing = ~edges["src"].isin(id_of) | ~edges["dst"].isin(id_of)
    if missing.any():
        print(f"Warning: dropping {missing.sum()} edges that reference unknown transactions")
        edges = edges[~missing]

    e = pd.DataFrame({"src": edges["src"].map(id_of), "dst": edges["dst"].map(id_of)})
    self_loops = (e["src"] == e["dst"]).sum()
    dupes = e.duplicated().sum()
    e = e[e["src"] != e["dst"]].drop_duplicates()

    n, m = len(nodes), len(e)
    n_feat = feats.shape[1] - 1  # every column except txId (includes time step)
    lab = nodes["label"].value_counts()

    print("\n=== Elliptic dataset ===")
    print(f"Transactions (nodes):      {n:,}")
    print(f"Payment flows (edges):     {m:,}   (removed {self_loops} self-loops, {dupes} duplicates)")
    print(f"Features per transaction:  {n_feat}  (incl. time step)")
    print(f"Time steps:                {nodes['time_step'].min()} to {nodes['time_step'].max()}")
    print(f"Illicit:                   {lab.get(1, 0):,}  ({lab.get(1, 0) / n:.1%})")
    print(f"Licit:                     {lab.get(0, 0):,}  ({lab.get(0, 0) / n:.1%})")
    print(f"Unknown:                   {lab.get(-1, 0):,}  ({lab.get(-1, 0) / n:.1%})")

    train = nodes[(nodes["time_step"] <= 34) & (nodes["label"] >= 0)]
    test = nodes[(nodes["time_step"] >= 35) & (nodes["label"] >= 0)]
    print(f"\nTime split (labelled only): train steps 1-34 = {len(train):,} "
          f"({train['label'].sum():,} illicit), test steps 35-49 = {len(test):,} "
          f"({test['label'].sum():,} illicit)")

    os.makedirs(args.out, exist_ok=True)
    f_out_edges = os.path.join(args.out, "elliptic_edges.txt")
    with open(f_out_edges, "w") as fh:
        fh.write(f"{n} {m}\n")
        e.to_csv(fh, sep=" ", header=False, index=False)
    nodes.to_csv(os.path.join(args.out, "elliptic_nodes.csv"), index=False)
    print(f"\nWrote {f_out_edges}")
    print(f"Wrote {os.path.join(args.out, 'elliptic_nodes.csv')}")
    print("Phase 0 data check passed.")


if __name__ == "__main__":
    main()
