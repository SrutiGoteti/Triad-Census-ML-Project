"""Phase 7: do triad features add anything beyond degree?

Same setup as Phase 4 (labelled transactions, train steps 1-34, test 35-49,
Random Forest 50 trees / max_features 50 and XGBoost 300 trees depth 6,
5 seeds), with the feature groups from build_phase7_features.py:

    DEG  degree-only control (9)        TRI  triad columns, non-zero (20)
    CLO  closure (4)                    NBR  neighbour-averaged triads (12)
    NDEG neighbour-averaged degree (18), the control for NBR
    GRAPH = DEG + TRI + CLO + NBR (45)
    LF   93 local features              AF   LF + 72 aggregated (165)

Feature sets
    graph only : DEG, TRI, DEG+TRI, DEG+CLO, DEG+NDEG, DEG+NBR,
                 DEG+NDEG+NBR, GRAPH
    with Elliptic features (skipped with --graph-only):
                 LF, LF+DEG, LF+TRI, LF+GRAPH, AF, AF+DEG, AF+TRI, AF+GRAPH

For each set built on a base (e.g. AF+TRI on AF), the gain is measured per
seed (same seed, same model) and reported as mean +- std; "real" means the
mean gain is larger than 2 x its std across seeds and larger than 0.005.

Importance: permutation importance by feature group on the test set (all
columns of one group shuffled together, drop in illicit F1, 5 repeats), for
Random Forest on GRAPH and on AF+GRAPH.

Run from the repo root:
    python3 scripts/build_phase7_features.py
    python3 scripts/train_phase7.py               # needs elliptic_txs_features.csv under data/
    python3 scripts/train_phase7.py --graph-only  # graph features only (quick)
    python3 scripts/train_phase7.py --sets AF+NDEG+NBR --seeds 2   # a quick slice

Writes results/phase7_metrics.csv, phase7_gains.csv, phase7_group_importance.csv,
phase7_f1.png
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TRAIN_STEPS = range(1, 35)
TEST_STEPS = range(35, 50)
SHUTDOWN_STEP = 43
SEEDS = [0, 1, 2, 3, 4]

GRAPH_SETS = {   # name: (groups, base set for the gain or None)
    "DEG": (["DEG"], None),
    "TRI": (["TRI"], None),
    "DEG+TRI": (["DEG", "TRI"], "DEG"),
    "DEG+CLO": (["DEG", "CLO"], "DEG"),
    "DEG+NDEG": (["DEG", "NDEG"], "DEG"),
    "DEG+NBR": (["DEG", "NBR"], "DEG"),
    "DEG+NDEG+NBR": (["DEG", "NDEG", "NBR"], "DEG+NDEG"),
    "GRAPH": (["DEG", "TRI", "CLO", "NBR"], "DEG"),
}
FULL_SETS = {
    "LF": (["LF"], None),
    "LF+DEG": (["LF", "DEG"], "LF"),
    "LF+TRI": (["LF", "TRI"], "LF"),
    "LF+NDEG": (["LF", "DEG", "NDEG"], "LF"),
    "LF+GRAPH": (["LF", "DEG", "TRI", "CLO", "NBR"], "LF"),
    "AF": (["LF", "AGG"], None),
    "AF+DEG": (["LF", "AGG", "DEG"], "AF"),
    "AF+TRI": (["LF", "AGG", "TRI"], "AF"),
    "AF+NDEG": (["LF", "AGG", "DEG", "NDEG"], "AF"),
    "AF+GRAPH": (["LF", "AGG", "DEG", "TRI", "CLO", "NBR"], "AF"),
    "AF+NDEG+NBR": (["LF", "AGG", "DEG", "NDEG", "NBR"], "AF+NDEG"),
}


def find_file(name):
    for root, _, files in os.walk(os.path.join(REPO, "data")):
        if name in files:
            return os.path.join(root, name)
    return None


def load(features_path, triad_path, p7_path):
    tri = pd.read_csv(triad_path)
    p7 = pd.read_csv(p7_path)
    if not (tri.txId.values == p7.txId.values).all():
        sys.exit("triad and phase7 files are not in the same order - rebuild phase7 features")
    tri_cols = [c for c in tri.columns if c.startswith(("t_", "r_")) and tri[c].ne(0).any()]
    df = pd.concat([tri[["txId", "time_step", "label"] + tri_cols],
                    p7.drop(columns=["node_id", "txId", "time_step", "label"])], axis=1)
    groups = {"TRI": tri_cols,
              "DEG": [c for c in p7.columns if c.startswith("deg_")],
              "CLO": [c for c in p7.columns if c.startswith("clo_")],
              "NBR": [c for c in p7.columns if c.startswith("nbr_")],
              "NDEG": [c for c in p7.columns if c.startswith("ndeg_")]}
    df = df[df.label.isin([0, 1])].copy()
    if features_path:
        raw = pd.read_csv(features_path, header=None)
        if raw.shape[1] != 167:
            sys.exit(f"expected 167 columns in {features_path}, found {raw.shape[1]}")
        groups["LF"] = [f"local_{i}" for i in range(1, 94)]
        groups["AGG"] = [f"agg_{i}" for i in range(1, 73)]
        raw.columns = ["txId", "time_step_raw"] + groups["LF"] + groups["AGG"]
        n0 = len(df)
        df = df.merge(raw, on="txId", validate="one_to_one")
        if len(df) != n0:
            sys.exit(f"join mismatch: {n0} labelled rows, {len(df)} after join")
        if not (df.time_step == df.time_step_raw).all():
            sys.exit("time steps differ between the files")
    if (df.label == 1).sum() > (df.label == 0).sum():
        sys.exit("label 1 is the majority class - check the label coding")
    return df, groups


def make_model(kind, seed, n_features):
    if kind == "RF":
        return RandomForestClassifier(n_estimators=50, max_features=min(50, n_features),
                                      n_jobs=-1, random_state=seed)
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                         eval_metric="logloss", n_jobs=-1, random_state=seed)


def group_importance(model, X, y, col_groups, rng, repeats=5):
    base = f1_score(y, model.predict(X), zero_division=0)
    out = {}
    for g, idx in col_groups.items():
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, idx] = X[perm][:, idx]          # shuffle the whole group together
            drops.append(base - f1_score(y, model.predict(Xp), zero_division=0))
        out[g] = (float(np.mean(drops)), float(np.std(drops)))
    return base, out


def plot(metrics, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipped the chart")
        return
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COLORS = {"RF": "#257de0", "XGB": "#f47230"}
    plt.rcParams.update({"font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
                         "font.family": "DejaVu Sans"})
    sets = list(dict.fromkeys(metrics.features))
    models = [m for m in ("RF", "XGB") if m in set(metrics.model)]
    fig, ax = plt.subplots(figsize=(max(6.5, 0.75 * len(sets) + 1.5), 4.2))
    w = 0.8 / len(models)
    x = np.arange(len(sets))
    for i, m in enumerate(models):
        d = metrics[metrics.model == m].set_index("features").reindex(sets)
        ax.bar(x + (i - (len(models) - 1) / 2) * w, d.f1_mean, w * 0.92, yerr=d.f1_std,
               color=COLORS[m], label="Random Forest" if m == "RF" else "XGBoost",
               error_kw={"elinewidth": 1, "ecolor": INK2, "capsize": 0})
    ax.set_xticks(x)
    ax.set_xticklabels(sets, rotation=30, ha="right")
    ax.set_ylabel("illicit F1 (test steps 35-49)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title("Illicit F1 by feature set (mean of 5 seeds, bar = 1 std)", loc="left",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", help="elliptic_txs_features.csv (default: searched under data/)")
    ap.add_argument("--graph-only", action="store_true", help="skip the Elliptic feature sets")
    ap.add_argument("--triads", default=os.path.join(REPO, "data", "processed",
                                                    "elliptic_triad_features.csv"))
    ap.add_argument("--phase7", default=os.path.join(REPO, "data", "processed",
                                                    "elliptic_phase7_features.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "results"))
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds (default 5)")
    ap.add_argument("--sets", nargs="+", help="run only these feature sets (bases are added)")
    args = ap.parse_args()
    SEEDS[:] = list(range(args.seeds))

    for p, hint in [(args.triads, "build_triad_features.py"), (args.phase7, "build_phase7_features.py")]:
        if not os.path.exists(p):
            sys.exit(f"missing {p} - run scripts/{hint} first")
    features_path = None
    if not args.graph_only:
        features_path = args.features or find_file("elliptic_txs_features.csv")
        if not features_path:
            sys.exit("elliptic_txs_features.csv not found under data/ - pass --features, or use --graph-only")
    os.makedirs(args.out, exist_ok=True)

    df, groups = load(features_path, args.triads, args.phase7)
    sets = dict(GRAPH_SETS)
    if features_path:
        sets.update(FULL_SETS)
    if args.sets:
        bad = [x for x in args.sets if x not in sets]
        if bad:
            sys.exit(f"unknown set(s) {bad}; choose from {list(sets)}")
        keep = set(args.sets) | {sets[x][1] for x in args.sets if sets[x][1]}
        sets = {k: v for k, v in sets.items() if k in keep}
    train = df[df.time_step.isin(TRAIN_STEPS)]
    test = df[df.time_step.isin(TEST_STEPS)]
    y_tr, y_te = train.label.values, test.label.values
    early = test.time_step.values < SHUTDOWN_STEP
    print(f"train {len(train):,} (illicit {int(y_tr.sum()):,})   test {len(test):,} "
          f"(illicit {int(y_te.sum()):,})")
    print("groups: " + ", ".join(f"{g} {len(c)}" for g, c in groups.items()) + "\n")

    kinds = ["RF"] + (["XGB"] if XGBClassifier is not None else [])
    rows, f1_by = [], {}
    importance_rows = []
    rng = np.random.default_rng(0)
    for kind in kinds:
        for name, (gs, base) in sets.items():
            cols = [c for g in gs for c in groups[g]]
            t0 = time.perf_counter()
            res = {k: [] for k in ("p", "r", "f1", "early", "late")}
            for seed in SEEDS:
                model = make_model(kind, seed, len(cols))
                Xtr, Xte = train[cols].values, test[cols].values
                model.fit(Xtr, y_tr)
                pred = model.predict(Xte)
                res["p"].append(precision_score(y_te, pred, zero_division=0))
                res["r"].append(recall_score(y_te, pred, zero_division=0))
                res["f1"].append(f1_score(y_te, pred, zero_division=0))
                res["early"].append(f1_score(y_te[early], pred[early], zero_division=0))
                res["late"].append(f1_score(y_te[~early], pred[~early], zero_division=0))
                if kind == "RF" and name in ("GRAPH", "AF+GRAPH"):
                    idx = {g: [cols.index(c) for c in groups[g]] for g in gs}
                    base_f1, imp = group_importance(model, Xte, y_te, idx, rng)
                    for g, (m, s) in imp.items():
                        importance_rows.append({"features": name, "seed": seed, "group": g,
                                                "f1_drop": m})
            f1_by[(kind, name)] = np.array(res["f1"])
            row = {"model": kind, "features": name, "n_features": len(cols)}
            for k, lab in [("p", "precision"), ("r", "recall"), ("f1", "f1"),
                           ("early", "f1_steps_35_42"), ("late", "f1_steps_43_49")]:
                row[f"{lab}_mean"] = float(np.mean(res[k]))
                row[f"{lab}_std"] = float(np.std(res[k]))
            rows.append(row)
            print(f"{kind:<4} {name:<9} ({len(cols):>3} feat)  P {row['precision_mean']:.3f}  "
                  f"R {row['recall_mean']:.3f}  F1 {row['f1_mean']:.3f} +- {row['f1_std']:.3f}  "
                  f"[35-42 {row['f1_steps_35_42_mean']:.3f} | 43-49 {row['f1_steps_43_49_mean']:.3f}]"
                  f"  {time.perf_counter() - t0:.1f} s")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(args.out, "phase7_metrics.csv"), index=False, float_format="%.4f")

    gains = []
    for kind in kinds:
        for name, (gs, base) in sets.items():
            if base is None:
                continue
            d = f1_by[(kind, name)] - f1_by[(kind, base)]
            real = len(d) >= 3 and abs(d.mean()) > max(2 * d.std(), 0.005)   # needs >= 3 seeds
            gains.append({"model": kind, "features": name, "base": base,
                          "gain_mean": float(d.mean()), "gain_std": float(d.std()),
                          "real": bool(real)})
    gains = pd.DataFrame(gains)
    gains.to_csv(os.path.join(args.out, "phase7_gains.csv"), index=False, float_format="%.4f")
    print("\nGain in illicit F1 over the base set (same seeds):")
    for _, g in gains.iterrows():
        print(f"  {g.model:<4} {g.features:<9} vs {g.base:<4} {g.gain_mean:+.3f} +- {g.gain_std:.3f}"
              f"  {'REAL' if g.real else 'noise'}")

    if importance_rows:
        imp = (pd.DataFrame(importance_rows).groupby(["features", "group"]).f1_drop
               .agg(["mean", "std"]).reset_index().sort_values(["features", "mean"],
                                                               ascending=[True, False]))
        imp.to_csv(os.path.join(args.out, "phase7_group_importance.csv"), index=False,
                   float_format="%.4f")
        print("\nRandom Forest: drop in illicit F1 when a whole group is shuffled")
        for fs, d in imp.groupby("features", sort=False):
            print(f"  {fs}:  " + "   ".join(f"{r.group} {r['mean']:.3f}" for _, r in d.iterrows()))

    plot(metrics, os.path.join(args.out, "phase7_f1.png"))
    print(f"\nwrote {args.out}/phase7_metrics.csv, phase7_gains.csv, phase7_group_importance.csv")


if __name__ == "__main__":
    main()
