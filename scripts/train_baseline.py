"""Phase 4: baseline classifiers on Elliptic with the standard time split.

Train on time steps 1-34, test on 35-49, labelled transactions only
(illicit = 1, licit = 0), as in Weber et al. (2019).

Feature sets
  LF       93 local transaction features (time step left out: with a time
           split it carries no usable signal and only invites leakage)
  AF       LF + 72 aggregated neighbourhood features (165)
  TRI      triad features from Phase 2, all-zero columns dropped (20 on Elliptic)
  LF+TRI, AF+TRI

Models
  Random Forest  50 trees, max_features 50 (Weber et al. setting)
  XGBoost        300 trees, depth 6, learning rate 0.1 (if installed)
Each model is trained with 5 seeds; metrics are mean +- std over seeds.

Run from the repo root (Windows or WSL):
    python scripts/train_baseline.py
Needs pandas, scikit-learn, matplotlib; xgboost optional
(pip install pandas scikit-learn matplotlib xgboost).

Writes
    results/phase4_metrics.csv            one row per model x feature set
    results/phase4_f1_by_timestep.csv     illicit F1 for each test time step
    results/phase4_feature_importance.csv RF importances for AF+TRI
    results/phase4_f1_by_timestep.png     chart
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
SHUTDOWN_STEP = 43          # dark-market shutdown: models degrade from here
SEEDS = [0, 1, 2, 3, 4]

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def find_file(name):
    for root, _, files in os.walk(os.path.join(REPO, "data")):
        if name in files:
            return os.path.join(root, name)
    return None


def load(features_path, triad_path):
    raw = pd.read_csv(features_path, header=None)
    if raw.shape[1] != 167:
        sys.exit(f"expected 167 columns in {features_path}, found {raw.shape[1]}")
    local = [f"local_{i}" for i in range(1, 94)]
    agg = [f"agg_{i}" for i in range(1, 73)]
    raw.columns = ["txId", "time_step"] + local + agg

    tri = pd.read_csv(triad_path)
    tri_cols = [c for c in tri.columns if c.startswith(("t_", "r_"))]
    nonzero = [c for c in tri_cols if tri[c].ne(0).any()]

    df = raw.merge(tri[["txId", "time_step", "label"] + nonzero], on="txId",
                   suffixes=("", "_tri"), validate="one_to_one")
    if len(df) != len(raw) or len(df) != len(tri):
        sys.exit(f"join mismatch: features {len(raw)}, triads {len(tri)}, joined {len(df)}")
    if not (df["time_step"] == df["time_step_tri"]).all():
        sys.exit("time steps differ between the two files")

    df = df[df["label"].isin([0, 1])].copy()
    n_ill, n_lic = int((df.label == 1).sum()), int((df.label == 0).sum())
    print(f"labelled transactions: {len(df):,} (illicit {n_ill:,}, licit {n_lic:,})")
    if n_ill > n_lic:
        sys.exit("label 1 is the majority class - check the label coding (expected 1 = illicit)")
    sets = {
        "LF": local,
        "AF": local + agg,
        "TRI": nonzero,
        "LF+TRI": local + nonzero,
        "AF+TRI": local + agg + nonzero,
    }
    return df, sets, nonzero


def make_model(kind, seed, n_features):
    if kind == "RF":
        return RandomForestClassifier(n_estimators=50, max_features=min(50, n_features),
                                      n_jobs=-1, random_state=seed)
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                         eval_metric="logloss", n_jobs=-1, random_state=seed)


def plot(per_step, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipped the chart")
        return
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})
    models = [m for m in ["RF", "XGB"] if m in set(per_step["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4.6),
                             sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for fs, color in [("AF", ORANGE), ("AF+TRI", BLUE)]:
            d = per_step[(per_step.model == m) & (per_step.features == fs)].sort_values("time_step")
            mean_f1 = d["f1"].mean()
            ax.plot(d.time_step, d.f1, color=color, lw=2, marker="o", ms=5,
                    markeredgecolor="white", markeredgewidth=1.2,
                    label=f"{fs}  (mean {mean_f1:.3f})", zorder=3)
        ax.axvline(SHUTDOWN_STEP - 0.5, color="#b3b3b3", lw=1, zorder=1)
        ax.text(SHUTDOWN_STEP - 0.3, 1.03, "dark market shutdown", color=INK2, fontsize=8,
                va="top")
        ax.set_title("Random Forest" if m == "RF" else "XGBoost", loc="left", fontsize=11,
                     pad=30)
        ax.set_xlabel("test time step")
        ax.set_xticks(list(TEST_STEPS)[::2])
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        ax.legend(frameon=False, loc="lower left", fontsize=9, labelcolor=INK, ncol=2,
                  bbox_to_anchor=(-0.02, 1.0), handlelength=1.6, columnspacing=1.2)
    axes[0][0].set_ylabel("illicit F1")
    fig.suptitle("Illicit-class F1 per test time step, with and without triad features",
                 x=0.06, ha="left", fontsize=12, y=0.99)
    fig.text(0.06, 0.915, f"Elliptic, train steps 1-34, test 35-49  ·  mean of {len(SEEDS)} seeds",
             ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", help="elliptic_txs_features.csv (default: searched under data/)")
    ap.add_argument("--triads", default=os.path.join(REPO, "data", "processed",
                                                    "elliptic_triad_features.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "results"))
    args = ap.parse_args()

    features_path = args.features or find_file("elliptic_txs_features.csv")
    if not features_path or not os.path.exists(features_path):
        sys.exit("elliptic_txs_features.csv not found under data/ - pass --features <path>")
    if not os.path.exists(args.triads):
        sys.exit(f"missing {args.triads} - run scripts/build_triad_features.py first")
    os.makedirs(args.out, exist_ok=True)
    print(f"features: {features_path}\ntriads:   {args.triads}")

    df, sets, tri_cols = load(features_path, args.triads)
    train = df[df.time_step.isin(TRAIN_STEPS)]
    test = df[df.time_step.isin(TEST_STEPS)]
    print(f"train {len(train):,} (illicit {int(train.label.sum()):,})   "
          f"test {len(test):,} (illicit {int(test.label.sum()):,})")
    print(f"triad features used ({len(tri_cols)}): {', '.join(tri_cols)}\n")

    kinds = ["RF"] + (["XGB"] if XGBClassifier is not None else [])
    if XGBClassifier is None:
        print("xgboost not installed - running Random Forest only (pip install xgboost)\n")

    rows, step_rows, importances = [], [], []
    y_tr, y_te = train.label.values, test.label.values
    early = test.time_step.values < SHUTDOWN_STEP
    for kind in kinds:
        for fs, cols in sets.items():
            t0 = time.perf_counter()
            res = {"p": [], "r": [], "f1": [], "f1_early": [], "f1_late": [], "micro": []}
            step_f1 = {s: [] for s in TEST_STEPS}
            for seed in SEEDS:
                model = make_model(kind, seed, len(cols))
                model.fit(train[cols].values, y_tr)
                pred = model.predict(test[cols].values)
                res["p"].append(precision_score(y_te, pred, zero_division=0))
                res["r"].append(recall_score(y_te, pred, zero_division=0))
                res["f1"].append(f1_score(y_te, pred, zero_division=0))
                res["f1_early"].append(f1_score(y_te[early], pred[early], zero_division=0))
                res["f1_late"].append(f1_score(y_te[~early], pred[~early], zero_division=0))
                res["micro"].append(f1_score(y_te, pred, average="micro"))
                for s in TEST_STEPS:
                    m = test.time_step.values == s
                    step_f1[s].append(f1_score(y_te[m], pred[m], zero_division=0))
                if kind == "RF" and fs == "AF+TRI":
                    importances.append(model.feature_importances_)
            row = {"model": kind, "features": fs, "n_features": len(cols)}
            for k, name in [("p", "precision"), ("r", "recall"), ("f1", "f1"),
                            ("f1_early", "f1_steps_35_42"), ("f1_late", "f1_steps_43_49"),
                            ("micro", "micro_f1")]:
                row[f"{name}_mean"] = float(np.mean(res[k]))
                row[f"{name}_std"] = float(np.std(res[k]))
            rows.append(row)
            for s in TEST_STEPS:
                step_rows.append({"model": kind, "features": fs, "time_step": s,
                                  "f1": float(np.mean(step_f1[s])),
                                  "n_illicit": int(test.label.values[test.time_step.values == s].sum())})
            print(f"{kind:<4} {fs:<7} ({len(cols):>3} feat)  P {row['precision_mean']:.3f}  "
                  f"R {row['recall_mean']:.3f}  F1 {row['f1_mean']:.3f} +- {row['f1_std']:.3f}  "
                  f"[35-42 {row['f1_steps_35_42_mean']:.3f} | 43-49 {row['f1_steps_43_49_mean']:.3f}]"
                  f"  {time.perf_counter() - t0:.1f} s")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(args.out, "phase4_metrics.csv"), index=False, float_format="%.4f")
    per_step = pd.DataFrame(step_rows)
    per_step.to_csv(os.path.join(args.out, "phase4_f1_by_timestep.csv"), index=False,
                    float_format="%.4f")

    imp = pd.DataFrame({"feature": sets["AF+TRI"], "importance": np.mean(importances, axis=0)})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    imp["rank"] = imp.index + 1
    imp["is_triad"] = imp.feature.isin(tri_cols)
    imp.to_csv(os.path.join(args.out, "phase4_feature_importance.csv"), index=False,
               float_format="%.5f")

    print("\nRandom Forest, AF+TRI: top 15 features by importance")
    for _, r in imp.head(15).iterrows():
        print(f"  {int(r['rank']):>3}. {r.feature:<22} {r.importance:.4f}{'   <- triad' if r.is_triad else ''}")
    tri_imp = imp[imp.is_triad]
    print(f"triad features: best rank {int(tri_imp['rank'].min())} of {len(imp)}, "
          f"total importance {tri_imp.importance.sum():.3f}")

    print("\nIllicit F1 (mean over seeds):")
    print(metrics.pivot(index="features", columns="model", values="f1_mean")
          .reindex(list(sets)).to_string(float_format=lambda v: f"{v:.3f}"))
    plot(per_step, os.path.join(args.out, "phase4_f1_by_timestep.png"))
    print(f"\nwrote {args.out}/phase4_metrics.csv, phase4_f1_by_timestep.csv, "
          f"phase4_feature_importance.csv")


if __name__ == "__main__":
    main()
