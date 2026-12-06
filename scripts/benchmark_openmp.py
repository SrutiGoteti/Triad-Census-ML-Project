"""Phase 3: OpenMP speedup benchmark and chart.

Times the global census and the per-node counts for several thread counts
and two loop schedules (static vs dynamic,1024).

Run from the repo root (WSL Ubuntu, after `make` in census/):
    python3 scripts/benchmark_openmp.py
    python3 scripts/benchmark_openmp.py --repeats 15 --threads 1 2 4 8

Writes:
    results/openmp_benchmark.csv   one row per (threads, schedule)
    results/openmp_speedup.png     speedup chart (needs matplotlib:
                                   sudo apt install python3-matplotlib)
Speedup = time with 1 thread and static schedule / time with p threads,
using the median of the repeats. Loading the file is not timed.
"""
import argparse
import csv
import os
import platform
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCHEDULES = ["static", "dynamic,1024"]

# Reference palette (dataviz skill): categorical slots 1-2, inks, gridline gray.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, IDEAL = "#191919", "#666666", "#e6e6e6", "#b3b3b3"


def default_threads():
    cores = os.cpu_count() or 1
    t, out = 1, []
    while t < cores:
        out.append(t)
        t *= 2
    out.append(cores)
    return out


def run_bench(binary, edges, nodes, threads, schedule, repeats):
    cmd = [binary, edges, "--threads", str(threads), "--schedule", schedule,
           "--bench", str(repeats)]
    if nodes:
        cmd += ["--nodes", nodes]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("C++ failed:\n" + r.stderr)
    line = next(l for l in r.stdout.splitlines() if l.startswith("BENCH"))
    return dict(kv.split("=", 1) for kv in line.split()[1:])


def plot(rows, path, title_note, graph_name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipped the chart "
              "(sudo apt install python3-matplotlib, then re-run)")
        return

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    threads = sorted({int(r["threads"]) for r in rows})

    tmax = max(threads)
    colors = {"dynamic,1024": BLUE, "static": ORANGE}
    labels = {"dynamic,1024": "dynamic", "static": "static"}

    for ax, (key, name) in zip(axes, [("census", "Global triad census"),
                                     ("pernode", "Per-node triad counts")]):
        ymax = max(4.0, 1.5 * max(float(r[f"{k}_speedup"]) for r in rows
                                      for k in ("census", "pernode")))
        ix = min(tmax, ymax * 0.72)
        ax.plot([1, ix], [1, ix], color=IDEAL, lw=1, zorder=1)   # ideal: speedup = threads
        ax.text(ix, ix, " ideal", color=INK2, va="center", ha="left", fontsize=9)
        for sched in ["dynamic,1024", "static"]:
            pts = sorted((int(r["threads"]), float(r[f"{key}_speedup"]))
                         for r in rows if r["schedule"] == sched)
            xs, ys = zip(*pts)
            px, py = max(pts, key=lambda p: p[1])
            ax.plot(xs, ys, color=colors[sched], lw=2, marker="o", ms=6,
                    markeredgecolor="white", markeredgewidth=1.5,
                    solid_capstyle="round", solid_joinstyle="round",
                    label=f"{labels[sched]}  (peak {py:.2f}x at {px} threads)", zorder=3)
        ax.legend(frameon=False, loc="upper right", labelcolor=INK, fontsize=9)
        ax.set_title(name, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("threads")
        ax.set_xscale("log", base=2)
        ax.set_xticks(threads)
        ax.set_xticklabels([str(t) for t in threads])
        ax.set_xlim(0.85, tmax * 1.15)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("speedup vs 1 thread")
    fig.suptitle(f"OpenMP speedup on {graph_name}", x=0.06, ha="left", fontsize=13,
                 color=INK, y=0.99)
    fig.text(0.06, 0.915, title_note, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"wrote {path}")


def main():
    exe = "triad_census.exe" if os.name == "nt" else "triad_census"
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(REPO, "census", "build", exe))
    ap.add_argument("--edges", default=os.path.join(REPO, "data", "processed", "elliptic_edges.txt"))
    ap.add_argument("--nodes", default=os.path.join(REPO, "data", "processed", "elliptic_nodes.csv"))
    ap.add_argument("--threads", type=int, nargs="+", default=default_threads())
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the chart from an existing --out-csv without re-running")
    ap.add_argument("--name", help="graph name for the chart title (default: from the file name)")
    ap.add_argument("--out-csv", default=os.path.join(REPO, "results", "openmp_benchmark.csv"))
    ap.add_argument("--out-png", default=os.path.join(REPO, "results", "openmp_speedup.png"))
    args = ap.parse_args()
    name = args.name or os.path.basename(args.edges).split("_")[0].split(".")[0].capitalize()
    if args.plot_only:
        with open(args.out_csv) as f:
            rows = list(csv.DictReader(f))
        note = (f"{os.path.basename(args.out_csv)}  ·  {os.cpu_count()} logical cores, "
                f"{platform.system()}  ·  baseline: 1 thread, static")
        plot(rows, args.out_png, note, name)
        return
    for p in (args.bin, args.edges):
        if not os.path.exists(p):
            sys.exit(f"missing: {p}")
    nodes = args.nodes if os.path.exists(args.nodes) else None
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    threads = sorted(set(args.threads) | {1})

    rows = []
    for sched in SCHEDULES:
        for t in threads:
            b = run_bench(args.bin, args.edges, nodes, t, sched, args.repeats)
            rows.append({"threads": t, "schedule": sched,
                         "census_median_s": float(b["census_median"]),
                         "census_min_s": float(b["census_min"]),
                         "pernode_median_s": float(b["pernode_median"]),
                         "pernode_min_s": float(b["pernode_min"])})
            print(f"threads {t:>3}  {sched:<13} census {float(b['census_median']):.4f} s"
                  f"   per-node {float(b['pernode_median']):.4f} s")
            nodes_n, arcs_n = b["nodes"], b["arcs"]

    base = next(r for r in rows if r["threads"] == 1 and r["schedule"] == "static")
    for r in rows:
        r["census_speedup"] = base["census_median_s"] / r["census_median_s"]
        r["pernode_speedup"] = base["pernode_median_s"] / r["pernode_median_s"]

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\nwrote {args.out_csv}")

    print(f"\n{'threads':>7} {'schedule':<13} {'census x':>9} {'per-node x':>11}")
    for r in rows:
        print(f"{r['threads']:>7} {r['schedule']:<13} {r['census_speedup']:9.2f} {r['pernode_speedup']:11.2f}")

    note = (f"{int(nodes_n):,} nodes, {int(arcs_n):,} arcs  ·  median of {args.repeats} runs  ·  "
            f"{os.cpu_count()} logical cores, {platform.system()}  ·  baseline: 1 thread, static")
    plot(rows, args.out_png, note, name)


if __name__ == "__main__":
    main()
