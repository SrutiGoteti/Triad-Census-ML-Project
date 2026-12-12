"""Phase 6: strong-scaling runs on Elliptic and SNAP graphs.

Compares the Phase 3 parallel version with the Phase 6 one on every graph:
    phase3 : --schedule dynamic,1024 --accum atomic   (OpenMP loop over nodes)
    phase6 : --schedule auto         --accum auto     (edge chunks when there is
                                                       per-thread tables)
Speedup = median time of phase3 with 1 thread / median time with p threads,
so both curves share one baseline per graph. Loading the file is not timed.

Run from the repo root (WSL Ubuntu, laptop plugged in, heavy apps closed):
    python3 scripts/download_snap.py
    cd census && make && cd ..
    python3 scripts/benchmark_scaling.py
    python3 scripts/benchmark_scaling.py --graphs web-Google wiki-Talk --threads 1 2 4 8 16 22
    python3 scripts/benchmark_scaling.py --plot-only

Writes:
    results/phase6_scaling.csv   one row per (graph, version, threads)
    results/phase6_speedup.png   speedup curves, one panel per graph
"""
import argparse
import csv
import math
import os
import platform
import shutil
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
VERSIONS = {
    "phase3": ["--schedule", "dynamic,1024", "--accum", "atomic"],
    "phase6": ["--schedule", "auto", "--accum", "auto"],
}
DEFAULT_GRAPHS = ["elliptic", "wiki-Vote", "soc-Epinions1", "soc-Slashdot0902",
                  "web-Google", "wiki-Talk", "soc-Pokec", "soc-LiveJournal1"]

# dataviz reference palette: categorical slots 1-2, inks, gridline gray
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, IDEAL = "#191919", "#666666", "#e6e6e6", "#b3b3b3"


def graph_paths(name):
    if name == "elliptic":
        e = os.path.join(REPO, "data", "processed", "elliptic_edges.txt")
        n = os.path.join(REPO, "data", "processed", "elliptic_nodes.csv")
        return e, (n if os.path.exists(n) else None)
    return os.path.join(REPO, "data", "snap", name + ".txt"), None


def default_threads():
    cores = os.cpu_count() or 1
    t, out = 1, []
    while t < cores:
        out.append(t)
        t *= 2
    return out + [cores]


def run_bench(binary, edges, nodes, threads, version, repeats, timeout, cpu=None):
    cmd = [binary, edges, "--threads", str(threads), "--bench", str(repeats)] + VERSIONS[version]
    if cpu is not None:                      # pin the single thread to one logical CPU
        cmd = ["taskset", "-c", str(cpu)] + cmd
    if nodes:
        cmd += ["--nodes", nodes]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    if r.returncode != 0:
        sys.exit("C++ failed:\n" + r.stderr)
    line = next(l for l in r.stdout.splitlines() if l.startswith("BENCH"))
    return dict(kv.split("=", 1) for kv in line.split()[1:])


def fastest_cpu(binary, edges, nodes, version, timeout):
    """Laptops with performance and efficiency cores (like K's) run a single
    thread on whichever core the OS picks, so 1-thread times can be 3x apart.
    Try one quick run pinned to each logical CPU and return the fastest one."""
    if not shutil.which("taskset"):
        return None
    best, best_cpu = None, None
    for cpu in range(os.cpu_count() or 1):
        b = run_bench(binary, edges, nodes, 1, version, 1, timeout, cpu)
        if b is None:
            continue
        t = float(b["census_median"]) + float(b["pernode_median"])
        if best is None or t < best:
            best, best_cpu = t, cpu
    return best_cpu


def plot(rows, path, note):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipped the chart")
        return
    graphs = list(dict.fromkeys(r["graph"] for r in rows))
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})
    ncol = min(4, len(graphs))
    nrow_g = math.ceil(len(graphs) / ncol)
    fig, axes = plt.subplots(2 * nrow_g, ncol, figsize=(3.3 * ncol, 2.9 * 2 * nrow_g),
                             squeeze=False)
    colors = {"phase6": BLUE, "phase3": ORANGE}
    labels = {"phase6": "Phase 6 (auto: edge chunks)", "phase3": "Phase 3 (dynamic nodes)"}
    for gi, g in enumerate(graphs):
        grows = [r for r in rows if r["graph"] == g]
        threads = sorted({int(r["threads"]) for r in grows})
        tmax = max(threads)
        for mi, (key, mname) in enumerate([("census", "census"), ("pernode", "per-node")]):
            ax = axes[(gi // ncol) * 2 + mi][gi % ncol]
            vals = [float(r[f"{key}_speedup"]) for r in grows if r[f"{key}_speedup"]]
            ymax = max(4.0, 1.25 * max(vals)) if vals else 4.0
            ix = min(tmax, ymax * 0.8)
            ax.plot([1, ix], [1, ix], color=IDEAL, lw=1, zorder=1)
            for ver in ("phase3", "phase6"):
                pts = sorted((int(r["threads"]), float(r[f"{key}_speedup"]))
                             for r in grows if r["version"] == ver and r[f"{key}_speedup"])
                if not pts:
                    continue
                xs, ys = zip(*pts)
                px, py = max(pts, key=lambda p: p[1])
                ax.plot(xs, ys, color=colors[ver], lw=2, marker="o", ms=4.5,
                        markeredgecolor="white", markeredgewidth=1.2, zorder=3,
                        label=labels[ver] if gi == 0 and mi == 0 else None)
                ax.annotate(f"{py:.1f}x", (px, py), textcoords="offset points",
                            xytext=(0, 6), ha="center", color=colors[ver], fontsize=8)
            r0 = grows[0]
            title = f"{g} - {mname}"
            if mi == 0:
                title += (f"\n{int(r0['nodes']):,} nodes, {int(r0['arcs']):,} arcs, "
                          f"max deg. {int(r0['max_degree']):,}")
            ax.set_title(title, loc="left", fontsize=8.5, color=INK)
            ax.set_xscale("log", base=2)
            ax.set_xticks(threads)
            ax.set_xticklabels([str(t) for t in threads])
            ax.set_xlim(0.85, tmax * 1.2)
            ax.set_ylim(0, ymax)
            ax.grid(axis="y", color=GRID, lw=1)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)
    for k in range(len(graphs), nrow_g * ncol):     # hide unused panels
        for mi in range(2):
            axes[(k // ncol) * 2 + mi][k % ncol].set_visible(False)
    top = 1 - 0.95 / fig.get_figheight()          # fixed header height in inches
    fig.tight_layout(rect=(0, 0, 1, top))
    H = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / H, "Strong scaling: speedup vs 1 thread", ha="left", va="top",
             fontsize=13, color=INK)
    fig.text(0.01, 1 - 0.40 / H, note, ha="left", va="top", fontsize=8, color=INK2)
    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 1 - 0.58 / H), frameon=False,
               ncol=2, fontsize=8.5)
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"wrote {path}")


def main():
    exe = "triad_census.exe" if os.name == "nt" else "triad_census"
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(REPO, "census", "build", exe))
    ap.add_argument("--graphs", nargs="+", default=DEFAULT_GRAPHS,
                    help="elliptic and/or names in data/snap/ (missing ones are skipped)")
    ap.add_argument("--threads", type=int, nargs="+", default=default_threads())
    ap.add_argument("--repeats", type=int, default=0,
                    help="runs per point (default: 9 for small graphs, 3 for large)")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds per run before skipping")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out-csv", default=os.path.join(REPO, "results", "phase6_scaling.csv"))
    ap.add_argument("--out-png", default=os.path.join(REPO, "results", "phase6_speedup.png"))
    args = ap.parse_args()
    note = (f"{os.cpu_count()} logical cores, {platform.system()}  ·  median of repeats  ·  "
            f"baseline per graph: fastest 1-thread run (pinned to the fastest core)  ·  grey line = ideal")
    if args.plot_only:
        with open(args.out_csv) as f:
            plot(list(csv.DictReader(f)), args.out_png, note)
        return
    if not os.path.exists(args.bin):
        sys.exit(f"missing: {args.bin} (run make in census/)")
    threads = sorted(set(args.threads) | {1})
    rows = []
    for g in args.graphs:
        edges, nodes = graph_paths(g)
        if not os.path.exists(edges):
            print(f"skip {g}: {edges} not found (python3 scripts/download_snap.py)")
            continue
        size_mb = os.path.getsize(edges) / 1e6
        reps = args.repeats or (9 if size_mb < 50 else 3)
        print(f"\n== {g} ({size_mb:.0f} MB, {reps} repeats)")
        grows = []
        for ver in VERSIONS:
            for t in threads:
                cpu = fastest_cpu(args.bin, edges, nodes, ver, args.timeout) if t == 1 else None
                b = run_bench(args.bin, edges, nodes, t, ver, reps, args.timeout, cpu)
                if b is None:
                    print(f"  {ver} {t:>3} threads: timed out, skipped")
                    continue
                row = {"graph": g, "version": ver, "threads": t, "accum": b["accum"],
                       "nodes": b["nodes"], "arcs": b["arcs"], "max_degree": b["max_degree"],
                       "census_median_s": float(b["census_median"]),
                       "pernode_median_s": float(b["pernode_median"])}
                grows.append(row)
                row["cpu"] = "" if cpu is None else cpu
                print(f"  {ver} {t:>3} threads: census {row['census_median_s']:9.4f} s   "
                      f"per-node {row['pernode_median_s']:9.4f} s  ({b['accum']})"
                      + (f"  [pinned to CPU {cpu}]" if cpu is not None else ""))
        # Baseline: the faster of the two 1-thread runs (same algorithm on one core).
        ones = [r for r in grows if r["threads"] == 1]
        for k in ("census", "pernode"):
            base = min((r[f"{k}_median_s"] for r in ones), default=None)
            for r in grows:
                r[f"{k}_speedup"] = (base / r[f"{k}_median_s"]) if base else ""
        rows += grows
        # Save after every graph so a long run can be interrupted safely.
        os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    if not rows:
        sys.exit("no graphs found")
    print(f"\nwrote {args.out_csv}\n")
    print(f"{'graph':<18}{'version':<8}{'best census':>14}{'best per-node':>16}")
    for g in dict.fromkeys(r["graph"] for r in rows):
        for ver in VERSIONS:
            rr = [r for r in rows if r["graph"] == g and r["version"] == ver and r["census_speedup"] != ""]
            if rr:
                bc = max(rr, key=lambda r: r["census_speedup"])
                bp = max(rr, key=lambda r: r["pernode_speedup"])
                print(f"{g:<18}{ver:<8}{bc['census_speedup']:>8.2f}x @{bc['threads']:<3}"
                      f"{bp['pernode_speedup']:>9.2f}x @{bp['threads']}")
    # Phase 6 vs Phase 3 at the same thread count (time ratio, >1 = Phase 6 faster).
    print(f"\nPhase 3 time / Phase 6 time at each thread count (>1 means Phase 6 is faster)")
    for k, name in (("census", "census"), ("pernode", "per-node")):
        print(f"\n{name}")
        print(f"{'graph':<18}" + "".join(f"{t:>7}" for t in threads))
        for g in dict.fromkeys(r["graph"] for r in rows):
            line = f"{g:<18}"
            for t in threads:
                a = next((r for r in rows if r["graph"] == g and r["version"] == "phase3" and r["threads"] == t), None)
                b = next((r for r in rows if r["graph"] == g and r["version"] == "phase6" and r["threads"] == t), None)
                line += f"{a[k + '_median_s'] / b[k + '_median_s']:>7.2f}" if a and b else f"{'-':>7}"
            print(line)
    plot(rows, args.out_png, note)


if __name__ == "__main__":
    main()
