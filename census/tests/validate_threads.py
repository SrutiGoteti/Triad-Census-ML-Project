"""Check that the OpenMP version gives identical results for every thread
count, work split and per-node accumulation mode (global census AND
per-node counts).

Run from the census/ folder after building:
    python3 tests/validate_threads.py
    python3 tests/validate_threads.py --elliptic

The 1-thread static run is the reference. Edge-mode chunk counts from 1 to
256 per thread move the chunk boundaries into the middle of hub
neighbour lists, which is the case most likely to drop or repeat a pair. Every other run must produce a
byte-identical census and per-node CSV. Thread counts above the number of
cores are included on purpose: oversubscription shakes out race conditions.
"""
import argparse
import filecmp
import os
import random
import subprocess
import sys
import tempfile

THREADS = [1, 2, 3, 4, 8, 16]
SCHEDULES = ["static", "dynamic,1", "dynamic,1024", "guided",
             "edge,1", "edge,3", "edge,16", "edge,256", "auto"]
ACCUMS = ["atomic", "private"]


def run(binary, edges, nodes, threads, schedule, out_csv, accum="auto"):
    cmd = [binary, edges, "--quiet", "--threads", str(threads), "--schedule", schedule,
           "--per-node", out_csv, "--accum", accum]
    if nodes:
        cmd += ["--nodes", nodes]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return r.stdout


def check_graph(binary, tmp, label, edges, nodes):
    ref_csv = os.path.join(tmp, "ref.csv")
    ref_census = run(binary, edges, nodes, 1, "static", ref_csv, "atomic")
    ok = True
    for t in THREADS:
        for s in SCHEDULES:
          for acc in ACCUMS:
            if t == 1 and s == "static" and acc == "atomic":
                continue
            out_csv = os.path.join(tmp, "run.csv")
            census = run(binary, edges, nodes, t, s, out_csv, acc)
            if census != ref_census:
                print(f"  FAIL {label}: global census differs (threads {t}, {s}, {acc})")
                ok = False
            if not filecmp.cmp(ref_csv, out_csv, shallow=False):
                print(f"  FAIL {label}: per-node counts differ (threads {t}, {s}, {acc})")
                ok = False
    return ok


def random_graph(path, n, m, recip, hubs, rng):
    weights = [1.0 / (i + 1) ** 0.9 for i in range(n)] if hubs else None
    with open(path, "w") as f:
        for _ in range(m):
            a, b = rng.choices(range(n), weights=weights, k=2)
            f.write(f"{a} {b}\n")
            if rng.random() < recip:
                f.write(f"{b} {a}\n")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    default_bin = os.path.join(here, "..", "build",
                               "triad_census.exe" if os.name == "nt" else "triad_census")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=default_bin)
    ap.add_argument("--elliptic", action="store_true")
    ap.add_argument("--edges", default=os.path.join(repo, "data", "processed", "elliptic_edges.txt"))
    ap.add_argument("--nodes", default=os.path.join(repo, "data", "processed", "elliptic_nodes.csv"))
    args = ap.parse_args()
    binary = os.path.abspath(args.bin)
    if not os.path.exists(binary):
        sys.exit(f"binary not found: {binary}")

    combos = len(THREADS) * len(SCHEDULES) * len(ACCUMS)
    print(f"[1] random graphs: {combos} thread/schedule/accum combinations each")
    rng = random.Random(11)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for i, (n, m, recip, hubs) in enumerate([(500, 3000, 0.3, False),
                                                 (5000, 20000, 0.1, True),
                                                 (20000, 60000, 0.05, True),
                                                 (3000, 40000, 0.2, True),  # dense hubs
                                                 (2, 1, 0.0, False)]):        # tiny edge case
            path = os.path.join(tmp, f"g{i}.txt")
            random_graph(path, n, m, recip, hubs, rng)
            ok &= check_graph(binary, tmp, f"graph {i} (n={n}, m={m})", path, None)
        print("    ok" if ok else "    FAILED")
        if args.elliptic:
            print(f"[2] Elliptic: {combos} thread/schedule/accum combinations")
            e_ok = check_graph(binary, tmp, "elliptic", args.edges,
                               args.nodes if os.path.exists(args.nodes) else None)
            print("    ok" if e_ok else "    FAILED")
            ok &= e_ok
    if ok:
        print("\nALL CHECKS PASSED: identical results for every thread count, schedule and accum mode")
        return 0
    print("\nSOME CHECKS FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
