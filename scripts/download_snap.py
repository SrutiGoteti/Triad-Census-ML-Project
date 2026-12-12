"""Phase 6: download directed SNAP graphs for the scaling runs.

Run from the repo root (Windows or WSL):
    python3 scripts/download_snap.py                 # small + medium sets
    python3 scripts/download_snap.py --set all       # also the large graphs
    python3 scripts/download_snap.py --only wiki-Talk

Files go to data/snap/<name>.txt (decompressed; '#' comment lines are kept,
the C++ loader skips them). data/ is git-ignored, so nothing large is
committed. Already downloaded files are skipped.
"""
import argparse
import gzip
import os
import shutil
import sys
import urllib.request

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(REPO, "data", "snap")
BASE = "https://snap.stanford.edu/data/"

# name: (file on SNAP, set, approx nodes, approx arcs, note)
GRAPHS = {
    "wiki-Vote":        ("wiki-Vote.txt.gz",                "small",  7_115,     103_689, "Wikipedia adminship votes"),
    "soc-Epinions1":    ("soc-Epinions1.txt.gz",            "small",  75_879,    508_837, "who-trusts-whom"),
    "soc-Slashdot0902": ("soc-Slashdot0902.txt.gz",         "small",  82_168,    948_464, "friend/foe links"),
    "web-Google":       ("web-Google.txt.gz",               "medium", 875_713, 5_105_039, "web graph"),
    "wiki-Talk":        ("wiki-Talk.txt.gz",                "medium", 2_394_385, 5_021_410, "hub of degree ~100k: load-balance stress test"),
    "soc-Pokec":        ("soc-pokec-relationships.txt.gz",  "large",  1_632_803, 30_622_564, "social network"),
    "soc-LiveJournal1": ("soc-LiveJournal1.txt.gz",         "large",  4_847_571, 68_993_773, "social network, ~1 GB unpacked"),
}
SETS = {"small": ["small"], "medium": ["small", "medium"], "all": ["small", "medium", "large"]}


def download(name):
    fname = GRAPHS[name][0]
    txt = os.path.join(OUT, name + ".txt")
    if os.path.exists(txt) and os.path.getsize(txt) > 0:
        print(f"  {name}: already there")
        return txt
    gz = os.path.join(OUT, fname)
    url = BASE + fname
    print(f"  {name}: downloading {url}")
    with urllib.request.urlopen(url) as r, open(gz, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    with gzip.open(gz, "rb") as fi, open(txt + ".part", "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    os.replace(txt + ".part", txt)
    os.remove(gz)
    print(f"  {name}: {os.path.getsize(txt) / 1e6:.1f} MB")
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="medium")
    ap.add_argument("--only", nargs="*", help="graph names (overrides --set)")
    args = ap.parse_args()
    names = args.only or [k for k, v in GRAPHS.items() if v[1] in SETS[args.set]]
    bad = [x for x in names if x not in GRAPHS]
    if bad:
        sys.exit(f"unknown graph(s): {bad}; choose from {list(GRAPHS)}")
    os.makedirs(OUT, exist_ok=True)
    for x in names:
        download(x)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
