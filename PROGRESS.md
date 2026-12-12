# PROGRESS


## Status

| Phase | Goal | Status |
|---|---|---|
| 0 | Repo, environment, Elliptic loaded and converted | Done |
| 1 | C++ global triad census, validated vs NetworkX | Done |
| 2 | Per-node triad profiles + Elliptic feature CSV | Done |
| 3 | First OpenMP version + speedup chart | Done |
| 4 | Baseline RF / XGBoost on Elliptic (time split) | Done |
| 5 | 4-1 review report and slides | Done |
| --- | **50% line (4-1 review)** | |
| 6 | Load-balanced OpenMP, SNAP scaling | Done |
| 7 | ML with triad features, feature importance | Graph-only done; full run (with AF) to do |
| 8 | GNN baseline (GCN / GraphSAGE) | |
| 9 | Neo4j Cypher comparison | |
| 10 | IBM AML HI-Small (~5M transactions) at scale | |
| 11 | Visualizations, final report, paper | |

## Phase 0 - setup

Done:
- Folder structure, README, requirements.txt, .gitignore
- `scripts/prepare_elliptic.py`: loads Elliptic, prints statistics, checks the
  time split, writes `data/processed/elliptic_edges.txt` (for C++) and
  `data/processed/elliptic_nodes.csv` (ids, time step, label)

To run:
```
pip install -r requirements.txt
python scripts/prepare_elliptic.py
```

Expected numbers (approximately): 203,769 nodes, 234,355 edges,
4,545 illicit, 42,019 licit, 157,205 unknown, 49 time steps.

Results on our machine: (paste the script output here)

## Phase 1 - global triad census

Done:
- `census/src/graph.*`: edge-list loader (headers, comments, comma/space/tab,
  64-bit ids remapped to 0..n-1, self-loops dropped, duplicate arcs merged),
  CSR storage with one sorted neighbour list per node plus direction flags.
  `--nodes` adds isolated nodes from `elliptic_nodes.csv`. A numeric
  `num_nodes num_edges` first line (as `prepare_elliptic.py` writes) is
  detected and skipped; the first real run counted it as an extra edge.
- `census/src/triad_census.*`: Batagelj-Mrvar census, O(m * max_degree).
  Neighbour lists are merged in sorted order (no hash lookups). Type table is
  derived from MAN definitions, not copied from NetworkX.
- `census/tests/validate_census.py`: exact match against `networkx.triadic_census`
  on all 64 three-node arc patterns x 6 labelings, 60 random graphs and a messy
  input file. A planted bug fails the checks immediately.
- Elliptic-sized synthetic graph (203,769 nodes, 234,355 arcs): C++ census
  0.08 s vs NetworkX 148 s, counts identical.

To run:
```
cd census
make                                   # or the CMake commands in census/README.md
python tests/validate_census.py --elliptic
./build/triad_census ../data/processed/elliptic_edges.txt \
    --nodes ../data/processed/elliptic_nodes.csv --out ../results/elliptic_census.csv
```

Results on Elliptic (WSL Ubuntu, g++ 13, `-O2`, single thread):

| Triad | Count |
|---|---|
| 003 | 1,410,074,280,322,426 |
| 012 | 47,749,414,174 |
| 021D | 374,733 |
| 021U | 1,567,480 |
| 021C | 245,408 |
| 030T | 8,623 |
| all other 10 types | 0 |

- 203,769 nodes, 234,355 arcs, 0 mutual pairs, 0 self-loops, 0 duplicates
- Sum = C(n,3) = 1,410,122,031,932,844
- Census 0.029 s vs NetworkX 18.3 s (~630x); 33x including file loading
- Saved to `results/elliptic_census.csv`
- Observations: no reciprocal arcs and no cycles (030C = 0), consistent with
  money flowing forward in time. 021U (fan-in, A->B<-C) is the most common
  connected triad, ~4x 021D (fan-out).
- Build note: Windows has no g++ here, so build and run in WSL Ubuntu
  (`cd /mnt/r/Triad_Census_Project/Triad-Census-ML-Project/census && make`).

## Phase 2 - per-node triad counts

Done:
- `census/src/node_profile.*`: for every node, triads of each of the 16 types
  it belongs to, plus the same split into 36 roles (node's out/in degree inside
  the triad, e.g. `r_021U_out0_in2` = centre of a fan-in). Same Batagelj-Mrvar
  loop as Phase 1; isolated-node cases by inclusion-exclusion; 003 by remainder.
- `triad_census ... --per-node file.csv` writes node_id + 52 columns.
- `scripts/build_triad_features.py`: runs it and joins with `elliptic_nodes.csv`
  -> `data/processed/elliptic_triad_features.csv` (node_id, txId, time_step,
  label + 52 columns); prints all-zero columns and mean counts by label.
- `census/tests/validate_node_profiles.py`: brute force over all triples on
  40 random graphs (all columns, all nodes); on Elliptic: type sums = 3 x global
  census, rows sum to C(n-1,2), types = sum of roles, independent Python count
  on ~30 nodes. A planted bug in the formula fails immediately.
- Elliptic-sized synthetic graph: per-node counts in 0.23 s.

To run (WSL Ubuntu):
```
cd census && make
python3 tests/validate_node_profiles.py --elliptic
cd .. && python3 scripts/build_triad_features.py
```

Results on Elliptic (WSL Ubuntu, single thread):
- All validation checks pass on the real graph (max degree 473).
- Per-node counts 0.20 s (global census 0.055 s); 3.5 s including CSV writing.
- `data/processed/elliptic_triad_features.csv`: 203,769 rows x 52 triad columns.
- 32 columns are 0 for every node (no reciprocal arcs, no cycles), leaving
  20 usable triad features for ML.
- Labels in elliptic_nodes.csv: 1 = illicit (4,545), 0 = licit (42,019),
  -1 = unknown (157,205).

Mean count per node by label:

| Feature | Unknown | Licit | Illicit |
|---|---|---|---|
| t_021D | 2.085 | 18.789 | 1.513 |
| t_021U | 17.589 | 41.584 | 41.825 |
| t_021C | 3.348 | 4.819 | 1.621 |
| t_030T | 0.134 | 0.106 | 0.062 |
| r_021D_out2_in0 (fan-out centre) | 0.950 | 5.357 | 0.067 |
| r_021D_out0_in1 (fan-out receiver) | 1.136 | 13.431 | 1.446 |
| r_021U_out0_in2 (fan-in centre) | 2.219 | 26.175 | 26.133 |
| r_021U_out1_in0 (fan-in sender) | 15.370 | 15.409 | 15.691 |
| r_021C_out1_in1 (chain middle) | 1.041 | 1.890 | 0.507 |
| r_030T_out2_in0 (transitive source) | 0.049 | 0.024 | 0.000 |

Observations: illicit transactions are fan-in centres as often as licit ones,
but almost never fan-out centres (~80x lower), rarely chain intermediaries
(~3.7x lower) and never transitive sources. The 16 type counts alone hide
this (t_021U is equal); the role split reveals it. These are means; check
medians, non-zero rates and feature importance in Phase 7.

## Phase 3 - OpenMP

Done:
- Global census and per-node counts parallelised over the outer node loop
  (`--threads`, `--schedule`). Census: per-thread arrays, summed at the end.
  Per-node: atomic updates for nodes credited by other threads.
- Load imbalance found and explained: node v only pairs with neighbours u > v,
  so a static split gives thread 0 ~3/4 of the work on 2 threads (max ~1.33x;
  measured 1.27x on a 1M-node test graph). `dynamic,1024` (now the default)
  reaches 2.0x on 2 cores. Phase 6 goes further.
- `census/tests/validate_threads.py`: 1-16 threads x 5 schedules give
  byte-identical census and per-node output. Earlier suites still pass.
- `--bench R` mode and `scripts/benchmark_openmp.py`: times census and
  per-node counts for each thread count, static vs dynamic, writes
  `results/openmp_benchmark.csv` and `results/openmp_speedup.png`.

To run (WSL Ubuntu, laptop plugged in, other heavy apps closed):
```
sudo apt install -y python3-matplotlib
cd census && make
python3 tests/validate_threads.py --elliptic
cd .. && python3 scripts/benchmark_openmp.py
```

Results on Elliptic (K's laptop, 22 logical cores, WSL Ubuntu, median of 9):
- Thread check passes on Elliptic: 30 thread/schedule combinations identical.
- 1 thread: census 14.4 ms, per-node counts 78 ms.

| Threads | Census static | Census dynamic | Per-node static | Per-node dynamic |
|---|---|---|---|---|
| 1 | 1.00 | 1.00 | 1.00 | 0.97 |
| 2 | 1.76 | 1.99 | 1.54 | 1.64 |
| 4 | 2.71 | **3.57** | 1.88 | **2.10** |
| 8 | 1.38 | 1.40 | 1.80 | 1.57 |
| 16 | 1.07 | 1.49 | 1.08 | 1.02 |
| 22 | 1.23 | 1.17 | 0.80 | 0.83 |

- Peak 3.57x (census) and 2.10x (per-node) at 4 threads, dynamic schedule.
  Dynamic beats static at 4 threads (3.57x vs 2.71x): load imbalance is real.
- Speedup falls beyond 4 threads because Elliptic is too small: 14 ms of
  work, so thread start-up/sync dominates; the laptop's slower efficiency
  cores also hold back the dynamic schedule at high thread counts.
- Per-node scales less: serial parts (58 MB table setup, one serial pass)
  and atomic updates. Both are Phase 6 targets, with large SNAP graphs.
- Chart: `results/openmp_speedup.png` (redraw without re-running:
  `python3 scripts/benchmark_openmp.py --plot-only`).

## Phase 4 - baseline classifiers

Done:
- `scripts/train_baseline.py`: labelled transactions only (1 = illicit,
  0 = licit), train time steps 1-34, test 35-49 (Weber et al. 2019 split).
  Feature sets: LF (93 local, time step left out), AF (LF + 72 aggregated),
  TRI (non-zero triad columns), LF+TRI, AF+TRI. Random Forest (50 trees,
  max_features 50) and XGBoost (300 trees, depth 6), 5 seeds each.
- Reports illicit precision / recall / F1 (mean +- std), F1 before and after
  the dark-market shutdown (steps 35-42 vs 43-49), micro-F1, F1 per test
  time step, and RF feature importance for AF+TRI (where triads rank).
- Safety checks: exact one-to-one join on txId, time steps must agree
  between files, label coding checked (illicit must be the minority).
- Tested end to end on synthetic data in the Elliptic format.

To run (Windows or WSL, from the repo root):
```
pip install pandas scikit-learn xgboost matplotlib
python scripts/train_baseline.py
```
Finds `elliptic_txs_features.csv` under `data/` (or pass `--features <path>`).
Writes `results/phase4_metrics.csv`, `phase4_f1_by_timestep.csv`,
`phase4_feature_importance.csv`, `phase4_f1_by_timestep.png`.

Results on Elliptic (run in Windows Python; 46,564 labelled: train 29,894 /
test 16,670; 5 seeds, mean +- std of illicit F1):

| Features | n | RF F1 | XGB F1 | RF F1 35-42 | RF F1 43-49 |
|---|---|---|---|---|---|
| LF | 93 | 0.773 +- 0.005 | 0.769 +- 0.004 | 0.869 | 0.027 |
| AF | 165 | 0.814 +- 0.004 | 0.813 +- 0.002 | 0.905 | 0.030 |
| TRI | 20 | 0.138 +- 0.005 | 0.121 +- 0.009 | 0.169 | 0.021 |
| LF+TRI | 113 | 0.776 +- 0.005 | 0.777 +- 0.004 | 0.871 | 0.026 |
| AF+TRI | 185 | 0.815 +- 0.004 | 0.815 +- 0.003 | 0.905 | 0.031 |

- Baseline matches the literature (Weber et al. 2019 RF AF ~0.79; later
  papers ~0.80-0.82), so the pipeline is sound.
- Triad features add no significant gain over AF (0.814 -> 0.815, within
  seed noise); small gain over LF (+0.003 RF, +0.008 XGB). Alone they are
  weak (F1 0.12-0.14). RF importance: best triad rank 86 of 185, total 0.007.
- All models collapse after the dark-market shutdown (F1 ~0.03, steps 43-49),
  the known Elliptic effect.
- Explanation: the Elliptic graph is nearly a tree (030T only 8,623), so most
  triad counts restate in/out-degree (e.g. fan-out centre count = C(outdeg, 2)),
  which the 165 engineered features already contain. The Phase 2 label
  differences are real but already captured.
- Direction for the second half: Phase 7 tests features beyond degree
  (normalised/closure triad features, neighbour-averaged triad profiles, a
  degree-only control); Phase 10 tests triads on IBM AML, which has raw
  transactions and no engineered features, the realistic setting.

## Phase 5 - 4-1 review deck and report

Done:
- Slide deck (14 slides, speaker notes on every slide): "Triad Census for
  Graph Anomaly Detection - 4-1 Review" (slides). Problem, Elliptic,
  16 triad types (diagram), what we built, validation, census, roles, OpenMP
  chart, classifier table, key finding, status, plan, summary.
- Written report: "Triad Census for Graph Anomaly Detection - 4-1 Review
  Report": abstract, introduction, dataset, method,
  implementation, validation, results, discussion, plan, references.
- Both can be shared with the team and exported (deck: PDF/PowerPoint;
  report: Word/PDF).
- To fill in: team member names on the cover slide.

## Phase 6 - load balancing and SNAP scaling

Done:
- `census/src/parallel.hpp`: two ways to split the work across threads.
  - edge mode: pairs (v, u), v < u, cut into threads x 16 chunks of equal
    estimated cost (deg v + deg u + 1), handed out dynamically. Chunk
    boundaries can fall inside a hub's neighbour list, which no node
    schedule can do.
  - `--schedule auto` (default): edge mode when the total work is at least
    20M (sum of deg v + deg u + 1), otherwise a dynamic node loop with chunks
    of n / (16 x threads) nodes (64-1024). Small graphs like Elliptic (5.1M)
    get the node loop, because building edge chunks costs as much as the
    census there. Census and per-node counts share the same driver.
- Per-node counts: `--accum private` (one n x 38 table per thread, no atomics,
  summed at the end), `--accum atomic` (Phase 3), `--accum auto` (default:
  private only if tables fit in 2 GiB and are small next to the work).
  Updates to v and u are summed locally per pair and written once (removes
  hub-row contention). Table zeroing, neighbour counts and the final pass are
  parallel (Phase 3 had a serial 58 MB setup and one serial pass).
- `tests/validate_threads.py`: 6 thread counts x 9 schedules (edge,1 / 3 /
  16 / 256, auto, and the Phase 3 ones) x 2 accum modes = 108 runs per
  graph, on 5 random graphs (incl. dense hubs and a 2-node graph) and
  Elliptic: all byte-identical. A planted chunk-boundary bug fails it.
  Phase 1-2 suites still pass.
- `scripts/download_snap.py`: wiki-Vote, soc-Epinions1, soc-Slashdot0902,
  web-Google, wiki-Talk (hub of degree ~100k), and with `--set all`
  soc-Pokec and soc-LiveJournal1, into `data/snap/` (git-ignored).
- `scripts/benchmark_scaling.py`: Phase 3 version (dynamic,1024 + atomic) vs
  Phase 6 version (auto + auto) on every graph and thread count. Each 1-thread
  run is pinned to the fastest core (taskset); the faster 1-thread run is the
  baseline. Prints a Phase 3 / Phase 6 time-ratio table. Writes
  `results/phase6_scaling.csv` and `results/phase6_speedup.png`.

To run (WSL Ubuntu, laptop plugged in, sleep turned off):
```
cd census && make -B && make test && python3 tests/validate_threads.py --elliptic
cd .. && python3 scripts/download_snap.py            # add --set all for Pokec/LiveJournal
python3 scripts/benchmark_scaling.py --graphs elliptic wiki-Vote web-Google
```

Benchmark on K's laptop (22 logical cores), run 2, edge,16 as the Phase 6
version (before auto). The laptop slept during runs 1 and 2, so treat single
numbers with care; the pattern was the same in both runs.

Phase 3 time / Phase 6 time (>1 means Phase 6 is faster):

| Graph | Part | 1 | 2 | 4 | 8 | 16 | 22 |
|---|---|---|---|---|---|---|---|
| elliptic | census | 0.88 | 1.41 | 0.58 | 0.59 | 0.36 | 0.44 |
| wiki-Vote | census | 0.92 | 1.56 | 3.25 | 4.44 | 6.70 | 4.15 |
| web-Google | census | 1.00 | 0.95 | 0.86 | 0.82 | 1.86 | 1.93 |
| elliptic | per-node | 1.01 | 1.11 | 0.74 | 0.85 | 0.78 | 0.71 |
| wiki-Vote | per-node | 0.90 | 2.06 | 4.09 | 5.16 | 6.54 | 2.65 |
| web-Google | per-node | 1.02 | 1.37 | 1.11 | 0.88 | 1.49 | 1.72 |

- wiki-Vote (7k nodes, big hubs): Phase 6 up to 6.7x faster. Phase 3 gives
  every thread 1024 nodes, so this graph is only 7 chunks, and Phase 3 stops
  improving after 2 threads (census 0.13-0.16 s at 2-22 threads vs Phase 6
  0.022 s at 16).
- web-Google: equal up to 8 threads; at 16-22 threads Phase 6 is ~1.9x
  faster (census 0.31 s vs 0.60 s). Per-node: private tables win at 2
  threads (2.31 vs 3.17 s); at 16+ threads auto switches to atomic (tables
  would be > 2 GiB) and per-node levels off at ~1.17 s.
- Elliptic: edge,16 was slower (0.36-0.6x). The graph is too small: building
  chunks costs as much as the census. This is why `auto` now uses the node
  loop for Elliptic.
- Run 1 used an unpinned 1-thread baseline that landed on slow efficiency
  cores and inflated speedups (e.g. 14.75x on Elliptic); ignore run 1
  speedups. Run 2 pinned the baseline.

Final run with `auto` (Phase 6 version = `--schedule auto --accum auto`),
sleep turned off. Phase 3 time / Phase 6 time (>1 means Phase 6 is faster):

| Graph | Part | 1 | 2 | 4 | 8 | 16 | 22 |
|---|---|---|---|---|---|---|---|
| elliptic | census | 0.87 | 0.87 | 0.90 | 0.70 | 1.01 | 0.41 |
| wiki-Vote | census | 1.04 | 1.46 | 2.69 | 7.26 | 7.50 | 10.93 |
| web-Google | census | 1.12 | 1.10 | 0.95 | 1.00 | 1.67 | 1.50 |
| elliptic | per-node | 0.99 | 0.89 | 0.97 | 0.83 | 1.49 | 1.09 |
| wiki-Vote | per-node | 1.01 | 1.75 | 3.63 | 9.44 | 6.14 | 7.45 |
| web-Google | per-node | 1.19 | 1.42 | 1.15 | 1.22 | 1.46 | 1.53 |

Best speedup over the pinned 1-thread baseline:

| Graph | Census P3 | Census P6 | Per-node P3 | Per-node P6 |
|---|---|---|---|---|
| elliptic | 4.25x @8 | 3.28x @4 | 3.17x @4 | 3.08x @4 |
| wiki-Vote | 1.39x @4 | 5.68x @8 | 1.07x @2 | 4.61x @8 |
| web-Google | 4.09x @22 | 6.69x @16 | 2.28x @8 | 3.05x @16 |

Fastest times (seconds):

| Graph | Census P3 | Census P6 | Per-node P3 | Per-node P6 |
|---|---|---|---|---|
| elliptic | 0.0036 | 0.0046 | 0.030 | 0.031 |
| wiki-Vote | 0.071 | 0.017 | 0.112 | 0.026 |
| web-Google | 0.668 | 0.408 | 1.974 | 1.477 |

- wiki-Vote: Phase 6 up to 10.9x faster than Phase 3 at the same thread
  count. Phase 3 gets slower after 4 threads (only 7 node chunks; threads
  fight over the few hubs), Phase 6 keeps improving to 8 threads.
- web-Google: Phase 6 1.5-1.7x faster at 16-22 threads for the census, and
  1.2-1.5x faster for per-node at every thread count (private tables up to
  8 threads, local per-pair sums for hub rows).
- Elliptic: now about equal (auto uses the node loop). Times are a few ms,
  so differences like 0.41x at 22 threads are 10 ms of thread start-up, not
  real. Elliptic is too small to need load balancing.
- Per-node scaling still levels off (web-Google ~3x): memory-bound updates
  to w rows and atomics above 8 threads, where private tables would exceed
  2 GiB. Possible later work; not needed for the ML phases.
- Laptop note: 1-thread time changes up to 2-3x depending on which core runs
  it (performance vs efficiency cores), so the 1-thread runs are pinned.
- Not run: wiki-Talk, soc-Pokec, soc-LiveJournal1 (optional, long).

## Phase 7 - do triads add anything beyond degree?

Done:
- `scripts/build_phase7_features.py` -> `data/processed/elliptic_phase7_features.csv`
  (node_id, txId, time_step, label + 43 columns):
  - DEG (9): in, out, C(in,2), C(out,2), in*out, and the sums of in/out
    degree over in-neighbours and over out-neighbours (degree-only control).
  - CLO (4): clustering, closed share of connected triads, 030T source and
    sink shares.
  - NBR (12): mean over in-neighbours and over out-neighbours of 6 triad
    columns (t_021D, t_021U, t_021C, t_030T, fan-out centre, fan-in centre).
  - NDEG (18): mean over in/out-neighbours of the 9 DEG columns
    (neighbour-averaged degree, the control for NBR).
  - Checks on the real graph (0 mutual pairs): fan-out centre + 030T source =
    C(out,2), fan-in centre + 030T sink = C(in,2), chain middle + 030T middle
    = in*out, exactly, for every node. So open-triad counts are degree
    formulas minus a closed-triad correction.
- `scripts/train_phase7.py`: Phase 4 setup (labelled only, train 1-34, test
  35-49, RF 50 trees / max_features 50, XGBoost 300 trees depth 6, 5 seeds).
  Each set is compared with its base set on the same seeds (gain mean +- std;
  "real" if |gain| > 2 std and > 0.005). Group permutation importance (whole
  group shuffled, drop in test F1) for RF on GRAPH and AF+GRAPH.
  `--graph-only` skips the Elliptic features file.
  Writes results/phase7_metrics.csv, phase7_gains.csv,
  phase7_group_importance.csv, phase7_f1.png.

Graph-only results (Random Forest, real Elliptic labels, 5 seeds):

| Features | n | F1 | F1 35-42 | F1 43-49 |
|---|---|---|---|---|
| DEG | 9 | 0.140 +- 0.009 | 0.173 | 0.019 |
| TRI | 20 | 0.138 +- 0.005 | 0.169 | 0.021 |
| DEG+TRI | 29 | 0.142 +- 0.007 | 0.173 | 0.020 |
| DEG+CLO | 13 | 0.140 +- 0.010 | 0.172 | 0.019 |
| DEG+NDEG | 27 | 0.267 +- 0.009 | 0.333 | 0.020 |
| DEG+NBR | 21 | 0.245 +- 0.005 | 0.303 | 0.027 |
| DEG+NDEG+NBR | 39 | 0.260 +- 0.006 | 0.321 | 0.023 |
| GRAPH (DEG+TRI+CLO+NBR) | 45 | 0.263 +- 0.009 | 0.328 | 0.026 |

Gains over the base set (same seeds):
- DEG+TRI vs DEG: +0.001 +- 0.007 (noise). TRI alone = DEG alone.
- DEG+CLO vs DEG: -0.001 +- 0.003 (noise).
- DEG+NBR vs DEG: +0.105 +- 0.005 (real), but DEG+NDEG vs DEG: +0.127 +- 0.009.
- DEG+NDEG+NBR vs DEG+NDEG: -0.007 +- 0.009 (noise).

Finding: on Elliptic, triad counts carry no information beyond degree, at
the node itself (TRI = DEG, proven by the identities above) or one step away
(neighbour-averaged triads lose to neighbour-averaged degree). Closure adds
nothing: only 8,623 closed triads, 1-4% of nodes have any. The extra signal
from the neighbourhood is real (F1 0.14 -> 0.27) but it is degree, not
triad shape. Group importance in GRAPH (NBR 0.188, TRI 0.142, DEG 0.009,
CLO 0.000) only shows which correlated copy the forest happened to use.

To run the full version (with LF/AF, needs elliptic_txs_features.csv):
```
python3 scripts/build_phase7_features.py
python3 scripts/train_phase7.py
```
Takes ~10-20 min (RF + XGBoost, 17 sets x 5 seeds). Expected question:
does AF+NBR or AF+NDEG beat AF (0.814)? AF already aggregates neighbour
features, so probably not.

Full results: (paste here)

## Next: Phase 8
GNN baseline (GCN / GraphSAGE) on the same split, compared with RF on AF.

Open issue: `git push` fails in WSL (no GitHub login). Commit in Ubuntu, push
from Windows Command Prompt.
