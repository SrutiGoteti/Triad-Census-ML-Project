# PROGRESS

Start every new Claude chat by uploading this file and saying which phase is next.

## Status

| Phase | Goal | Status |
|---|---|---|
| 0 | Repo, environment, Elliptic loaded and converted | Done |
| 1 | C++ global triad census, validated vs NetworkX | Done (6 Dec 2026) |
| 2 | Per-node triad profiles + Elliptic feature CSV | Done (6 Dec 2026) |
| 3 | First OpenMP version + speedup chart | Done (6 Dec 2026) |
| 4 | Baseline RF / XGBoost on Elliptic (time split) | Done (7 Dec 2026) |
| 5 | 4-1 review report and slides | Done (7 Dec 2026) |
| --- | **50% line (4-1 review)** | |
| 6 | Load-balanced OpenMP, SNAP scaling | Next |
| 7 | ML with triad features, feature importance | |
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
  Graph Anomaly Detection - 4-1 Review", in Claude (Slides). Problem, Elliptic,
  16 triad types (diagram), what we built, validation, census, roles, OpenMP
  chart, classifier table, key finding, status, plan, summary.
- Written report: "Triad Census for Graph Anomaly Detection - 4-1 Review
  Report", in Claude (Docs): abstract, introduction, dataset, method,
  implementation, validation, results, discussion, plan, references.
- Both can be shared with the team and exported (deck: PDF/PowerPoint;
  report: Word/PDF).
- To fill in: team member names on the cover slide.

## Next: Phase 6
Load-balanced OpenMP (e.g. degree-aware ordering or edge-based work
partitioning, per-thread buffers instead of atomics for per-node counts,
parallel table setup) and scaling runs on large SNAP graphs (millions of
edges), with the same thread-consistency tests.

Open issue: `git push` fails in WSL (no GitHub login). Commit in Ubuntu, push
from Windows Command Prompt.
