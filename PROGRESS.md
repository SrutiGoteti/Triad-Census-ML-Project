# PROGRESS

Start every new Claude chat by uploading this file and saying which phase is next.

## Status

| Phase | Goal | Status |
|---|---|---|
| 0 | Repo, environment, Elliptic loaded and converted | Done |
| 1 | C++ global triad census, validated vs NetworkX | Done (6 Dec 2026) |
| 2 | Per-node triad profiles + Elliptic feature CSV | Next |
| 3 | First OpenMP version + speedup chart | |
| 4 | Baseline RF / XGBoost on Elliptic (time split) | |
| 5 | 4-1 review report and slides | |
| --- | **50% line (4-1 review)** | |
| 6 | Load-balanced OpenMP, SNAP scaling | |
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

## Next: Phase 2
Per-node triad profiles: for every node, count how many triads of each of the
16 types it belongs to (also by role inside the triad, if useful), written as
`data/processed/elliptic_triad_features.csv` keyed by txId. Validate per-node
counts against a brute-force Python version on small graphs, and check that
the per-node counts summed over nodes equal 3 x the global census.
