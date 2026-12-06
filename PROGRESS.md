# PROGRESS

Start every new Claude chat by uploading this file and saying which phase is next.

## Status

| Phase | Goal | Status |
|---|---|---|
| 0 | Repo, environment, Elliptic loaded and converted | Code done; run `prepare_elliptic.py` locally |
| 1 | C++ global triad census, validated vs NetworkX | Next |
| 2 | Per-node triad profiles + Elliptic feature CSV | |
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

## Next: Phase 1
C++ loader + Batagelj-Mrvar global triad census in `census/src/`,
Python validation against `networkx.triadic_census` in `census/tests/`.
