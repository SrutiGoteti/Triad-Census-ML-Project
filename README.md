# Parallel Triad Census and Motif-Based Features for Graph Anomaly Detection

B.Tech CSE Major Project, JNTUH College of Engineering Hyderabad
Mentor: Dr. Eedi Hemalatha, Professor of CSE

Team: Malladi Arya (23011A0521), Rashmi Kanna (23011A0569), Sruti Goteti (23011A0570)

## What this project does

A triad census counts the 16 types of directed three-node patterns in a graph.
We compute it efficiently in C++ (Batagelj-Mrvar algorithm), parallelize it with
OpenMP, compute a 16-value triad profile for every node, and test whether these
structural features improve detection of illicit Bitcoin transactions
(Elliptic dataset). We also compare speed against Neo4j.

## Repository layout

```
census/        C++ triad census (src/) and correctness tests (tests/)
ml/            Python ML pipeline (baselines, triad features, GNN)
scripts/       Data preparation and utility scripts
data/raw/      Downloaded datasets (not committed to git)
data/processed Converted edge lists and features (not committed to git)
results/       Tables, charts and logs produced by experiments
docs/          Reports, slides, diagrams
PROGRESS.md    Phase-by-phase status (read this first)
```

## Setup

1. Install Python 3.10+ and a C++ compiler with OpenMP:
   - Linux: `sudo apt install g++`
   - Windows: use WSL (Ubuntu) or MSYS2 with `mingw-w64-x86_64-gcc`
   - macOS: `brew install gcc` (Apple clang has no OpenMP by default)
2. Install Python packages:
   ```
   pip install -r requirements.txt
   ```
3. Download the Elliptic dataset from Kaggle:
   https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
   Unzip it so these three files sit in `data/raw/elliptic/`:
   ```
   data/raw/elliptic/elliptic_txs_features.csv
   data/raw/elliptic/elliptic_txs_classes.csv
   data/raw/elliptic/elliptic_txs_edgelist.csv
   ```
4. Check and convert the data:
   ```
   python scripts/prepare_elliptic.py
   ```
   This prints dataset statistics and writes `data/processed/elliptic_edges.txt`
   (integer edge list for the C++ code) and `data/processed/elliptic_nodes.csv`.

## Phases

See `PROGRESS.md`.
