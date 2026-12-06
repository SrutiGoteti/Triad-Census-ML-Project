# census/ - C++ triad census

Directed triad census using the Batagelj-Mrvar algorithm (2001), O(m * max_degree):
the global census (Phase 1) and per-node triad counts by role (Phase 2), validated
against `networkx.triadic_census` and brute force.

## Layout

```
census/
  src/graph.hpp, graph.cpp           edge-list loader -> CSR graph with direction flags
  src/triad_census.hpp, .cpp         Batagelj-Mrvar global census (16 MAN classes)
  src/node_profile.hpp, .cpp         per-node counts: 16 types + 36 roles
  src/main.cpp                       command-line program
  tests/validate_census.py           global census vs networkx
  tests/validate_node_profiles.py    per-node counts vs brute force
  tests/validate_threads.py          identical results for every thread count/schedule
  CMakeLists.txt, Makefile           build (use either one)
```

## Build

Linux / macOS / WSL / MinGW:
```
cd census
make                      # -> build/triad_census
```
Or with CMake (also works with Visual Studio):
```
cd census
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```
(With Visual Studio the binary is `build/Release/triad_census.exe`; pass it with `--bin`.)

## Run

```
./build/triad_census ../data/processed/elliptic_edges.txt \
    --nodes ../data/processed/elliptic_nodes.csv --out ../results/elliptic_census.csv
```

- stdout: `triad,count` CSV, 16 rows in the standard order
  (003, 012, 102, 021D, 021U, 021C, 111D, 111U, 030T, 030C, 201, 120D, 120U, 120C, 210, 300)
- stderr: node/arc counts, self-loops dropped, duplicates merged, timings
- `--nodes` adds nodes that have no edges. They change the 003/012/102 counts, so always
  pass it for Elliptic.

Input rules: one `src dst` per line; space, tab, comma or semicolon separated; header and
`#`/`%` comment lines are skipped; ids are any 64-bit integers. Self-loops are dropped and
repeated arcs are counted once, the same as a NetworkX `DiGraph`.

## Per-node triad counts (Phase 2)

```
./build/triad_census edges.txt --nodes nodes.csv --per-node node_triads.csv
```
One row per node: `node_id`, 16 columns `t_<type>` (triads of that type containing the
node) and 36 columns `r_<type>_out<a>_in<b>` (the same, split by the node's role: its
out-degree a and in-degree b inside the triad). Examples:

| Column | Meaning |
|---|---|
| `r_021U_out0_in2` | centre of a fan-in, A->**B**<-C |
| `r_021U_out1_in0` | one of the senders of a fan-in |
| `r_021D_out2_in0` | centre of a fan-out, A<-**B**->C |
| `r_021C_out1_in1` | middle of a chain, A->**B**->C |
| `r_030T_out2_in0` | source of a transitive triad |
| `r_012_out0_in0` | not connected; the other two nodes have one arc |

Each connected triad is found once by the same Batagelj-Mrvar loop and credited to all
three nodes. Counts where the node has no arc to the other two (012/102) come from an
inclusion-exclusion formula, and 003 is C(n-1,2) minus the rest, so every row sums to
C(n-1,2). `scripts/build_triad_features.py` joins this file with `elliptic_nodes.csv`.

## OpenMP (Phase 3)

Both the global census and the per-node counts run in parallel over the outer node loop.
```
./build/triad_census edges.txt --threads 8 --schedule dynamic,1024
./build/triad_census edges.txt --bench 9 --threads 4        # timing only
```
- Global census: each thread counts into its own 16-entry array; arrays are summed at the end.
- Per-node counts: a triad found by one thread also credits nodes owned by other threads,
  so those updates use `#pragma omp atomic`. Integer counts make the result independent of
  thread count and order (checked by `tests/validate_threads.py`).
- Schedule: node v only pairs with neighbours u > v, so low-numbered nodes do most of the
  work. A static split is unbalanced (2 threads: thread 0 gets ~3/4 of the pairs, max ~1.33x);
  `dynamic,1024` (the default) balances it. Phase 6 improves load balancing further.
- Without OpenMP (e.g. a compiler without `-fopenmp`) the same code runs single-threaded.

## Validate

```
python tests/validate_census.py                 # ~25 s
python tests/validate_census.py --elliptic      # + full Elliptic check (~3 min in networkx)
```

What it checks:
1. All 64 arc patterns on 3 nodes, under all 6 node orderings (the whole type table)
2. 60 random graphs: sparse, dense, highly reciprocal, hub-heavy, with isolated nodes
3. Messy input: headers, comments, CRLF, self-loops, duplicates, negative and huge ids
4. `--elliptic`: the real Elliptic graph, plus the speed-up over NetworkX

```
python3 tests/validate_node_profiles.py               # ~10 s
python3 tests/validate_node_profiles.py --elliptic    # ~2-3 min
```
1. 40 small random graphs: every triple of nodes checked by brute force (type from
   networkx, role from in/out degree), all 52 columns, every node
2. `--elliptic`: type sums = 3 x global census, rows sum to C(n-1,2), types = sum of
   roles, and an independent Python count for ~30 nodes (top-degree hubs, labelled, random)

```
python3 tests/validate_threads.py               # ~1 min
python3 tests/validate_threads.py --elliptic    # + Elliptic, ~1 min more
```
Runs 1, 2, 3, 4, 8 and 16 threads with static, dynamic,1, dynamic,64, dynamic,1024 and guided
schedules; census and per-node CSV must be byte-identical to the 1-thread run.

The triad type table is derived from the MAN definitions in C++, not copied from NetworkX,
so the comparison is a real independent check. A deliberately planted bug (111D/111U swapped)
fails check 1 immediately.

## Notes

- 003 is computed as C(n,3) minus all other classes, so the 16 counts always sum to C(n,3).
  64-bit counts hold this up to about 4.8 million nodes.
- `Graph::original_id(v)` maps internal indices back to txIds, which Phase 2 needs for
  per-node triad profiles.
