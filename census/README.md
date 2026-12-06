# census/ - C++ triad census

Global directed triad census using the Batagelj-Mrvar algorithm (2001),
O(m * max_degree), validated against `networkx.triadic_census`.

## Layout

```
census/
  src/graph.hpp, graph.cpp           edge-list loader -> CSR graph with direction flags
  src/triad_census.hpp, .cpp         Batagelj-Mrvar global census (16 MAN classes)
  src/main.cpp                       command-line program
  tests/validate_census.py           exact comparison against networkx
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

The triad type table is derived from the MAN definitions in C++, not copied from NetworkX,
so the comparison is a real independent check. A deliberately planted bug (111D/111U swapped)
fails check 1 immediately.

## Notes

- 003 is computed as C(n,3) minus all other classes, so the 16 counts always sum to C(n,3).
  64-bit counts hold this up to about 4.8 million nodes.
- `Graph::original_id(v)` maps internal indices back to txIds, which Phase 2 needs for
  per-node triad profiles.
