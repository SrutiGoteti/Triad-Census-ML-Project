# Simple build without CMake:  make        -> build/triad_census (with OpenMP)
#                                make test   -> run validation against NetworkX
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -fopenmp
SRC       = src/graph.cpp src/triad_census.cpp src/node_profile.cpp src/main.cpp
BIN       = build/triad_census

all: $(BIN)

$(BIN): $(SRC) src/graph.hpp src/triad_census.hpp src/node_profile.hpp src/parallel.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) -o $(BIN)

test: $(BIN)
	python3 tests/validate_census.py --bin $(BIN)
	python3 tests/validate_node_profiles.py --bin $(BIN)
	python3 tests/validate_threads.py --bin $(BIN)

clean:
	rm -rf build

.PHONY: all test clean
