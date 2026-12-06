# Simple build without CMake:  make        -> build/triad_census
#                                make test   -> run validation against NetworkX
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
SRC       = src/graph.cpp src/triad_census.cpp src/main.cpp
BIN       = build/triad_census

all: $(BIN)

$(BIN): $(SRC) src/graph.hpp src/triad_census.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) -o $(BIN)

test: $(BIN)
	python tests/validate_census.py --bin $(BIN)

clean:
	rm -rf build

.PHONY: all test clean
