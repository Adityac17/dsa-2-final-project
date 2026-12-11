CXX      ?= clang++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -pedantic

all: build/phrasefinder build/tests

build/phrasefinder: src/main.cpp src/phrase_finder.hpp | build
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp

build/tests: tests/test_phrase_finder.cpp src/phrase_finder.hpp | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_phrase_finder.cpp

build:
	mkdir -p build

test: build/tests
	./build/tests

bench: build/phrasefinder
	.venv/bin/python bench/run_bench.py

clean:
	rm -rf build

.PHONY: all test bench clean
