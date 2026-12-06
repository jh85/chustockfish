CXX ?= g++
CXXFLAGS ?= -std=c++17 -Wall -Wextra
OPT ?= -O3 -march=native
PYTHON ?= python3

CORE := src/types.cpp src/position.cpp src/sfen.cpp src/usi.cpp src/movegen.cpp src/status.cpp
ABCORE := $(CORE) src/ab/state.cpp src/ab/search.cpp src/ab/solve.cpp
HDR := $(wildcard src/*.h src/ab/*.h)

.PHONY: all test clean

all: chustockfish chustockfish-gen chustockfish-datagen chustockfish-lab

chustockfish: $(ABCORE) $(HDR) src/ab/main.cpp
	$(CXX) $(CXXFLAGS) $(OPT) -pthread -o $@.tmp $(ABCORE) src/ab/main.cpp && mv -f $@.tmp $@

chustockfish-gen: $(CORE) src/mate.cpp $(HDR) src/main.cpp
	$(CXX) $(CXXFLAGS) $(OPT) -o $@.tmp $(CORE) src/mate.cpp src/main.cpp && mv -f $@.tmp $@

chustockfish-datagen: $(ABCORE) $(HDR) tools/datagen.cpp
	$(CXX) $(CXXFLAGS) $(OPT) -pthread -Isrc -o $@.tmp $(ABCORE) tools/datagen.cpp && mv -f $@.tmp $@

chustockfish-lab: $(ABCORE) $(HDR) tools/lab.cpp
	$(CXX) $(CXXFLAGS) $(OPT) -pthread -Isrc -o $@.tmp $(ABCORE) tools/lab.cpp && mv -f $@.tmp $@

chustockfish-tests: $(ABCORE) $(HDR) tests/ab_test.cpp
	$(CXX) $(CXXFLAGS) $(OPT) -pthread -Isrc -o $@.tmp $(ABCORE) tests/ab_test.cpp && mv -f $@.tmp $@

test: chustockfish chustockfish-gen chustockfish-datagen chustockfish-tests
	./chustockfish-tests
	./chustockfish-tests tests/fixtures/color16.nnue
	./chustockfish-tests tests/fixtures/az542-signed64.nnue
	$(PYTHON) tests/rule_test.py --binary ./chustockfish-gen
	$(PYTHON) tests/perft_test.py tests/perft_cases.tsv --binary ./chustockfish-gen
	$(PYTHON) tests/ab_protocol_test.py
	$(PYTHON) tests/ab_color_test.py
	@if $(PYTHON) -c "import numpy" 2>/dev/null; then \
	  $(PYTHON) tests/ab_export_test.py tests/fixtures/pilot.nnue --engine ./chustockfish && \
	  $(PYTHON) tests/ab_export_test.py tests/fixtures/color16.nnue --engine ./chustockfish; \
	else \
	  echo "Skipping ab_export_test.py (numpy not installed; pass PYTHON=.venv/bin/python)"; \
	fi

clean:
	rm -f chustockfish chustockfish-gen chustockfish-datagen chustockfish-lab chustockfish-tests *.o
