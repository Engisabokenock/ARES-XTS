# ARES-XTS: one entry point for all three languages (Linux and macOS; on Windows use WSL).
#
#   make build test        build everything, run every test
#   make lint              clang-format, clang-tidy, ruff, mypy, eslint, prettier, tsc
#   make bench             order book + feature benchmark (std::map baseline, 2 µs budget)
#   make sanitize          Debug build with AddressSanitizer + UBSan, C++ tests
#   make ci                what CI runs: build, lint, test, sanitize
#
# Requires: CMake >= 3.20 and GCC 13 / Clang 17, uv, Node 22.

SHELL := /bin/bash
.DEFAULT_GOAL := help

BUILD ?= engine/build
DEBUG_BUILD ?= engine/build-debug
JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
UV ?= uv
NPM ?= npm
CLANG_FORMAT ?= $(UV)x --from clang-format==18.1.8 clang-format
CLANG_TIDY ?= $(UV)x --from clang-tidy==18.1.8 clang-tidy

ifeq ($(shell uname -s),Darwin)
  ENGINE_LIB := $(abspath $(BUILD))/libares_engine.dylib
  TIDY_ARGS :=
else
  ENGINE_LIB := $(abspath $(BUILD))/libares_engine.so
  # clang-tidy must read the same libstdc++ the build used (not the newest, possibly partial, GCC directory).
  TIDY_ARGS := --extra-arg=--gcc-install-dir=$(patsubst %/,%,$(dir $(shell $(CXX) -print-libgcc-file-name)))
endif

CPP_FILES := $(shell find engine/include engine/src engine/tests engine/bench -type f -size +0 \( -name '*.hpp' -o -name '*.h' -o -name '*.cpp' \) | sort)
CPP_UNITS := $(filter %.cpp,$(CPP_FILES))
PY_ENV := ARES_ENGINE_LIB=$(ENGINE_LIB) ARES_REQUIRE_ENGINE=1

.PHONY: help build build-cpp build-py build-ts bench test test-cpp test-py test-py-fast test-ts check-tests \
        lint lint-cpp lint-py lint-ts sanitize format ci clean

help:
	@grep -E '^#   make' Makefile | sed 's/^#   //'

# ---------------------------------------------------------------- build

build: build-cpp build-py build-ts

build-cpp:
	cmake -S engine -B $(BUILD) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD) -j $(JOBS)

build-py:
	cd strategy && $(UV) sync --locked

build-ts:
	cd gateway && $(NPM) ci --no-audit --no-fund
	cd dashboard && $(NPM) ci --no-audit --no-fund

# ---------------------------------------------------------------- test

test: test-cpp test-py test-ts check-tests

test-cpp:
	ctest --test-dir $(BUILD) --output-on-failure

test-py:
	cd strategy && $(PY_ENV) $(UV) run --locked pytest -q

test-py-fast:
	cd strategy && $(PY_ENV) $(UV) run --locked pytest -q -m "not slow"

bench: build-cpp
	$(BUILD)/bench_features

test-ts:
	cd gateway && $(NPM) test
	cd dashboard && $(NPM) test

check-tests:
	cd strategy && $(UV) run --locked python tools/check_test_files.py

# ---------------------------------------------------------------- quality

lint: lint-cpp lint-py lint-ts

lint-cpp: build-cpp
	$(CLANG_FORMAT) --dry-run -Werror $(CPP_FILES)
	$(CLANG_TIDY) -p $(BUILD) --quiet $(TIDY_ARGS) $(CPP_UNITS)

lint-py:
	cd strategy && $(UV) run --locked ruff check ares tests tools
	cd strategy && $(UV) run --locked ruff format --check ares tests tools
	cd strategy && $(UV) run --locked mypy ares/core ares/live ares/control

lint-ts:
	cd gateway && $(NPM) run typecheck && $(NPM) run lint
	cd dashboard && $(NPM) run typecheck && $(NPM) run lint

sanitize:
	cmake -S engine -B $(DEBUG_BUILD) -DCMAKE_BUILD_TYPE=Debug -DARES_SANITIZE=ON
	cmake --build $(DEBUG_BUILD) -j $(JOBS)
	ctest --test-dir $(DEBUG_BUILD) --output-on-failure

format:
	$(CLANG_FORMAT) -i $(CPP_FILES)
	cd strategy && $(UV) run --locked ruff format ares tests tools
	cd gateway && $(NPM) run format
	cd dashboard && $(NPM) run format

ci: build lint test sanitize

clean:
	rm -rf $(BUILD) $(DEBUG_BUILD)
