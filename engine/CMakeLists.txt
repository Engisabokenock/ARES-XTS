cmake_minimum_required(VERSION 3.20)
project(ares_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # for clang-tidy
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ARES_WERROR "Treat compiler warnings as errors" ON)
option(ARES_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(MSVC)
  add_compile_options(/W4 /permissive-)
  if(ARES_WERROR)
    add_compile_options(/WX)
  endif()
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
  if(ARES_WERROR)
    add_compile_options(-Werror)
  endif()
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
endif()

if(ARES_SANITIZE)
  if(MSVC OR MINGW)
    message(FATAL_ERROR "ARES_SANITIZE needs GCC or Clang on Linux or macOS")
  endif()
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()

# Shared library loaded by Python through ctypes (ares/capi.h).
add_library(ares_engine SHARED src/capi.cpp)
target_include_directories(ares_engine PUBLIC include)
if(MINGW)
  # Self-contained DLL so Python can load it without the MinGW runtime on PATH.
  target_link_options(ares_engine PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

# One test executable; one test file per engine header (tests/test_<header>.cpp).
file(GLOB ARES_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp)
add_executable(test_engine ${ARES_TEST_SOURCES} src/capi.cpp)
# bench/ holds the std::map book the property tests compare against.
target_include_directories(test_engine PRIVATE include tests bench)
# Contract tests read config/ and docs/contracts/ from the repository.
target_compile_definitions(test_engine PRIVATE ARES_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
if(MINGW)
  target_link_options(test_engine PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

# Order book and feature benchmark against the std::map baseline.
add_executable(bench_features bench/bench_features.cpp)
target_include_directories(bench_features PRIVATE include bench)
if(MINGW)
  target_link_options(bench_features PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

enable_testing()
add_test(NAME test_engine COMMAND test_engine)
# The 2 µs budget only means something in an optimised, uninstrumented build.
if(CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT ARES_SANITIZE)
  add_test(NAME bench_features COMMAND bench_features --check)
endif()
