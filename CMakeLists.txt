cmake_minimum_required(VERSION 3.24)
project(vsearch VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(VSEARCH_BUILD_TESTS "Build the tests" ON)
option(VSEARCH_SANITIZE "Build with AddressSanitizer and UBSan (GCC/Clang)" OFF)
option(VSEARCH_TSAN "Build with ThreadSanitizer (GCC/Clang; not with VSEARCH_SANITIZE)" OFF)
option(VSEARCH_WERROR "Treat warnings as errors" ON)
option(VSEARCH_BUILD_PYTHON "Build the Python module (pybind11; see ADR 0018 for where it runs)" OFF)

# The static library is linked into the Python module, a shared library, so its code must be position-independent.
if(VSEARCH_BUILD_PYTHON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

add_library(vsearch_warnings INTERFACE)
if(MSVC)
  target_compile_options(vsearch_warnings INTERFACE /W4 /permissive- $<$<BOOL:${VSEARCH_WERROR}>:/WX>)
else()
  target_compile_options(vsearch_warnings INTERFACE -Wall -Wextra -Wpedantic -Wconversion -Wshadow
                         $<$<BOOL:${VSEARCH_WERROR}>:-Werror>)
endif()

# MinGW: link the C++ runtime statically. Otherwise the exe loads whichever libstdc++-6.dll comes first on PATH
# (Git for Windows ships its own), and a mismatched one fails at start-up with 0xc0000139.
if(MINGW)
  add_link_options(-static-libgcc -static-libstdc++)
endif()

if(VSEARCH_SANITIZE AND NOT MSVC)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()
if(VSEARCH_TSAN AND NOT MSVC)
  if(VSEARCH_SANITIZE)
    message(FATAL_ERROR "ThreadSanitizer can't be combined with AddressSanitizer: pick one")
  endif()
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
endif()

add_library(vsearch
  src/distance.cpp
  src/brute_force_index.cpp
  src/vecs_io.cpp
  src/recall.cpp
  src/nsw_index.cpp
  src/hnsw_index.cpp
  src/graph_check.cpp
  src/hnsw_io.cpp
  src/scalar_quantizer.cpp
)
target_include_directories(vsearch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vsearch PRIVATE vsearch_warnings)

# Distance kernels (ADR 0023). Both kernel files and the quantizer (whose decode, lo + c * step, must round as the
# code kernel does; ADR 0031): no FMA contraction, so the AVX2 and scalar kernels stay bit-identical (GCC and Clang
# may otherwise fuse a * b + c, e.g. GitHub's GCC, which targets FMA by default).
# Only distance_avx2.cpp gets AVX2 instructions; the rest of the library stays baseline x86-64 and the kernel is
# picked at run time, so one binary runs on any x86-64 CPU.
if(NOT MSVC)
  set_source_files_properties(src/distance.cpp src/distance_avx2.cpp src/scalar_quantizer.cpp
                              PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|amd64|x64)$")
  target_sources(vsearch PRIVATE src/distance_avx2.cpp)
  target_compile_definitions(vsearch PUBLIC VSEARCH_HAVE_AVX2_KERNEL)  # public: the kernel tests use it too
  if(MSVC)
    set_source_files_properties(src/distance_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
  else()
    set_source_files_properties(src/distance_avx2.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mavx2")
  endif()
endif()

add_executable(vsearch_bench tools/bench.cpp)
target_link_libraries(vsearch_bench PRIVATE vsearch vsearch_warnings)

if(VSEARCH_BUILD_PYTHON)
  include(FetchContent)
  set(PYBIND11_FINDPYTHON ON)  # use CMake's FindPython: pass -DPython_EXECUTABLE=.venv/bin/python
  FetchContent_Declare(pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v3.1.0
    GIT_SHALLOW TRUE
    SYSTEM)  # its headers don't trip our -Werror warnings
  FetchContent_MakeAvailable(pybind11)
  pybind11_add_module(vsearch_python python/src/vsearch_module.cpp)
  set_target_properties(vsearch_python PROPERTIES OUTPUT_NAME vsearch)  # import vsearch
  target_link_libraries(vsearch_python PRIVATE vsearch vsearch_warnings)

  # The C++ answers the Python tests compare with, exactly.
  add_executable(vsearch_reference tools/reference_search.cpp)
  target_link_libraries(vsearch_reference PRIVATE vsearch vsearch_warnings)
endif()

# The README's usage example, built and run as a test so the README can't drift from the API.
add_executable(vsearch_quickstart examples/quickstart.cpp)
target_link_libraries(vsearch_quickstart PRIVATE vsearch vsearch_warnings)

if(VSEARCH_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)   # MSVC: match the runtime library
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(vsearch_tests
    tests/test_distance.cpp
    tests/test_brute_force_index.cpp
    tests/test_vecs_io.cpp
    tests/test_recall.cpp
    tests/test_graph_search.cpp
    tests/test_nsw_index.cpp
    tests/test_levels.cpp
    tests/test_hnsw_insert.cpp
    tests/test_hnsw_search.cpp
    tests/test_visited_and_memory.cpp
    tests/test_neighbour_selection.cpp
    tests/test_graph_check.cpp
    tests/test_edge_cases.cpp
    tests/test_save_load.cpp
    tests/test_recall_floor.cpp
    tests/test_sift1m.cpp
    tests/test_distance_kernels.cpp
    tests/test_concurrent_search.cpp
    tests/test_parallel_build.cpp
    tests/test_prefetch.cpp
    tests/test_scalar_quantizer.cpp
    tests/test_quantized_search.cpp
    tests/test_delete.cpp
  )
  target_link_libraries(vsearch_tests PRIVATE vsearch vsearch_warnings GTest::gtest_main)
  target_compile_definitions(vsearch_tests PRIVATE VSEARCH_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
  target_include_directories(vsearch_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)  # private kernel header
  include(GoogleTest)
  gtest_discover_tests(vsearch_tests)
  add_test(NAME Examples.Quickstart COMMAND vsearch_quickstart)
endif()
