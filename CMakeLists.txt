cmake_minimum_required(VERSION 3.24)
project(vsearch VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(VSEARCH_BUILD_TESTS "Build the tests" ON)
option(VSEARCH_SANITIZE "Build with AddressSanitizer and UBSan (GCC/Clang)" OFF)
option(VSEARCH_WERROR "Treat warnings as errors" ON)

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

add_library(vsearch
  src/distance.cpp
  src/brute_force_index.cpp
  src/vecs_io.cpp
  src/recall.cpp
  src/nsw_index.cpp
  src/hnsw_index.cpp
  src/graph_check.cpp
  src/hnsw_io.cpp
)
target_include_directories(vsearch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vsearch PRIVATE vsearch_warnings)

add_executable(vsearch_bench tools/bench.cpp)
target_link_libraries(vsearch_bench PRIVATE vsearch vsearch_warnings)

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
  )
  target_link_libraries(vsearch_tests PRIVATE vsearch vsearch_warnings GTest::gtest_main)
  target_compile_definitions(vsearch_tests PRIVATE VSEARCH_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
  include(GoogleTest)
  gtest_discover_tests(vsearch_tests)
  add_test(NAME Examples.Quickstart COMMAND vsearch_quickstart)
endif()
