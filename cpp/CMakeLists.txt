cmake_minimum_required(VERSION 3.15...4.3)
project(project4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)           # D9: C++17
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)        # plain standard C++, no compiler extensions

# Strict warnings + strict standard for one of our targets (written once, used by all 3).
function(project4_set_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# 1. project4_core: every algorithm, as a static library. Never includes pybind11,
#    so it can be tested and reused without Python.
# ---------------------------------------------------------------------------
# CONFIGURE_DEPENDS: a new .cpp file is picked up at the next build, without re-running configure by hand.
file(GLOB_RECURSE PROJECT4_CORE_SOURCES CONFIGURE_DEPENDS src/*.cpp)
add_library(project4_core STATIC ${PROJECT4_CORE_SOURCES})
target_include_directories(project4_core PUBLIC include)
set_target_properties(project4_core PROPERTIES POSITION_INDEPENDENT_CODE ON)  # needed to link into the module
project4_set_warnings(project4_core)

# ---------------------------------------------------------------------------
# 2. project4_tests: the C++ tests (doctest), run with ctest.
# ---------------------------------------------------------------------------
enable_testing()
file(GLOB PROJECT4_TEST_SOURCES CONFIGURE_DEPENDS tests/*.cpp)
add_executable(project4_tests ${PROJECT4_TEST_SOURCES})
target_include_directories(project4_tests PRIVATE third_party)  # <doctest/doctest.h>
target_link_libraries(project4_tests PRIVATE project4_core)
project4_set_warnings(project4_tests)
add_test(NAME project4_tests COMMAND project4_tests)

# ---------------------------------------------------------------------------
# 3. project4: the Python module (pybind11). The only target that knows about Python.
# ---------------------------------------------------------------------------
set(PYBIND11_FINDPYTHON ON)  # use CMake's FindPython: with the venv active, it finds the venv's Python (G14)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(project4 bindings/module.cpp)
target_link_libraries(project4 PRIVATE project4_core)
project4_set_warnings(project4)
