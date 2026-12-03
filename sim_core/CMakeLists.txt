cmake_minimum_required(VERSION 3.18)
project(agudo2_sim_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(AGUDO2_BUILD_PYTHON "Build nanobind Python extension _sim_core" ON)
option(AGUDO2_BUILD_TESTS "Build C++ unit tests" ON)
option(AGUDO2_ROCKETSIM_MAX_SPEED "Compile RocketSim with RS_MAX_SPEED and RS_DONT_LOG" ON)

# Upstream RocketSim (static library, zero Torch/CUDA linkage)
add_subdirectory(third_party/RocketSim)
target_include_directories(RocketSim PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/RocketSim/src"
)
if(AGUDO2_ROCKETSIM_MAX_SPEED)
    target_compile_definitions(RocketSim PUBLIC RS_MAX_SPEED RS_DONT_LOG)
endif()
if(MSVC)
    target_compile_options(RocketSim PRIVATE /O2 /W0)
else()
    target_compile_options(RocketSim PRIVATE -O3 -w)
endif()

add_library(sim_core_lib STATIC
    src/action_90v2.cpp
    src/snapshot.cpp
    src/obs_entity.cpp
    src/rewards.cpp
    src/setters.cpp
    src/arena_group.cpp
)
target_include_directories(sim_core_lib PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(sim_core_lib PUBLIC RocketSim)

find_package(Threads REQUIRED)
target_link_libraries(sim_core_lib PUBLIC Threads::Threads)

if(MSVC)
    target_compile_options(sim_core_lib PRIVATE /O2 /W4 /wd4100 /wd4244 /wd4267)
else()
    target_compile_options(sim_core_lib PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
endif()

if(AGUDO2_BUILD_TESTS)
    enable_testing()
    add_executable(sim_core_tests tests/test_sim_core.cpp)
    target_link_libraries(sim_core_tests PRIVATE sim_core_lib)
    target_compile_definitions(sim_core_tests PRIVATE
        AGUDO2_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../assets"
    )
    add_test(NAME sim_core_tests COMMAND sim_core_tests)
endif()

if(AGUDO2_BUILD_PYTHON)
    find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        RESULT_VARIABLE nb_res
    )
    if(NOT nb_res EQUAL 0)
        message(FATAL_ERROR "nanobind not found in ${Python_EXECUTABLE}. Install with `pip install nanobind` or pass -DAGUDO2_BUILD_PYTHON=OFF.")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${nanobind_ROOT}")
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_sim_core NB_STATIC src/bindings.cpp)
    target_link_libraries(_sim_core PRIVATE sim_core_lib)
endif()
