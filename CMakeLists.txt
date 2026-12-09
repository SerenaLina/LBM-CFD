cmake_minimum_required(VERSION 3.24)

project(LBM-CFD LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Use the local GPU architecture when the compiler supports it. Pass
# -DCMAKE_CUDA_ARCHITECTURES=89 (or another value) to target a specific GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(VTK REQUIRED COMPONENTS
    CommonCore
    CommonDataModel
    IOXML
)
find_package(assimp CONFIG REQUIRED)

set(LBM_CORE_SOURCES
    Analyzer.cpp
    Analyzer.h
    Benchmark.cu
    Benchmark.cuh
    D3Q15.cu
    D3Q15.cuh
    D3Q19.cu
    D3Q19.cuh
    Grid.cpp
    Grid.h
    STLLoader.cu
    STLLoader.cuh
    VtkVisual.cpp
    VtkVisual.h
)

# Build one executable from the shared core plus a driver.
function(lbm_add_executable target driver)
    add_executable(${target} ${driver} ${LBM_CORE_SOURCES})
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${VTK_INCLUDE_DIRS}
    )
    target_link_libraries(${target} PRIVATE
        CUDA::cudart
        assimp::assimp
        ${VTK_LIBRARIES}
    )
    vtk_module_autoinit(
        TARGETS ${target}
        MODULES ${VTK_LIBRARIES}
    )
endfunction()

# Quadrotor demonstration: STL geometry, VTK output, and force analysis.
lbm_add_executable(cuda-LBM_CFD main.cu)

# Minimal throughput harness (no STL, no VTK output).
lbm_add_executable(lbm-bench bench.cu)

# The legacy D2Q9 CPU channel demo (main.cpp + D2Q9.cpp) is kept in the tree
# but is not part of the default build; see README for details.
