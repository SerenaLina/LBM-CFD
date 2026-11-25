# CMakeList.txt: 顶层 CMake 项目文件，在此处执行全局配置
# 并包含子项目。
#
cmake_minimum_required (VERSION 3.10)


# 如果支持，请为 MSVC 编译器启用热重载。
if (POLICY CMP0141)
  cmake_policy(SET CMP0141 NEW)
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<IF:$<AND:$<C_COMPILER_ID:MSVC>,$<CXX_COMPILER_ID:MSVC>>,$<$<CONFIG:Debug,RelWithDebInfo>:EditAndContinue>,$<$<CONFIG:Debug,RelWithDebInfo>:ProgramDatabase>>")
endif()
if (POLICY CMP0074)
  cmake_policy(SET CMP0074 NEW)
endif()
set(CUDAToolkit_ROOT
    "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2"
)
set(CMAKE_CUDA_COMPILER
    "${CUDAToolkit_ROOT}/bin/nvcc.exe"
)

# Make CUDA headers visible to both CMake-generated IntelliSense and targets
# that include D2Q9.cuh through a host-compiled source file.
set(CUDA_INCLUDE_DIR "${CUDAToolkit_ROOT}/include")
include_directories(
    "${CUDA_INCLUDE_DIR}"
    "${CUDA_INCLUDE_DIR}/cccl"
)


project ("LBM-CFD" LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

find_package(VTK REQUIRED COMPONENTS
    CommonCore
    CommonDataModel
    IOXML
)

find_package(assimp CONFIG REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_CUDA_ARCHITECTURES 89)


add_executable("CXX-LBM-CFD" main.cpp "D2Q9.h" "D2Q9.cpp" "VtkVisual.h" "VtkVisual.cpp" "Analyzer.h" "Analyzer.cpp")
add_executable("cuda-LBM_CFD" main.cu "D3Q19.cu" "D3Q19.cuh" "Benchmark.cu" "Benchmark.cuh" "D3Q15.cu" "D3Q15.cuh" "VtkVisual.cpp" "VtkVisual.h" "STLLoader.cuh" "STLLoader.cu" "Analyzer.h" "Analyzer.cpp" "Grid.h" "Grid.cpp")

# Make the CUDA headers visible to Visual Studio IntelliSense as well as nvcc.
target_include_directories(cuda-LBM_CFD PRIVATE
    "${CUDA_INCLUDE_DIR}"
    "${CUDA_INCLUDE_DIR}/cccl"
    ${VTK_INCLUDE_DIRS}
)
target_link_libraries("cuda-LBM_CFD" PRIVATE CUDA::cudart assimp::assimp)

target_include_directories(CXX-LBM-CFD PRIVATE
    ${VTK_INCLUDE_DIRS}
)


target_compile_definitions(cuda-LBM_CFD PRIVATE CUDA_LBM_CFD)

target_link_libraries("CXX-LBM-CFD" PRIVATE
    ${VTK_LIBRARIES}
)

target_link_libraries("cuda-LBM_CFD" PRIVATE
    ${VTK_LIBRARIES}
)

vtk_module_autoinit(
    TARGETS CXX-LBM-CFD cuda-LBM_CFD
    MODULES ${VTK_LIBRARIES}
)
