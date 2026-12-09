// Throughput benchmark for the D3Q19 CUDA solver.
//
// This driver only measures the time spent in D3Q19::step(). It does not
// change the solver, the collision model, or the boundary conditions.

#include "Grid.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

struct Options {
    int nx = 128;
    int ny = 128;
    int nz = 128;
    int steps = 200;
    int warmup = 10;
    float r = 0.505f;
    float u_in = 0.05f;
    float rho = 1.0f;
};

void PrintUsage(const char* program) {
    std::printf(
        "Usage: %s [options]\n"
        "  --nx N          grid size in x (default 128)\n"
        "  --ny N          grid size in y (default 128)\n"
        "  --nz N          grid size in z (default 128)\n"
        "  --steps N       timed steps (default 200)\n"
        "  --warmup N      untimed warm-up steps (default 10)\n"
        "  --r VALUE       relaxation parameter (default 0.505)\n"
        "  --u-in VALUE    inlet velocity in lattice units (default 0.05)\n"
        "  --rho VALUE     initial density (default 1.0)\n"
        "  -h, --help      print this message\n",
        program);
}

bool ReadInt(int argc, char** argv, int& index, int& value) {
    if (index + 1 >= argc) {
        return false;
    }
    char* end = nullptr;
    const long parsed = std::strtol(argv[++index], &end, 10);
    if (end == argv[index] || *end != '\0') {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

bool ReadFloat(int argc, char** argv, int& index, float& value) {
    if (index + 1 >= argc) {
        return false;
    }
    char* end = nullptr;
    const float parsed = std::strtof(argv[++index], &end);
    if (end == argv[index] || *end != '\0') {
        return false;
    }
    value = parsed;
    return true;
}

bool ParseOptions(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0) {
            PrintUsage(argv[0]);
            return false;
        }
        if (std::strcmp(arg, "--nx") == 0 && ReadInt(argc, argv, i, options.nx)) {
            continue;
        }
        if (std::strcmp(arg, "--ny") == 0 && ReadInt(argc, argv, i, options.ny)) {
            continue;
        }
        if (std::strcmp(arg, "--nz") == 0 && ReadInt(argc, argv, i, options.nz)) {
            continue;
        }
        if (std::strcmp(arg, "--steps") == 0 && ReadInt(argc, argv, i, options.steps)) {
            continue;
        }
        if (std::strcmp(arg, "--warmup") == 0 && ReadInt(argc, argv, i, options.warmup)) {
            continue;
        }
        if (std::strcmp(arg, "--r") == 0 && ReadFloat(argc, argv, i, options.r)) {
            continue;
        }
        if (std::strcmp(arg, "--u-in") == 0 && ReadFloat(argc, argv, i, options.u_in)) {
            continue;
        }
        if (std::strcmp(arg, "--rho") == 0 && ReadFloat(argc, argv, i, options.rho)) {
            continue;
        }
        std::fprintf(stderr, "Unknown or malformed option: %s\n", arg);
        PrintUsage(argv[0]);
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!ParseOptions(argc, argv, options)) {
        return 1;
    }
    if (options.nx <= 0 || options.ny <= 0 || options.nz <= 0
        || options.steps <= 0 || options.warmup < 0) {
        std::fprintf(stderr, "Grid sizes and steps must be positive.\n");
        return 1;
    }

    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) {
        std::fprintf(stderr, "No usable CUDA device found.\n");
        return 1;
    }

    const double cells =
        static_cast<double>(options.nx) * options.ny * options.nz;

    lbm::GridConfig config;
    config.Nx = options.nx;
    config.Ny = options.ny;
    config.Nz = options.nz;
    config.r = options.r;
    config.init_rho = options.rho;
    config.ux_in = options.u_in;
    config.max_steps = options.steps;
    config.glb_f = false;

    lbm::Grid grid(lbm::GridType::D3Q19, std::move(config));

    std::printf("LBM-CFD D3Q19 benchmark\n");
    std::printf("device: %s\n", properties.name);
    std::printf("grid:   %d x %d x %d (%.0f cells)\n",
        options.nx, options.ny, options.nz, cells);
    std::printf("steps:  %d timed, %d warm-up\n", options.steps, options.warmup);

    grid.Initialize();
    for (int step = 0; step < options.warmup; ++step) {
        grid.step();
    }
    cudaDeviceSynchronize();

    const auto start = std::chrono::steady_clock::now();
    for (int step = 0; step < options.steps; ++step) {
        grid.step();
    }
    cudaDeviceSynchronize();
    const auto end = std::chrono::steady_clock::now();

    const double seconds =
        std::chrono::duration<double>(end - start).count();
    const double mlups = cells * options.steps / seconds / 1.0e6;
    const double milliseconds_per_step = seconds * 1.0e3 / options.steps;

    std::printf("time:   %.3f s\n", seconds);
    std::printf("result: %.2f MLUPS (%.3f ms/step)\n", mlups, milliseconds_per_step);
    return 0;
}
