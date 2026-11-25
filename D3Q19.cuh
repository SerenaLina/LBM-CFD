#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cstddef>

#ifndef CUDA_CHECK
#define CUDA_CHECK(call) do {                                    \
    cudaError_t err = (call);                                    \
    if (err != cudaSuccess) {                                    \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n",      \
                     __FILE__, __LINE__, cudaGetErrorString(err)); \
        std::exit(EXIT_FAILURE);                                 \
    }                                                             \
} while (0)
#endif

#define D3Q19_CUDA_CHECK(call) CUDA_CHECK(call)

namespace lbm::d3q19 {

inline constexpr int kNumDirections = 19;

class D3Q19 {
public:
    struct e {
        short x;
        short y;
        short z;
    };

    int Nx;
    int Ny;
    int Nz;
    float r;
    float init_ux;
    float init_uy;
    float init_uz;
    float init_rho;
    float* fx_field;
    float* fy_field;
    float* fz_field;
    float* d_fx_field;
    float* d_fy_field;
    float* d_fz_field;
    float* f;
    float* f_next;
    float* rho;
    float* ux;
    float* uy;
    float* uz;
    bool* solid;
    float* f_eq;
    float* rho_time;
    float* ux_time;
    float* uy_time;
    float* uz_time;
    float* f_sh;
    bool glb_f;
    float ux_in;
    float uy_in;
    float uz_in;
    float* vorticity;
    float* omega_x;
    float* omega_y;
    float* omega_z;
    e e_i[kNumDirections]{};
    float w_i[kNumDirections]{};

    D3Q19(int Nx, int Ny, int Nz, float r, float init_ux, float init_uy,
        float init_uz, float init_rho, float* fx_field, float* fy_field,
        float* fz_field,
        bool glb_f, float ux_in, float uy_in, float uz_in);
    ~D3Q19();

    D3Q19(const D3Q19&) = delete;
    D3Q19& operator=(const D3Q19&) = delete;

    void step();
    void CalculateVorticity();

    float MeanDragX() const;
    float MeanLiftY() const;
    float MeanLiftZ() const;

private:
    void initialize_ptr();
    void initialize();

    float* d_drag = nullptr;
    float* d_lift_y = nullptr;
    float* d_lift_z = nullptr;
    double drag_sum = 0.0;
    double lift_y_sum = 0.0;
    double lift_z_sum = 0.0;
    long long force_samples = 0;
};

}
