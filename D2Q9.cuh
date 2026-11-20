#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstddef>

#define NUM_FUNCTION 9
#define MAX_STEPS 30000

#define CUDA_CHECK(call) do {                                      \
    cudaError_t err = (call);                                      \
    if (err != cudaSuccess) {                                      \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n",          \
                     __FILE__, __LINE__, cudaGetErrorString(err)); \
        std::exit(EXIT_FAILURE);                                   \
    }                                                              \
} while (0)

class D2Q9 {
public:
    struct e {
        short x;
        short y;
    };

    int Nx;
    int Ny;
    float r;
    float init_ux;
    float init_uy;
    float init_rho;
    float* fx_field;
    float* fy_field;
    float* d_fx_field;
    float* d_fy_field;
    float* f;
    float* f_next;
    float* rho;
    float* ux;
    float* uy;
    bool* solid;
    float* f_eq;
    float* rho_time;
    float* ux_time;
    float* uy_time;
    float* f_sh;
    bool glb_f;
    float ux_in;
    float uy_in;
    float* vorticity;
    e e_i[NUM_FUNCTION]{};
    float w_i[NUM_FUNCTION]{};

    D2Q9(int Nx, int Ny, float r, float init_ux, float init_uy,
         float init_rho, float* fx_field, float* fy_field,
         bool glb_f, float ux_in, float uy_in);
    ~D2Q9();

    D2Q9(const D2Q9&) = delete;
    D2Q9& operator=(const D2Q9&) = delete;

    void step();

private:
    void initialize_ptr();
    void initialize();
    void CalculateVorticity();
};
