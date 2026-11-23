#pragma once
#include "D3Q19.cuh"
#include <vector>

class STLLoader;

class Benchmark : public D3Q19 {
public:
    static constexpr int HISTORY_SIZE = 256;
    static constexpr int Q_BINS = 8;
    static constexpr int OCTANTS = 8;
    static constexpr int NEIGHBOR_RADIUS = 3;

    struct Vector3 {
        float x;
        float y;
        float z;
    };

    struct Result {
        int sample_step;
        int sample_count;
        bool valid;

        float vorticity_peak;
        float local_rotation_strength;

        float q_value;
        float q_min;
        float q_max;
        float q_mean;
        float q_positive_fraction;
        float q_distribution[Q_BINS];

        int vortex_cell_count;
        int vortex_octants[OCTANTS];
        float vortex_centroid[3];
        float vortex_extent[3];
        float vortex_spatial_scale;
        float vortex_size;
        float vortex_growth;
        int vortex_persistence;

        float shedding_frequency;
        float shedding_period;
        float shedding_amplitude;
        float shedding_phase;
        float shedding_strength;
        float flow_periodicity;

        float strouhal_number;
        float wake_velocity_deficit;
        float wake_velocity_deficit_ratio;
        float incoming_flow_disturbance;
    };

    class Probe {
    public:
        Vector3 coordinate;
        Result result;

        float shedding_history[HISTORY_SIZE];
        float scale_history[HISTORY_SIZE];
        int history_count;
        int history_head;
        int vortex_persistence;
    };

    std::vector<Probe> probes;

    Benchmark(
        int Nx,
        int Ny,
        int Nz,
        float r,
        float init_ux,
        float init_uy,
        float init_uz,
        float init_rho,
        float* fx_field,
        float* fy_field,
        float* fz_field,
        bool glb_f,
        float ux_in,
        float uy_in,
        float uz_in,
        STLLoader& loader,
        float characteristic_length = 1.0f
    );
    ~Benchmark();

    Benchmark(const Benchmark&) = delete;
    Benchmark& operator=(const Benchmark&) = delete;

    void step();

    void SetReferenceVelocity(float ux, float uy, float uz);
    void SetCharacteristicLength(float length);
    void SetSheddingAxis(int axis);

    int GetCurrentStep() const;

private:
    void RegisterProbes();
    void Collect();

    Probe* d_probes;
    int current_step;
    int shedding_axis;
    float characteristic_length;
    float reference_ux;
    float reference_uy;
    float reference_uz;
};

void MakeQuadrotorProbes(const STLLoader& loader, Benchmark& benchmark);
