#pragma once
#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class Analyzer {
public:
    struct Probe {
        int set_index = 0;
        int probe_index = 0;
        std::array<double, 3> coordinate{};

        std::vector<std::string> raw_headers;
        std::vector<std::vector<double>> raw_columns;
        std::vector<int> steps;
        std::vector<double> vorticity_peak;
        std::vector<double> local_rotation_strength;
        std::vector<double> q_positive_fraction;
        std::vector<double> wake_velocity_deficit;
        std::vector<double> incoming_flow_disturbance;
        std::vector<double> shedding_frequency;
        std::vector<double> shedding_amplitude;
        std::vector<double> shedding_strength;
        std::vector<double> strouhal_number;
        std::vector<double> drag_x;
        std::vector<double> drag_y;
        std::vector<double> drag_z;
    };

    struct ProbeSet {
        std::array<Probe*, 4> probes{};
    };

    struct FieldFrame {
        int step = 0;
        int dimensions[3] = { 0, 0, 0 };

        std::vector<float> ux;
        std::vector<float> uy;
        std::vector<float> uz;
        std::vector<float> omega_x;
        std::vector<float> omega_y;
        std::vector<float> omega_z;
        std::vector<float> vorticity;
        std::vector<float> rho;
        std::vector<unsigned char> solid;
    };

    explicit Analyzer(
        const std::string& directory,
        std::function<void()> wait_for_writes = {}
    );

    void analyze();

    std::string directory;
    std::function<void()> wait_for_writes;
    std::vector<FieldFrame> fields;
    std::vector<std::unique_ptr<Probe>> probes;
    std::vector<ProbeSet> probe_sets;

private:
    void ReadAll();
    void ReadCsv(const std::string& path);
    void ReadVti(const std::string& path);
};
