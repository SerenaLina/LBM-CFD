#include "VtkVisual.h"
#include "D2Q9.cuh"
#include "D3Q15.cuh"
#include "D3Q19.cuh"
#include "Benchmark.cuh"
#include <vtkImageData.h>
#include <vtkPointData.h>
#include <vtkFloatArray.h>
#include <vtkNew.h>
#include <vtkXMLImageDataWriter.h>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace {

struct D3Q19Snapshot {
    int step = 0;
    int dimensions[3] = { 0, 0, 0 };

    std::vector<float> ux;
    std::vector<float> uy;
    std::vector<float> uz;
    std::vector<float> rho;
    std::vector<float> omegaX;
    std::vector<float> omegaY;
    std::vector<float> omegaZ;
    std::vector<float> vorticity;
    std::vector<unsigned char> solid;
    std::vector<lbm::benchmark::Benchmark::Probe> probes;
};

class D3Q19AsyncWriter {
public:
    explicit D3Q19AsyncWriter(
        std::size_t max_queue = 16,
        std::size_t consumer_count = 4
    ) : max_queue_(max_queue), consumer_count_(consumer_count) {
    }

    ~D3Q19AsyncWriter() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        queue_ready_.notify_all();
        queue_space_.notify_all();
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    void Submit(D3Q19Snapshot&& snapshot) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!started_) {
            for (std::size_t i = 0; i < consumer_count_; i++) {
                workers_.emplace_back(&D3Q19AsyncWriter::Run, this);
            }
            started_ = true;
        }

        queue_space_.wait(lock, [this] {
            return stopping_ || queue_.size() < max_queue_;
        });
        if (stopping_) {
            return;
        }

        queue_.push_back(std::move(snapshot));
        queue_ready_.notify_all();
    }

    void Wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        drained_.wait(lock, [this] {
            return queue_.empty() && active_writers_ == 0;
        });
    }

private:
    void Run() {
        while (true) {
            D3Q19Snapshot snapshot;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                queue_ready_.wait(lock, [this] {
                    return stopping_ || !queue_.empty();
                });
                if (queue_.empty()) {
                    break;
                }

                snapshot = std::move(queue_.front());
                queue_.pop_front();
                active_writers_++;
                queue_space_.notify_one();
            }

            WriteSnapshot(snapshot);

            {
                std::lock_guard<std::mutex> lock(mutex_);
                active_writers_--;
                if (queue_.empty() && active_writers_ == 0) {
                    drained_.notify_all();
                }
            }
        }

        std::lock_guard<std::mutex> lock(mutex_);
        if (queue_.empty() && active_writers_ == 0) {
            drained_.notify_all();
        }
    }

    void WriteSnapshot(const D3Q19Snapshot& snapshot);

    std::mutex mutex_;
    std::condition_variable queue_ready_;
    std::condition_variable queue_space_;
    std::condition_variable drained_;
    std::deque<D3Q19Snapshot> queue_;
    std::vector<std::thread> workers_;
    std::size_t max_queue_;
    std::size_t consumer_count_;
    bool started_ = false;
    bool stopping_ = false;
    std::size_t active_writers_ = 0;
};

void D3Q19AsyncWriter::WriteSnapshot(const D3Q19Snapshot& snapshot) {
    const int n =
        snapshot.dimensions[0]
        * snapshot.dimensions[1]
        * snapshot.dimensions[2];

    std::filesystem::create_directories("D:/projects/LBM-CFD/output");

    vtkNew<vtkImageData> image;
    vtkNew<vtkFloatArray> valArray;
    vtkNew<vtkFloatArray> uxArray;
    vtkNew<vtkFloatArray> uyArray;
    vtkNew<vtkFloatArray> uzArray;
    vtkNew<vtkFloatArray> rhoArray;
    vtkNew<vtkFloatArray> omegaXArray;
    vtkNew<vtkFloatArray> omegaYArray;
    vtkNew<vtkFloatArray> omegaZArray;
    vtkNew<vtkFloatArray> velocityArray;
    vtkNew<vtkFloatArray> omegaArray;
    vtkNew<vtkFloatArray> solidArray;
    vtkNew<vtkXMLImageDataWriter> writer;

    image->SetDimensions(
        snapshot.dimensions[0],
        snapshot.dimensions[1],
        snapshot.dimensions[2]);
    image->SetSpacing(1.0, 1.0, 1.0);
    image->SetOrigin(0.0, 0.0, 0.0);

    valArray->SetName("vorticity");
    valArray->SetNumberOfComponents(1);
    valArray->SetNumberOfTuples(n);

    uxArray->SetName("ux");
    uyArray->SetName("uy");
    uzArray->SetName("uz");
    rhoArray->SetName("rho");
    omegaXArray->SetName("omega_x");
    omegaYArray->SetName("omega_y");
    omegaZArray->SetName("omega_z");
    velocityArray->SetName("velocity");
    omegaArray->SetName("omega");
    solidArray->SetName("solid");

    uxArray->SetNumberOfComponents(1);
    uyArray->SetNumberOfComponents(1);
    uzArray->SetNumberOfComponents(1);
    rhoArray->SetNumberOfComponents(1);
    omegaXArray->SetNumberOfComponents(1);
    omegaYArray->SetNumberOfComponents(1);
    omegaZArray->SetNumberOfComponents(1);
    velocityArray->SetNumberOfComponents(3);
    omegaArray->SetNumberOfComponents(3);
    solidArray->SetNumberOfComponents(1);

    uxArray->SetNumberOfTuples(n);
    uyArray->SetNumberOfTuples(n);
    uzArray->SetNumberOfTuples(n);
    rhoArray->SetNumberOfTuples(n);
    omegaXArray->SetNumberOfTuples(n);
    omegaYArray->SetNumberOfTuples(n);
    omegaZArray->SetNumberOfTuples(n);
    velocityArray->SetNumberOfTuples(n);
    omegaArray->SetNumberOfTuples(n);
    solidArray->SetNumberOfTuples(n);

    for (int i = 0; i < n; i++) {
        valArray->SetValue(i, snapshot.vorticity[i]);
        uxArray->SetValue(i, snapshot.ux[i]);
        uyArray->SetValue(i, snapshot.uy[i]);
        uzArray->SetValue(i, snapshot.uz[i]);
        rhoArray->SetValue(i, snapshot.rho[i]);
        omegaXArray->SetValue(i, snapshot.omegaX[i]);
        omegaYArray->SetValue(i, snapshot.omegaY[i]);
        omegaZArray->SetValue(i, snapshot.omegaZ[i]);
        velocityArray->SetTuple3(
            i, snapshot.ux[i], snapshot.uy[i], snapshot.uz[i]);
        omegaArray->SetTuple3(
            i, snapshot.omegaX[i], snapshot.omegaY[i], snapshot.omegaZ[i]);
        solidArray->SetValue(
            i, static_cast<float>(snapshot.solid[i] != 0));
    }

    vtkPointData* pointData = image->GetPointData();
    pointData->AddArray(valArray);
    pointData->AddArray(uxArray);
    pointData->AddArray(uyArray);
    pointData->AddArray(uzArray);
    pointData->AddArray(rhoArray);
    pointData->AddArray(omegaXArray);
    pointData->AddArray(omegaYArray);
    pointData->AddArray(omegaZArray);
    pointData->AddArray(velocityArray);
    pointData->AddArray(omegaArray);
    pointData->AddArray(solidArray);
    pointData->SetActiveVectors("velocity");

    std::ostringstream filename;
    filename << "D:/projects/LBM-CFD/output/rho_"
        << std::setw(6) << std::setfill('0')
        << snapshot.step << ".vti";

    writer->SetFileName(filename.str().c_str());
    writer->SetInputData(image);
    bool written = writer->Write() != 0;

    std::ostringstream bench_filename;
    bench_filename << "D:/projects/LBM-CFD/output/rho_"
        << std::setw(6) << std::setfill('0')
        << snapshot.step << ".csv";

    if (!snapshot.probes.empty()) {
        std::ofstream output(bench_filename.str());
        output << std::setprecision(9);
        output
            << "probe,step,x,y,z,sample_step,sample_count,valid"
            << ",vorticity_peak,local_rotation_strength"
            << ",q_value,q_min,q_max,q_mean,q_positive_fraction";
        for (int i = 0; i < lbm::benchmark::Benchmark::Q_BINS; i++) {
            output << ",q_bin" << i;
        }
        output
            << ",vortex_cell_count"
            << ",vortex_centroid_x,vortex_centroid_y,vortex_centroid_z"
            << ",vortex_extent_x,vortex_extent_y,vortex_extent_z"
            << ",vortex_spatial_scale,vortex_size,vortex_growth"
            << ",vortex_persistence"
            << ",shedding_frequency,shedding_period,shedding_amplitude"
            << ",shedding_phase,shedding_strength,flow_periodicity"
            << ",strouhal_number,wake_velocity_deficit"
            << ",wake_velocity_deficit_ratio,incoming_flow_disturbance";
        for (int i = 0; i < lbm::benchmark::Benchmark::OCTANTS; i++) {
            output << ",vortex_octant" << i;
        }
        output << '\n';

        for (std::size_t i = 0; i < snapshot.probes.size(); i++) {
            const lbm::benchmark::Benchmark::Probe& probe = snapshot.probes[i];
            const lbm::benchmark::Benchmark::Result& result = probe.result;
            output
                << i << ','
                << snapshot.step << ','
                << probe.coordinate.x << ','
                << probe.coordinate.y << ','
                << probe.coordinate.z << ','
                << result.sample_step << ','
                << result.sample_count << ','
                << (result.valid ? 1 : 0) << ','
                << result.vorticity_peak << ','
                << result.local_rotation_strength << ','
                << result.q_value << ','
                << result.q_min << ','
                << result.q_max << ','
                << result.q_mean << ','
                << result.q_positive_fraction;
            for (int bin = 0; bin < lbm::benchmark::Benchmark::Q_BINS; bin++) {
                output << ',' << result.q_distribution[bin];
            }
            output
                << ',' << result.vortex_cell_count
                << ',' << result.vortex_centroid[0]
                << ',' << result.vortex_centroid[1]
                << ',' << result.vortex_centroid[2]
                << ',' << result.vortex_extent[0]
                << ',' << result.vortex_extent[1]
                << ',' << result.vortex_extent[2]
                << ',' << result.vortex_spatial_scale
                << ',' << result.vortex_size
                << ',' << result.vortex_growth
                << ',' << result.vortex_persistence
                << ',' << result.shedding_frequency
                << ',' << result.shedding_period
                << ',' << result.shedding_amplitude
                << ',' << result.shedding_phase
                << ',' << result.shedding_strength
                << ',' << result.flow_periodicity
                << ',' << result.strouhal_number
                << ',' << result.wake_velocity_deficit
                << ',' << result.wake_velocity_deficit_ratio
                << ',' << result.incoming_flow_disturbance;
            for (int octant = 0; octant < lbm::benchmark::Benchmark::OCTANTS; octant++) {
                output << ',' << result.vortex_octants[octant];
            }
            output << '\n';
        }
    }

    std::cout << "Step: " << snapshot.step
        << ", Write result: " << (written ? 1 : 0)
        << ", File: " << filename.str() << '\n';
}

}

struct Vtk_D2Q9::Impl {
    vtkNew<vtkImageData> image;
    vtkNew<vtkFloatArray> valArray;
    vtkNew<vtkFloatArray> uxArray;
    vtkNew<vtkXMLImageDataWriter> writer;
};

struct Vtk_D3Q15::Impl {
    vtkNew<vtkImageData> image;
    vtkNew<vtkFloatArray> valArray;
    vtkNew<vtkFloatArray> uxArray;
    vtkNew<vtkFloatArray> uyArray;
    vtkNew<vtkFloatArray> uzArray;
    vtkNew<vtkFloatArray> omegaXArray;
    vtkNew<vtkFloatArray> omegaYArray;
    vtkNew<vtkFloatArray> omegaZArray;
    vtkNew<vtkFloatArray> velocityArray;
    vtkNew<vtkFloatArray> omegaArray;
    vtkNew<vtkXMLImageDataWriter> writer;
};


struct Vtk_D3Q19::Impl {
    vtkNew<vtkImageData> image;
    vtkNew<vtkFloatArray> valArray;
    vtkNew<vtkFloatArray> uxArray;
    vtkNew<vtkFloatArray> uyArray;
    vtkNew<vtkFloatArray> uzArray;
    vtkNew<vtkFloatArray> omegaXArray;
    vtkNew<vtkFloatArray> omegaYArray;
    vtkNew<vtkFloatArray> omegaZArray;
    vtkNew<vtkFloatArray> velocityArray;
    vtkNew<vtkFloatArray> omegaArray;
    vtkNew<vtkFloatArray> solidArray;
    vtkNew<vtkXMLImageDataWriter> writer;
    std::unique_ptr<D3Q19AsyncWriter> async_writer;
};

Vtk_D2Q9::Vtk_D2Q9(D2Q9& grid) : grid(grid), impl(new Impl) {
    impl->image->SetDimensions(grid.Nx, grid.Ny, 1);
    impl->image->SetSpacing(1.0, 1.0, 1.0);
    impl->image->SetOrigin(0.0, 0.0, 0.0);
    impl->valArray->SetName("vorticity");
    impl->valArray->SetNumberOfComponents(1);
    impl->valArray->SetNumberOfTuples(grid.Nx * grid.Ny);
    impl->uxArray->SetName("ux");
    impl->uxArray->SetNumberOfComponents(1);
    impl->uxArray->SetNumberOfTuples(grid.Nx * grid.Ny);
}


Vtk_D3Q15::Vtk_D3Q15(lbm::d3q15::D3Q15& grid) : grid(grid), impl(new Impl) {
    int n = grid.Nx * grid.Ny * grid.Nz;

    impl->image->SetDimensions(grid.Nx, grid.Ny, grid.Nz);
    impl->image->SetSpacing(1.0, 1.0, 1.0);
    impl->image->SetOrigin(0.0, 0.0, 0.0);

    impl->valArray->SetName("vorticity");
    impl->valArray->SetNumberOfComponents(1);
    impl->valArray->SetNumberOfTuples(n);

    impl->uxArray->SetName("ux");
    impl->uyArray->SetName("uy");
    impl->uzArray->SetName("uz");

    impl->uxArray->SetNumberOfComponents(1);
    impl->uyArray->SetNumberOfComponents(1);
    impl->uzArray->SetNumberOfComponents(1);

    impl->uxArray->SetNumberOfTuples(n);
    impl->uyArray->SetNumberOfTuples(n);
    impl->uzArray->SetNumberOfTuples(n);

    impl->omegaXArray->SetName("omega_x");
    impl->omegaYArray->SetName("omega_y");
    impl->omegaZArray->SetName("omega_z");

    impl->omegaXArray->SetNumberOfComponents(1);
    impl->omegaYArray->SetNumberOfComponents(1);
    impl->omegaZArray->SetNumberOfComponents(1);

    impl->omegaXArray->SetNumberOfTuples(n);
    impl->omegaYArray->SetNumberOfTuples(n);
    impl->omegaZArray->SetNumberOfTuples(n);

    impl->velocityArray->SetName("velocity");
    impl->velocityArray->SetNumberOfComponents(3);
    impl->velocityArray->SetNumberOfTuples(n);

    impl->omegaArray->SetName("omega");
    impl->omegaArray->SetNumberOfComponents(3);
    impl->omegaArray->SetNumberOfTuples(n);
}

Vtk_D3Q19::Vtk_D3Q19(lbm::d3q19::D3Q19& grid)
    : grid(grid), benchmark(nullptr), impl(new Impl) {
    int n = grid.Nx * grid.Ny * grid.Nz;

    impl->image->SetDimensions(grid.Nx, grid.Ny, grid.Nz);
    impl->image->SetSpacing(1.0, 1.0, 1.0);
    impl->image->SetOrigin(0.0, 0.0, 0.0);

    impl->valArray->SetName("vorticity");
    impl->valArray->SetNumberOfComponents(1);
    impl->valArray->SetNumberOfTuples(n);

    impl->uxArray->SetName("ux");
    impl->uyArray->SetName("uy");
    impl->uzArray->SetName("uz");

    impl->uxArray->SetNumberOfComponents(1);
    impl->uyArray->SetNumberOfComponents(1);
    impl->uzArray->SetNumberOfComponents(1);

    impl->uxArray->SetNumberOfTuples(n);
    impl->uyArray->SetNumberOfTuples(n);
    impl->uzArray->SetNumberOfTuples(n);

    impl->omegaXArray->SetName("omega_x");
    impl->omegaYArray->SetName("omega_y");
    impl->omegaZArray->SetName("omega_z");

    impl->omegaXArray->SetNumberOfComponents(1);
    impl->omegaYArray->SetNumberOfComponents(1);
    impl->omegaZArray->SetNumberOfComponents(1);

    impl->omegaXArray->SetNumberOfTuples(n);
    impl->omegaYArray->SetNumberOfTuples(n);
    impl->omegaZArray->SetNumberOfTuples(n);

    impl->velocityArray->SetName("velocity");
    impl->velocityArray->SetNumberOfComponents(3);
    impl->velocityArray->SetNumberOfTuples(n);

    impl->omegaArray->SetName("omega");
    impl->omegaArray->SetNumberOfComponents(3);
    impl->omegaArray->SetNumberOfTuples(n);

    impl->solidArray->SetName("solid");
    impl->solidArray->SetNumberOfComponents(1);
    impl->solidArray->SetNumberOfTuples(n);
    impl->async_writer = std::make_unique<D3Q19AsyncWriter>(4,1);
}

Vtk_D3Q19::Vtk_D3Q19(lbm::benchmark::Benchmark& grid)
    : Vtk_D3Q19(static_cast<lbm::d3q19::D3Q19&>(grid)) {
    benchmark = &grid;
}

Vtk_D2Q9::~Vtk_D2Q9() { delete impl; }
Vtk_D3Q15::~Vtk_D3Q15() { delete impl; }
Vtk_D3Q19::~Vtk_D3Q19() { delete impl; }

void Vtk_D3Q19::Wait() {
    if (impl->async_writer) {
        impl->async_writer->Wait();
    }
}

void Vtk_D2Q9::Draw(int step) {
    const int n = grid.Nx * grid.Ny;
    std::vector<float> h_ux(static_cast<size_t>(n));
    CUDA_CHECK(cudaMemcpy(
        h_ux.data(),
        grid.ux_time,
        static_cast<size_t>(n) * sizeof(float),
        cudaMemcpyDeviceToHost));

    for (int i = 0; i < n; ++i) {
        impl->uxArray->SetValue(i, h_ux[static_cast<size_t>(i)]);
        impl->valArray->SetValue(i, grid.vorticity[i]);
    }

    impl->image->GetPointData()->AddArray(impl->valArray);
    impl->image->GetPointData()->AddArray(impl->uxArray);
    std::ostringstream filename;
    filename << "D:/projects/LBM-CFD/output/rho_" << std::setw(6) << std::setfill('0') << step << ".vti";
    impl->writer->SetFileName(filename.str().c_str());
    impl->writer->SetInputData(impl->image);
    std::cout << "Step: " << step << ", Write result: " << impl->writer->Write() << ", File: " << filename.str() << '\n';
}


void Vtk_D3Q15::Draw(int step) {
    const int n = grid.Nx * grid.Ny * grid.Nz;

    std::vector<float> h_ux(n);
    std::vector<float> h_uy(n);
    std::vector<float> h_uz(n);

    CUDA_CHECK(cudaMemcpy(
        h_ux.data(), grid.ux_time,
        n * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        h_uy.data(), grid.uy_time,
        n * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        h_uz.data(), grid.uz_time,
        n * sizeof(float), cudaMemcpyDeviceToHost));

    for (int i = 0; i < n; ++i) {

        float ux = h_ux[i];
        float uy = h_uy[i];
        float uz = h_uz[i];

        impl->uxArray->SetValue(i, ux);
        impl->uyArray->SetValue(i, uy);
        impl->uzArray->SetValue(i, uz);

        impl->omegaXArray->SetValue(i, grid.omega_x[i]);
        impl->omegaYArray->SetValue(i, grid.omega_y[i]);
        impl->omegaZArray->SetValue(i, grid.omega_z[i]);

        impl->velocityArray->SetTuple3(i, ux, uy, uz);

        impl->valArray->SetValue(i, grid.vorticity[i]);

        impl->omegaArray->SetTuple3(
            i,
            grid.omega_x[i],
            grid.omega_y[i],
            grid.omega_z[i]
        );
    }

    auto* pointData = impl->image->GetPointData();

    pointData->AddArray(impl->valArray);
    pointData->AddArray(impl->uxArray);
    pointData->AddArray(impl->uyArray);
    pointData->AddArray(impl->uzArray);
    pointData->AddArray(impl->omegaXArray);
    pointData->AddArray(impl->omegaYArray);
    pointData->AddArray(impl->omegaZArray);
    pointData->AddArray(impl->velocityArray);
    pointData->AddArray(impl->omegaArray);

    pointData->SetActiveVectors("velocity");

    std::ostringstream filename;

    filename << "D:/projects/LBM-CFD/output/rho_"
        << std::setw(6) << std::setfill('0')
        << step << ".vti";

    impl->writer->SetFileName(filename.str().c_str());
    impl->writer->SetInputData(impl->image);

    std::cout << "Step: " << step
        << ", Write result: " << impl->writer->Write()
        << ", File: " << filename.str() << '\n';
}

void Vtk_D3Q19::Draw(int step) {
    const int n = grid.Nx * grid.Ny * grid.Nz;

    D3Q19Snapshot snapshot;
    snapshot.step = step;
    snapshot.dimensions[0] = grid.Nx;
    snapshot.dimensions[1] = grid.Ny;
    snapshot.dimensions[2] = grid.Nz;

    snapshot.ux.resize(n);
    snapshot.uy.resize(n);
    snapshot.uz.resize(n);
    snapshot.rho.resize(n);
    snapshot.solid.resize(n);
    snapshot.omegaX.assign(grid.omega_x, grid.omega_x + n);
    snapshot.omegaY.assign(grid.omega_y, grid.omega_y + n);
    snapshot.omegaZ.assign(grid.omega_z, grid.omega_z + n);
    snapshot.vorticity.assign(grid.vorticity, grid.vorticity + n);

    CUDA_CHECK(cudaMemcpy(
        snapshot.ux.data(), grid.ux_time,
        n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        snapshot.uy.data(), grid.uy_time,
        n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        snapshot.uz.data(), grid.uz_time,
        n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        snapshot.rho.data(), grid.rho_time,
        n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        snapshot.solid.data(), grid.solid,
        n * sizeof(bool), cudaMemcpyDeviceToHost));

    if (benchmark != nullptr) {
        snapshot.probes = benchmark->probes;
    }

    impl->async_writer->Submit(std::move(snapshot));
}
