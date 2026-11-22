#include "VtkVisual.h"
#include "D2Q9.cuh"
#include "D3Q15.cuh"
#include "D3Q19.cuh"
#include <vtkImageData.h>
#include <vtkPointData.h>
#include <vtkFloatArray.h>
#include <vtkNew.h>
#include <vtkXMLImageDataWriter.h>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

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
    vtkNew<vtkXMLImageDataWriter> writer;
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


Vtk_D3Q15::Vtk_D3Q15(D3Q15& grid) : grid(grid), impl(new Impl) {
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

Vtk_D3Q19::Vtk_D3Q19(D3Q19& grid) : grid(grid), impl(new Impl) {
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

Vtk_D2Q9::~Vtk_D2Q9() { delete impl; }
Vtk_D3Q15::~Vtk_D3Q15() { delete impl; }
Vtk_D3Q19::~Vtk_D3Q19() { delete impl; }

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
