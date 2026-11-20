#include "VtkVisual.h"
#include "D2Q9.cuh"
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

Vtk_D2Q9::~Vtk_D2Q9() { delete impl; }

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
