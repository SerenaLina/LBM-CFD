#include "VtkVisual.h"

Vtk_D2Q9::Vtk_D2Q9(D2Q9& grid) : grid(grid) {
	image->SetDimensions(grid.Nx, grid.Ny, 1);
	image->SetSpacing(1.0, 1.0, 1.0);
	image->SetOrigin(0.0, 0.0, 0.0);
	uxArray->SetName("ux");
	uxArray->SetNumberOfComponents(1);
	uxArray->SetNumberOfTuples(grid.Nx * grid.Ny);

	rhoArray->SetName("rho");
	rhoArray->SetNumberOfComponents(1);
	rhoArray->SetNumberOfTuples(grid.Nx * grid.Ny);

	uyArray->SetName("uy");
	uyArray->SetNumberOfComponents(1);
	uyArray->SetNumberOfTuples(grid.Nx * grid.Ny);

	valArray->SetName("val");
	valArray->SetNumberOfComponents(1);
	valArray->SetNumberOfTuples(grid.Nx * grid.Ny);

}

void Vtk_D2Q9::Draw(int step) {
    int n = grid.Nx * grid.Ny;

    for (int i = 0; i < n; i++) {
        rhoArray->SetValue(i, grid.rho_time[i]);
        uxArray->SetValue(i, grid.ux_time[i]);
        uyArray->SetValue(i, grid.uy_time[i]);
        valArray->SetValue(i, grid.vorticity[i]);
    }

    image->GetPointData()->AddArray(rhoArray);
    image->GetPointData()->AddArray(uxArray);
    image->GetPointData()->AddArray(uyArray);
    image->GetPointData()->AddArray(valArray);

    std::ostringstream filename;
    filename << "D:/projects/LBM-CFD/rho_"
        << std::setw(6) << std::setfill('0') << step
        << ".vti";

    writer->SetFileName(filename.str().c_str());
    writer->SetInputData(image);

    int result = writer->Write();

    std::cout << "Step: " << step
        << ", Write result: " << result
        << ", File: " << filename.str() << '\n';
}