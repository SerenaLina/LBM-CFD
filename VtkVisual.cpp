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

}

void Vtk_D2Q9::Draw() {
	for (int i = 0; i < grid.Nx * grid.Ny; i++)
	{
		rhoArray->SetValue(i, grid.rho_time[i]);
		uxArray->SetValue(i, grid.ux_time[i]);
	}
	image->GetPointData()->AddArray(rhoArray);
	image->GetPointData()->AddArray(uxArray);
	writer->SetFileName("D:/projects/LBM-CFD/rho.vti");
	writer->SetInputData(image);
	int result = writer->Write();
	std::cout << "Write result = " << result << std::endl;
}