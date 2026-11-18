#include "D2Q9.h"
#include "VtkVisual.h"
int main() {

	int Nx = 17;
	int Ny = 17;
	float r = 0.8;
	float init_ux = 0.0f;
	float init_uy = 0.0f;
	float Fx = 0.000006f;
	float init_rho = 1.0f;
	bool ext_f = true;
	D2Q9 grid = D2Q9(Nx, Ny, r, init_ux, init_uy,init_rho, Fx, ext_f);
	// test: Poiseuille stream
	// boundary
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (y == 0 || y == Ny - 1) {
				grid.solid[y * Nx + x] = true;
			}
		}
	}
	Vtk_D2Q9 v = Vtk_D2Q9(grid);
	
	// main time step
	for (int t = 0;t <= MAX_STEPS;t++) {
		grid.step();
	}

	v.Draw();

	return 0;
}