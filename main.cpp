#include "D2Q9.h"
int main() {

	int Nx = 17;
	int Ny = 17;
	float r = 0.8;
	float init_ux = 0.0f;
	float init_uy = 0.0f;
	float Fx = 0.000006f;
	bool ext_f = true;
	D2Q9 grid = D2Q9(Nx, Ny, r, init_ux, init_uy, Fx, ext_f);
	// test: Poiseuille stream
	// boundary
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (y == 0 || y == Ny - 1) {
				grid.solid[y * Nx + x] = true;
			}
		}
	}

	
	// main time step
	for (int t = 0;t <= MAX_STEPS;t++) {
		if (t == 0 || t == 10 || t == 100 || t == 1000 || t == 3000 || t == 5000 || t == 10000) {
			std::cout << "rho area of t = " << t << std::endl;
			for (int y = 0;y < Ny;y++) {
				for (int x = 0;x < Nx;x++) {
					if (t == 0) {
						std::cout << grid.rho[y * Nx + x] << " ";
					}
					else {
						std::cout << grid.rho_time[y * Nx + x] << " ";
					}
				}
				std::cout << std::endl;
			}
			std::cout << std::endl;
			std::cout << "ux area of t = " << t << std::endl;
			for (int y = 0;y < Ny;y++) {
				for (int x = 0;x < Nx;x++) {
					if (t == 0) {
						std::cout << grid.ux[y * Nx + x] << " ";
					}
					else {
						std::cout << grid.ux_time[y * Nx + x] << " ";
					}
				}
				std::cout << std::endl;
			}
		}
		grid.collision();
		// pull stream:get data from the neighbor point.
		grid.stream();
		//update
		grid.update();
	}

	return 0;
}