#include "D2Q9.cuh"
#include "VtkVisual.h"
#include <iostream>



int main() {
	int Nx = 1201;
	int Ny = 301;
	float r = 0.556;
	float init_ux = 0.0f;
	float init_uy = 0.0f;
	const size_t cells =
		static_cast<size_t>(Nx) * static_cast<size_t>(Ny);
	std::vector<float> Fx(cells, 0.0f);
	std::vector<float> Fy(cells, 0.0f);
	std::vector<unsigned char> h_solid(cells, 0);
	bool glb_f = false;
	float ux_in = 0.05f;
	float uy_in = 0.0f;
	float init_rho = 1.0f;
	D2Q9 grid(Nx, Ny, r, init_ux, init_uy,init_rho, Fx.data(), Fy.data(), glb_f, ux_in, uy_in);
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (y == 0 || y == Ny - 1) {
				h_solid[static_cast<size_t>(y) * Nx + x] = 1;
			}
		}
	}

	int D = 30;
	int R = D / 2;

	int cx = 300;
	int cy = 50;

	for (int y = cy - R; y <= cy + R; y++) {
		for (int x = cx - R; x <= cx + R; x++) {
			int dx = x - cx;
			int dy = y - cy;

			if (dx * dx + dy * dy <= R * R) {
				h_solid[static_cast<size_t>(y) * Nx + x] = 1;
			}
		}
	}

	CUDA_CHECK(cudaMemcpy(
		grid.solid,
		h_solid.data(),
		cells * sizeof(unsigned char),
		cudaMemcpyHostToDevice));
	Vtk_D2Q9 v(grid);

	for (int step = 1; step <= MAX_STEPS; step++) {
		grid.step();
		if (step % 500 == 0) {
			v.Draw(step);
		}
	}

	return 0;
}
