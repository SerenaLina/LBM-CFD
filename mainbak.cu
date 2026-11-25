#include "D3Q15.cuh"
#include "D3Q19.cuh"
#include "VtkVisual.h"
#include <iostream>

#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>



int main() {
	int Nx = 101;
	int Ny = 50;
	int Nz = 50;
	float r = 0.507f;
	float init_ux = 0.0f;
	float init_uy = 0.0f;
	float init_uz = 0.0f;
	const size_t cells =
		static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
	std::vector<float> Fx(cells, 0.0f);
	std::vector<float> Fy(cells, 0.0f);
	std::vector<float> Fz(cells, 0.0f);
	std::vector<unsigned char> h_solid(cells, 0);
	bool glb_f = false;
	float ux_in = 0.05f;
	float uy_in = 0.0f;
	float uz_in = 0.0f;
	float init_rho = 1.0f;
	lbm::d3q19::D3Q19 grid(Nx, Ny,Nz, r, init_ux, init_uy,init_uz,init_rho, Fx.data(), Fy.data(),Fz.data(), glb_f, ux_in, uy_in,uz_in);

	for (int z = 0; z < Nz; z++) {
		for (int y = 0; y < Ny; y++) {
			for (int x = 0; x < Nx; x++) {
				const size_t cell =
					(static_cast<size_t>(z) * Ny + y) * Nx + x;

				if (y == 0 || y == Ny - 1 ||
					z == 0 || z == Nz - 1) {
					h_solid[cell] = 1;
				}
			}
		}
	}

	float cx = 30.0f;
	float cy = 20.0f;
	float cz = 25.0f;
	float R = 7.0f;

	for (int z = 0; z < Nz; z++) {
		for (int y = 0; y < Ny; y++) {
			for (int x = 0; x < Nx; x++) {

				const size_t cell =
					(static_cast<size_t>(z) * Ny + y) * Nx + x;

				if (y == 0 || y == Ny - 1 ||
					z == 0 || z == Nz - 1) {
					h_solid[cell] = 1;
				}

				float dx = x - cx;
				float dy = y - cy;
				float dz = z - cz;

				if (dx * dx + dy * dy + dz * dz <= R * R) {
					h_solid[cell] = 1;
				}
			}
		}
	}
	CUDA_CHECK(cudaMemcpy(
		grid.solid,
		h_solid.data(),
		cells * sizeof(unsigned char),
		cudaMemcpyHostToDevice));
	Vtk_D3Q19 v(grid);
	const int max_steps = 300;
	for (int step = 1; step <= max_steps; step++) {
		grid.step();
		if (step % 50 == 0) {
			v.Draw(step);
		}
	}
	return 0;
}
