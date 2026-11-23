#include "D3Q19.cuh"
#include "VtkVisual.h"
#include <iostream>
#include "Benchmark.cuh"
#include "Analyzer.h"

#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>
#include "STLLoader.cuh"
int main() {
	int Nx = 101;
	int Ny = 50;
	int Nz = 100;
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
	STLLoader loader("../../../stl/file-1688306177024.stl",2.0f);
	Benchmark grid(Nx, Ny, Nz, r, init_ux, init_uy, init_uz, init_rho, Fx.data(), Fy.data(), Fz.data(), glb_f, ux_in, uy_in, uz_in, loader, 40.0f);
	loader.Draw(grid);
	Vtk_D3Q19 v(grid);
	for (int step = 1; step <= MAX_STEPS; step++) {
		grid.step();
		v.Draw(step);
	}
	Analyzer a("D:/projects/LBM-CFD/output/");
	a.analyze();
	return 0;
}
