#include "D3Q19.cuh"
#include "VtkVisual.h"
#include <iostream>
#include "Benchmark.cuh"
#include "Analyzer.h"
#include "Grid.h"

#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>
#include "STLLoader.cuh"

int main() {
	lbm::GridConfig config;
	config.Nx = 26;
	config.Ny = 10;
	config.Nz = 16;

	config.r = 0.505f;
	config.init_ux = 0.0f;
	config.init_uy = 0.0f;
	config.init_uz = 0.0f;
	config.init_rho = 1.0f;

	config.glb_f = false;

	config.ux_in = 0.05f;
	config.uy_in = 0.0f;
	config.uz_in = 0.0f;

	config.max_steps = 20;

	// 特征长度用于 Strouhal 数计算
	config.characteristic_length = 39.815f;

	STLLoader loader("../../../stl/file-1688306177024.stl", 1.0f);
	config.stl_loader = &loader;

	lbm::Grid grid(lbm::GridType::D3Q19_BENCHMARK, std::move(config));
	grid.Initialize();

	auto* benchmark = grid.As<lbm::benchmark::Benchmark>();
	loader.Draw(*benchmark);
	Vtk_D3Q19 v(*benchmark);

	const int max_steps = grid.MaxSteps();
	for (int step = 1; step <= max_steps; step++) {
		grid.step();
		benchmark->CalculateVorticity();
		v.Draw(step);
	}

	Analyzer a("D:/projects/LBM-CFD/output/", [&v] { v.Wait(); });
	a.analyze();
	return 0;
}
