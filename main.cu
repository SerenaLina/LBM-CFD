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

#include <filesystem>
#include <string>

namespace {

// The demo can be started from the repository root or from a build
// directory, so try the usual relative locations before giving up.
std::string ResolveStlPath() {
	const std::filesystem::path candidates[] = {
		"stl/quadrotor.stl",
		"../stl/quadrotor.stl",
		"../../stl/quadrotor.stl",
		"../../../stl/quadrotor.stl",
	};
	for (const auto& candidate : candidates) {
		if (std::filesystem::exists(candidate)) {
			return candidate.string();
		}
	}
	return candidates[0].string();
}

}  // namespace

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

	// Characteristic length used for the Strouhal number.
	config.characteristic_length = 39.815f;

	const std::string stl_path = ResolveStlPath();
	std::cout << "STL: " << stl_path << '\n';
	STLLoader loader(stl_path.c_str(), 1.0f);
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

	Analyzer a("output/", [&v] { v.Wait(); });
	a.analyze();
	return 0;
}
