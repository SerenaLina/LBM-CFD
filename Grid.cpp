#include "Grid.h"

#include "Benchmark.cuh"
#include "D3Q15.cuh"
#include "D3Q19.cuh"
#include "STLLoader.cuh"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace lbm {

namespace {

std::size_t CellCount(const GridConfig& config) {
	return static_cast<std::size_t>(config.Nx)
		* static_cast<std::size_t>(config.Ny)
		* static_cast<std::size_t>(config.Nz);
}

void ValidateConfig(const GridConfig& config, GridType type) {
	if (config.Nx <= 0 || config.Ny <= 0 || config.Nz <= 0) {
		throw std::invalid_argument(
			"Grid: Nx, Ny and Nz must be positive");
	}
	if (config.max_steps <= 0) {
		throw std::invalid_argument(
			"Grid: max_steps must be positive");
	}
	if (config.r <= 0.0f) {
		throw std::invalid_argument(
			"Grid: relaxation time r must be positive");
	}

	const std::size_t cells = CellCount(config);
	auto ValidateForce = [cells](const std::vector<float>& field,
		const char* name) {
		if (!field.empty() && field.size() != cells) {
			throw std::invalid_argument(
				std::string("Grid: ") + name
				+ " size does not match Nx * Ny * Nz");
		}
	};
	ValidateForce(config.fx, "fx");
	ValidateForce(config.fy, "fy");
	ValidateForce(config.fz, "fz");

	if (type == GridType::D3Q19_BENCHMARK
		&& config.stl_loader == nullptr) {
		throw std::invalid_argument(
			"Grid: D3Q19_BENCHMARK requires stl_loader");
	}
}

void PrepareForce(std::vector<float>& field, std::size_t cells) {
	if (field.empty()) {
		field.assign(cells, 0.0f);
	}
}

}

struct Grid::Impl {
	GridType type = GridType::D3Q19;
	GridConfig config;
	int current_step = 0;
	bool initialized = false;

	std::unique_ptr<d3q15::D3Q15> d3q15_grid;
	std::unique_ptr<d3q19::D3Q19> d3q19_grid;
	std::unique_ptr<benchmark::Benchmark> benchmark_grid;

	void Reset() {
		d3q15_grid.reset();
		d3q19_grid.reset();
		benchmark_grid.reset();
		current_step = 0;
		initialized = false;
	}

	void* Native() {
		switch (type) {
		case GridType::D3Q15:
			return d3q15_grid.get();
		case GridType::D3Q19:
			return d3q19_grid.get();
		case GridType::D3Q19_BENCHMARK:
			return benchmark_grid.get();
		}
		return nullptr;
	}

	const void* Native() const {
		return const_cast<Impl*>(this)->Native();
	}
};

Grid::Grid(GridType type, GridConfig config)
	: impl(std::make_unique<Impl>()) {
	impl->type = type;
	impl->config = std::move(config);
}

Grid::~Grid() = default;

void Grid::Initialize() {
	ValidateConfig(impl->config, impl->type);
	impl->Reset();

	const std::size_t cells = CellCount(impl->config);
	PrepareForce(impl->config.fx, cells);
	PrepareForce(impl->config.fy, cells);
	PrepareForce(impl->config.fz, cells);

	GridConfig& config = impl->config;
	switch (impl->type) {
	case GridType::D3Q15:
		impl->d3q15_grid = std::make_unique<d3q15::D3Q15>(
			config.Nx, config.Ny, config.Nz,
			config.r,
			config.init_ux, config.init_uy, config.init_uz,
			config.init_rho,
			config.fx.data(), config.fy.data(), config.fz.data(),
			config.glb_f,
			config.ux_in, config.uy_in, config.uz_in);
		break;
	case GridType::D3Q19:
		impl->d3q19_grid = std::make_unique<d3q19::D3Q19>(
			config.Nx, config.Ny, config.Nz,
			config.r,
			config.init_ux, config.init_uy, config.init_uz,
			config.init_rho,
			config.fx.data(), config.fy.data(), config.fz.data(),
			config.glb_f,
			config.ux_in, config.uy_in, config.uz_in);
		break;
	case GridType::D3Q19_BENCHMARK:
		impl->benchmark_grid = std::make_unique<benchmark::Benchmark>(
			config.Nx, config.Ny, config.Nz,
			config.r,
			config.init_ux, config.init_uy, config.init_uz,
			config.init_rho,
			config.fx.data(), config.fy.data(), config.fz.data(),
			config.glb_f,
			config.ux_in, config.uy_in, config.uz_in,
			*config.stl_loader,
			config.characteristic_length);
		break;
	}

	impl->initialized = true;
}

void Grid::step() {
	if (!impl->initialized) {
		throw std::logic_error(
			"Grid: step() called before Initialize()");
	}

	switch (impl->type) {
	case GridType::D3Q15:
		impl->d3q15_grid->step();
		break;
	case GridType::D3Q19:
		impl->d3q19_grid->step();
		break;
	case GridType::D3Q19_BENCHMARK:
		impl->benchmark_grid->step();
		break;
	}

	impl->current_step++;
}

GridType Grid::Type() const {
	return impl->type;
}

const char* Grid::TypeName() const {
	switch (impl->type) {
	case GridType::D3Q15:
		return "D3Q15";
	case GridType::D3Q19:
		return "D3Q19";
	case GridType::D3Q19_BENCHMARK:
		return "D3Q19_BENCHMARK";
	}
	return "Unknown";
}

int Grid::CurrentStep() const {
	return impl->current_step;
}

int Grid::MaxSteps() const {
	return impl->config.max_steps;
}

bool Grid::Initialized() const {
	return impl->initialized;
}

void* Grid::Native() {
	return impl->Native();
}

const void* Grid::Native() const {
	return impl->Native();
}

}
