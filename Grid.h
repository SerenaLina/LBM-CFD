#pragma once
#include <memory>
#include <vector>

class STLLoader;

namespace lbm {

enum class GridType {
	D3Q15,
	D3Q19,
	D3Q19_BENCHMARK
};

struct GridConfig {
	int Nx = 0;
	int Ny = 0;
	int Nz = 0;

	float r = 0.5f;
	float init_ux = 0.0f;
	float init_uy = 0.0f;
	float init_uz = 0.0f;
	float init_rho = 1.0f;

	std::vector<float> fx;
	std::vector<float> fy;
	std::vector<float> fz;

	bool glb_f = false;
	float ux_in = 0.0f;
	float uy_in = 0.0f;
	float uz_in = 0.0f;

	int max_steps = 0;

	STLLoader* stl_loader = nullptr;
	float characteristic_length = 1.0f;
};

class Grid {
public:
	Grid(GridType type, GridConfig config);
	~Grid();

	Grid(const Grid&) = delete;
	Grid& operator=(const Grid&) = delete;

	void Initialize();
	void step();

	GridType Type() const;
	const char* TypeName() const;
	int CurrentStep() const;
	int MaxSteps() const;
	bool Initialized() const;

	void* Native();
	const void* Native() const;

	template <class T>
	T* As() {
		return static_cast<T*>(Native());
	}

	template <class T>
	const T* As() const {
		return static_cast<const T*>(Native());
	}

private:
	struct Impl;
	std::unique_ptr<Impl> impl;
};

}
