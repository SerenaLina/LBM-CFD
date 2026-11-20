#include "D2Q9.h"
#include "VtkVisual.h"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <vector>

// 输出指定时间步的全局流场统计
void PrintDiagnostics(D2Q9& grid, int step)
{
    int n = grid.Nx * grid.Ny;

    float minOmega = INFINITY;
    float maxOmega = -INFINITY;
    float minUx = INFINITY;
    float maxUx = -INFINITY;

    int positiveOmega = 0;
    int negativeOmega = 0;
    int reverseFlow = 0;
    int fluidNodes = 0;

    for (int i = 0; i < n; i++) {
        if (grid.solid[i]) continue;

        float omega = grid.vorticity[i];
        float ux = grid.ux_time[i];

        if (!std::isfinite(omega) || !std::isfinite(ux)) {
            std::cout << "Invalid value at index " << i << '\n';
            continue;
        }

        fluidNodes++;

        minOmega = std::min(minOmega, omega);
        maxOmega = std::max(maxOmega, omega);
        minUx = std::min(minUx, ux);
        maxUx = std::max(maxUx, ux);

        if (omega > 1e-7f) positiveOmega++;
        if (omega < -1e-7f) negativeOmega++;
        if (ux < -1e-7f) reverseFlow++;
    }

    std::cout << "\n========== Step " << step << " ==========\n";
    std::cout << std::scientific << std::setprecision(6);

    std::cout << "Vorticity: " << minOmega << " ~ " << maxOmega << '\n';
    std::cout << "Ux: " << minUx << " ~ " << maxUx << '\n';
    std::cout << "Positive vorticity nodes: " << positiveOmega << '\n';
    std::cout << "Negative vorticity nodes: " << negativeOmega << '\n';
    std::cout << "Reverse flow nodes: " << reverseFlow << '\n';
    std::cout << "Fluid nodes: " << fluidNodes << '\n';
}

// 创建尾流监测点
void WriteProbeHeader(std::ofstream& file)
{
    file << "step";

    const std::vector<std::string> names = {
        "center_near", "center_mid", "center_far",
        "upper_near", "upper_mid", "upper_far",
        "lower_near", "lower_mid", "lower_far"
    };

    for (const auto& name : names) {
        file << "," << name << "_ux"
             << "," << name << "_uy"
             << "," << name << "_omega";
    }

    file << '\n';
}

// 每个时间步记录尾流监测点
void WriteProbeData(
    std::ofstream& file,
    D2Q9& grid,
    int step,
    const std::vector<int>& probeIds)
{
    file << step;

    for (int id : probeIds) {
        file << ","
             << grid.ux_time[id] << ","
             << grid.uy_time[id] << ","
             << grid.vorticity[id];
    }

    file << '\n';
}
int main() {

	int Nx = 201;
	int Ny = 101;
	float r = 0.8;
	float init_ux = 0.0f;
	float init_uy = 0.0f;
	float* Fx = (float*)malloc(Nx * Ny * sizeof(float));
	float* Fy = (float*)malloc(Nx * Ny * sizeof(float));
	bool glb_f = false;
	float ux_in = 0.05f;
	float uy_in = 0.0f;
	memset(Fx, 0, Nx * Ny * sizeof(float));
	memset(Fy, 0, Nx * Ny * sizeof(float));
	float init_rho = 1.0f;
	D2Q9 grid = D2Q9(Nx, Ny, r, init_ux, init_uy,init_rho, Fx, Fy,glb_f,ux_in,uy_in);
	// test: Poiseuille stream
	// boundary
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (y == 0 || y == Ny - 1) {
				grid.solid[y * Nx + x] = true;
			}
		}
	}

	int size = 15;  

	int x_start = (Nx - size) / 2;
	int y_start = (Ny - size) / 2;

	for (int y = y_start; y < y_start + size; y++) {
		for (int x = x_start; x < x_start + size; x++) {
			grid.solid[y * Nx + x] = true;
		}
	}
	Vtk_D2Q9 v = Vtk_D2Q9(grid);
	// main time step
    std::vector<int> outputSteps = {
            50, 100, 500, 1000, 1500,
            2000, 3000, 4500, 5000
    };

    for (int step = 1; step <= MAX_STEPS; step++) {
        grid.step();

        if (std::find(outputSteps.begin(),
            outputSteps.end(), step) != outputSteps.end()) {

            PrintDiagnostics(grid, step);
            v.Draw(step);
        }
    }


	return 0;
}
