#include "Benchmark.cuh"
#include "STLLoader.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace lbm::benchmark {

namespace {

__device__ __forceinline__
bool ReadVelocity19(
	const float* ux_time,
	const float* uy_time,
	const float* uz_time,
	const bool* solid,
	int Nx,
	int Ny,
	int Nz,
	int x,
	int y,
	int z,
	float& ux,
	float& uy,
	float& uz
) {
	if (x < 0 || x >= Nx || y < 0 || y >= Ny || z < 0 || z >= Nz) {
		return false;
	}

	int cell = (z * Ny + y) * Nx + x;
	if (solid[cell]) {
		return false;
	}

	ux = ux_time[cell];
	uy = uy_time[cell];
	uz = uz_time[cell];
	return true;
}

__device__ __forceinline__
bool VelocityGradient19(
	const float* ux_time,
	const float* uy_time,
	const float* uz_time,
	const bool* solid,
	int Nx,
	int Ny,
	int Nz,
	int x,
	int y,
	int z,
	float& dux_dx,
	float& dux_dy,
	float& dux_dz,
	float& duy_dx,
	float& duy_dy,
	float& duy_dz,
	float& duz_dx,
	float& duz_dy,
	float& duz_dz
) {
	float ux0, uy0, uz0;
	if (!ReadVelocity19(
		ux_time, uy_time, uz_time, solid,
		Nx, Ny, Nz, x, y, z, ux0, uy0, uz0)) {
		return false;
	}

	float uxp, uyp, uzp;
	float uxm, uym, uzm;

	if (!ReadVelocity19(
		ux_time, uy_time, uz_time, solid,
		Nx, Ny, Nz, x + 1, y, z, uxp, uyp, uzp)) {
		uxp = ux0;
		uyp = uy0;
		uzp = uz0;
	}
	if (!ReadVelocity19(
		ux_time, uy_time, uz_time, solid,
		Nx, Ny, Nz, x - 1, y, z, uxm, uym, uzm)) {
		uxm = ux0;
		uym = uy0;
		uzm = uz0;
	}
	dux_dx = 0.5f * (uxp - uxm);
	duy_dx = 0.5f * (uyp - uym);
	duz_dx = 0.5f * (uzp - uzm);

	if (!ReadVelocity19(
		ux_time, uy_time, uz_time, solid,
		Nx, Ny, Nz, x, y + 1, z, uxp, uyp, uzp)) {
		uxp = ux0;
		uyp = uy0;
		uzp = uz0;
	}
	if (!ReadVelocity19(
		ux_time, uy_time, uz_time, solid,
		Nx, Ny, Nz, x, y - 1, z, uxm, uym, uzm)) {
		uxm = ux0;
		uym = uy0;
		uzm = uz0;
	}
	dux_dy = 0.5f * (uxp - uxm);
	duy_dy = 0.5f * (uyp - uym);
	duz_dy = 0.5f * (uzp - uzm);

	if (!ReadVelocity19(
		ux_time, uy_time, uz_time, solid,
		Nx, Ny, Nz, x, y, z + 1, uxp, uyp, uzp)) {
		uxp = ux0;
		uyp = uy0;
		uzp = uz0;
	}
	if (!ReadVelocity19(
		ux_time, uy_time, uz_time, solid,
		Nx, Ny, Nz, x, y, z - 1, uxm, uym, uzm)) {
		uxm = ux0;
		uym = uy0;
		uzm = uz0;
	}
	dux_dz = 0.5f * (uxp - uxm);
	duy_dz = 0.5f * (uyp - uym);
	duz_dz = 0.5f * (uzp - uzm);
	return true;
}

__device__ __forceinline__
bool VorticityQ19(
	const float* ux_time,
	const float* uy_time,
	const float* uz_time,
	const bool* solid,
	int Nx,
	int Ny,
	int Nz,
	int x,
	int y,
	int z,
	float& wx,
	float& wy,
	float& wz,
	float& q
) {
	float dux_dx, dux_dy, dux_dz;
	float duy_dx, duy_dy, duy_dz;
	float duz_dx, duz_dy, duz_dz;

	if (!VelocityGradient19(
		ux_time, uy_time, uz_time, solid,
		Nx, Ny, Nz, x, y, z,
		dux_dx, dux_dy, dux_dz,
		duy_dx, duy_dy, duy_dz,
		duz_dx, duz_dy, duz_dz)) {
		return false;
	}

	wx = duz_dy - duy_dz;
	wy = dux_dz - duz_dx;
	wz = duy_dx - dux_dy;

	float sxx = dux_dx;
	float syy = duy_dy;
	float szz = duz_dz;
	float sxy = 0.5f * (dux_dy + duy_dx);
	float sxz = 0.5f * (dux_dz + duz_dx);
	float syz = 0.5f * (duy_dz + duz_dy);

	float s2 =
		sxx * sxx + syy * syy + szz * szz
		+ 2.0f * (sxy * sxy + sxz * sxz + syz * syz);
	float w2 = wx * wx + wy * wy + wz * wz;

	q = 0.25f * w2 - 0.5f * s2;
	return true;
}

__device__ __forceinline__
void SheddingStatistics19(
	const float* history,
	int history_count,
	int history_head,
	float& frequency,
	float& period,
	float& amplitude,
	float& phase,
	float& periodicity
) {
	frequency = 0.0f;
	period = 0.0f;
	amplitude = 0.0f;
	phase = 0.0f;
	periodicity = 0.0f;

	if (history_count < 3) {
		return;
	}

	int start =
		(history_head + Benchmark::HISTORY_SIZE - history_count)
		% Benchmark::HISTORY_SIZE;

	float mean = 0.0f;
	float minimum = history[start];
	float maximum = history[start];
	for (int i = 0; i < history_count; i++) {
		int index = (start + i) % Benchmark::HISTORY_SIZE;
		mean += history[index];
		minimum = fminf(minimum, history[index]);
		maximum = fmaxf(maximum, history[index]);
	}
	mean /= static_cast<float>(history_count);
	amplitude = maximum - minimum;

	int previous_crossing = -1;
	int last_crossing = -1;
	int period_count = 0;
	float period_sum = 0.0f;
	float period_square_sum = 0.0f;

	float previous = history[start] - mean;
	for (int i = 1; i < history_count; i++) {
		int index = (start + i) % Benchmark::HISTORY_SIZE;
		float current = history[index] - mean;
		if (previous <= 0.0f && current > 0.0f) {
			if (previous_crossing >= 0) {
				float measured = static_cast<float>(i - previous_crossing);
				period_sum += measured;
				period_square_sum += measured * measured;
				period_count++;
			}
			previous_crossing = i;
			last_crossing = i;
		}
		previous = current;
	}

	if (period_count == 0) {
		return;
	}

	float mean_period = period_sum / static_cast<float>(period_count);
	period = mean_period;
	if (period > 0.0f) {
		frequency = 1.0f / period;
	}

	if (period_count >= 2 && mean_period > 0.0f) {
		float variance =
			period_square_sum / static_cast<float>(period_count)
			- mean_period * mean_period;
		float deviation = sqrtf(fmaxf(variance, 0.0f));
		periodicity = 1.0f - deviation / mean_period;
		periodicity = fminf(fmaxf(periodicity, 0.0f), 1.0f);
	}

	if (last_crossing >= 0 && period > 0.0f) {
		float elapsed =
			static_cast<float>(history_count - 1 - last_crossing);
		phase = fmodf(elapsed / period, 1.0f);
	}
}

__global__ void BenchmarkCollect19(
	Benchmark::Probe* probes,
	float* shedding_history,
	float* scale_history,
	int probe_count,
	int Nx,
	int Ny,
	int Nz,
	const float* ux_time,
	const float* uy_time,
	const float* uz_time,
	const bool* solid,
	float reference_ux,
	float reference_uy,
	float reference_uz,
	float characteristic_length,
	int shedding_axis,
	int current_step
) {
	int index = blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= probe_count) {
		return;
	}

	Benchmark::Probe& probe = probes[index];
	float* shedding =
		shedding_history + index * Benchmark::HISTORY_SIZE;
	float* scale =
		scale_history + index * Benchmark::HISTORY_SIZE;
	Benchmark::Result& result = probe.result;
	result = Benchmark::Result{};
	result.sample_step = current_step;
	result.sample_count = probe.history_count;

	int x = __float2int_rn(probe.coordinate.x);
	int y = __float2int_rn(probe.coordinate.y);
	int z = __float2int_rn(probe.coordinate.z);
	if (x < 0 || x >= Nx || y < 0 || y >= Ny || z < 0 || z >= Nz) {
		return;
	}

	int cell = (z * Ny + y) * Nx + x;
	if (solid[cell]) {
		return;
	}

	float center_ux = ux_time[cell];
	float center_uy = uy_time[cell];
	float center_uz = uz_time[cell];

	float center_wx, center_wy, center_wz, center_q;
	if (!VorticityQ19(
		ux_time, uy_time, uz_time, solid,
		Nx, Ny, Nz, x, y, z,
		center_wx, center_wy, center_wz, center_q)) {
		return;
	}

	result.valid = true;
	result.local_rotation_strength = sqrtf(
		center_wx * center_wx
		+ center_wy * center_wy
		+ center_wz * center_wz
		);
	result.q_value = center_q;

	float q_min = 3.0e38f;
	float q_max = -3.0e38f;
	float q_sum = 0.0f;
	int q_count = 0;
	int positive_count = 0;
	float centroid_x = 0.0f;
	float centroid_y = 0.0f;
	float centroid_z = 0.0f;
	float scale_square_sum = 0.0f;
	int extent_min[3] = { 0, 0, 0 };
	int extent_max[3] = { 0, 0, 0 };
	bool extent_valid = false;

	for (int dz = -Benchmark::NEIGHBOR_RADIUS;
		dz <= Benchmark::NEIGHBOR_RADIUS; dz++) {
		for (int dy = -Benchmark::NEIGHBOR_RADIUS;
			dy <= Benchmark::NEIGHBOR_RADIUS; dy++) {
			for (int dx = -Benchmark::NEIGHBOR_RADIUS;
				dx <= Benchmark::NEIGHBOR_RADIUS; dx++) {
				float wx, wy, wz, q;
				if (!VorticityQ19(
					ux_time, uy_time, uz_time, solid,
					Nx, Ny, Nz, x + dx, y + dy, z + dz,
					wx, wy, wz, q)) {
					continue;
				}

				result.vorticity_peak = fmaxf(
					result.vorticity_peak,
					sqrtf(wx * wx + wy * wy + wz * wz));
				q_min = fminf(q_min, q);
				q_max = fmaxf(q_max, q);
				q_sum += q;
				q_count++;

				if (q > 0.0f) {
					positive_count++;
					centroid_x += static_cast<float>(dx);
					centroid_y += static_cast<float>(dy);
					centroid_z += static_cast<float>(dz);
					scale_square_sum +=
						static_cast<float>(
							dx * dx + dy * dy + dz * dz);

					int octant =
						(dx >= 0 ? 1 : 0)
						| (dy >= 0 ? 2 : 0)
						| (dz >= 0 ? 4 : 0);
					result.vortex_octants[octant]++;

					if (!extent_valid) {
						extent_min[0] = extent_max[0] = dx;
						extent_min[1] = extent_max[1] = dy;
						extent_min[2] = extent_max[2] = dz;
						extent_valid = true;
					}
					else {
						if (dx < extent_min[0]) extent_min[0] = dx;
						if (dx > extent_max[0]) extent_max[0] = dx;
						if (dy < extent_min[1]) extent_min[1] = dy;
						if (dy > extent_max[1]) extent_max[1] = dy;
						if (dz < extent_min[2]) extent_min[2] = dz;
						if (dz > extent_max[2]) extent_max[2] = dz;
					}
				}
			}
		}
	}

	result.q_min = q_count > 0 ? q_min : 0.0f;
	result.q_max = q_count > 0 ? q_max : 0.0f;
	result.q_mean = q_count > 0 ? q_sum / static_cast<float>(q_count) : 0.0f;
	result.q_positive_fraction =
		q_count > 0
		? static_cast<float>(positive_count) / static_cast<float>(q_count)
		: 0.0f;
	result.vortex_cell_count = positive_count;

	if (positive_count > 0) {
		result.vortex_centroid[0] =
			centroid_x / static_cast<float>(positive_count);
		result.vortex_centroid[1] =
			centroid_y / static_cast<float>(positive_count);
		result.vortex_centroid[2] =
			centroid_z / static_cast<float>(positive_count);
		result.vortex_spatial_scale = sqrtf(
			scale_square_sum / static_cast<float>(positive_count));
		result.vortex_size = cbrtf(
			3.0f * static_cast<float>(positive_count)
			/ (4.0f * 3.14159265358979323846f));
	}

	if (extent_valid) {
		result.vortex_extent[0] =
			static_cast<float>(extent_max[0] - extent_min[0] + 1);
		result.vortex_extent[1] =
			static_cast<float>(extent_max[1] - extent_min[1] + 1);
		result.vortex_extent[2] =
			static_cast<float>(extent_max[2] - extent_min[2] + 1);
	}

	float q_range = result.q_max - result.q_min;
	for (int dz = -Benchmark::NEIGHBOR_RADIUS;
		dz <= Benchmark::NEIGHBOR_RADIUS; dz++) {
		for (int dy = -Benchmark::NEIGHBOR_RADIUS;
			dy <= Benchmark::NEIGHBOR_RADIUS; dy++) {
			for (int dx = -Benchmark::NEIGHBOR_RADIUS;
				dx <= Benchmark::NEIGHBOR_RADIUS; dx++) {
				float wx, wy, wz, q;
				if (!VorticityQ19(
					ux_time, uy_time, uz_time, solid,
					Nx, Ny, Nz, x + dx, y + dy, z + dz,
					wx, wy, wz, q)) {
					continue;
				}

				int bin = 0;
				if (q_range > 1.0e-20f) {
					bin = static_cast<int>(
						(q - result.q_min) / q_range
						* static_cast<float>(Benchmark::Q_BINS));
					if (bin < 0) bin = 0;
					if (bin >= Benchmark::Q_BINS) bin = Benchmark::Q_BINS - 1;
				}
				result.q_distribution[bin] += 1.0f;
			}
		}
	}

	float previous_size = 0.0f;
	if (probe.history_count > 0) {
		int previous_index =
			(probe.history_head + Benchmark::HISTORY_SIZE - 1)
			% Benchmark::HISTORY_SIZE;
		previous_size = scale[previous_index];
	}
	if (probe.history_count > 0) {
		result.vortex_growth =
			result.vortex_size - previous_size;
	}

	float shedding_signal =
		shedding_axis == 2 ? center_uz : center_uy;
	shedding[probe.history_head] = shedding_signal;
	scale[probe.history_head] = result.vortex_size;
	probe.history_head =
		(probe.history_head + 1) % Benchmark::HISTORY_SIZE;
	if (probe.history_count < Benchmark::HISTORY_SIZE) {
		probe.history_count++;
	}

	result.sample_count = probe.history_count;
	SheddingStatistics19(
		shedding,
		probe.history_count,
		probe.history_head,
		result.shedding_frequency,
		result.shedding_period,
		result.shedding_amplitude,
		result.shedding_phase,
		result.flow_periodicity);
	result.shedding_strength =
		result.shedding_amplitude * result.shedding_frequency;

	float reference_speed = sqrtf(
		reference_ux * reference_ux
		+ reference_uy * reference_uy
		+ reference_uz * reference_uz);
	if (reference_speed > 1.0e-20f) {
		result.strouhal_number =
			result.shedding_frequency
			* characteristic_length
			/ reference_speed;
	}

	result.wake_velocity_deficit = reference_ux - center_ux;
	if (fabsf(reference_ux) > 1.0e-20f) {
		result.wake_velocity_deficit_ratio =
			result.wake_velocity_deficit / fabsf(reference_ux);
	}

	float disturbance_x = center_ux - reference_ux;
	float disturbance_y = center_uy - reference_uy;
	float disturbance_z = center_uz - reference_uz;
	result.incoming_flow_disturbance = sqrtf(
		disturbance_x * disturbance_x
		+ disturbance_y * disturbance_y
		+ disturbance_z * disturbance_z);

	if (positive_count > 0) {
		result.vortex_persistence = probe.vortex_persistence + 1;
	}
	else {
		result.vortex_persistence = 0;
	}
	probe.vortex_persistence = result.vortex_persistence;
}

}

Benchmark::Benchmark(
	int Nx,
	int Ny,
	int Nz,
	float r,
	float init_ux,
	float init_uy,
	float init_uz,
	float init_rho,
	float* fx_field,
	float* fy_field,
	float* fz_field,
	bool glb_f,
	float ux_in,
	float uy_in,
	float uz_in,
	STLLoader& loader,
	float characteristic_length
) : lbm::d3q19::D3Q19(
	Nx, Ny, Nz, r, init_ux, init_uy, init_uz, init_rho,
	fx_field, fy_field, fz_field,
	glb_f, ux_in, uy_in, uz_in),
	d_probes(nullptr),
	d_shedding_history(nullptr),
	d_scale_history(nullptr),
	current_step(0),
	shedding_axis(1),
	characteristic_length(characteristic_length),
	reference_ux(ux_in),
	reference_uy(uy_in),
	reference_uz(uz_in) {
	MakeQuadrotorProbes(loader, *this);
	RegisterProbes();
}

Benchmark::~Benchmark() {
	if (d_probes) {
		cudaFree(d_probes);
		d_probes = nullptr;
	}
	if (d_shedding_history) {
		cudaFree(d_shedding_history);
		d_shedding_history = nullptr;
	}
	if (d_scale_history) {
		cudaFree(d_scale_history);
		d_scale_history = nullptr;
	}
}

void Benchmark::RegisterProbes() {
	if (d_probes) {
		cudaFree(d_probes);
		d_probes = nullptr;
	}
	if (d_shedding_history) {
		cudaFree(d_shedding_history);
		d_shedding_history = nullptr;
	}
	if (d_scale_history) {
		cudaFree(d_scale_history);
		d_scale_history = nullptr;
	}

	if (probes.empty()) {
		return;
	}

	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&d_probes),
		probes.size() * sizeof(Probe)));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		d_probes,
		probes.data(),
		probes.size() * sizeof(Probe),
		cudaMemcpyHostToDevice));

	const std::size_t history_elements =
		probes.size() * static_cast<std::size_t>(HISTORY_SIZE);
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&d_shedding_history),
		history_elements * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&d_scale_history),
		history_elements * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(
		d_shedding_history, 0, history_elements * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(
		d_scale_history, 0, history_elements * sizeof(float)));
}

void MakeQuadrotorProbes(const STLLoader& loader, Benchmark& benchmark) {
	float min_x = loader.triangles[0].v0.x;
	float min_y = loader.triangles[0].v0.y;
	float min_z = loader.triangles[0].v0.z;
	float max_x = min_x;
	float max_y = min_y;
	float max_z = min_z;

	for (const Triangle& triangle : loader.triangles) {
		const Vec3 vertices[3] = {
			triangle.v0,
			triangle.v1,
			triangle.v2
		};
		for (const Vec3& vertex : vertices) {
			min_x = std::min(min_x, vertex.x);
			min_y = std::min(min_y, vertex.y);
			min_z = std::min(min_z, vertex.z);
			max_x = std::max(max_x, vertex.x);
			max_y = std::max(max_y, vertex.y);
			max_z = std::max(max_z, vertex.z);
		}
	}

	const float center_x = 0.5f * (min_x + max_x);
	const float center_y = 0.5f * (min_y + max_y);
	const float center_z = 0.5f * (min_z + max_z);
	const float span_x = max_x - min_x;
	const float span_y = max_y - min_y;
	const float span_z = max_z - min_z;

	const float rotor_offset_z = 0.25f * span_z;
	const float rotor_y = center_y + 0.25f * span_y;

	const float grid_center_x = (benchmark.Nx - 1) * 0.5f;
	const float grid_center_y = (benchmark.Ny - 1) * 0.5f;
	const float grid_center_z = (benchmark.Nz - 1) * 0.5f;

	// All probes are placed on one downstream plane:
	// x = grid center + span_x, i.e. 0.5 span behind the trailing edge.
	const float wake_x = grid_center_x + span_x;

	// Four distinct points: 2 spanwise rotor lines x 2 vertical offsets.
	const float probe_y[2] = {
		rotor_y,
		rotor_y + 0.15f * span_y
	};
	const float probe_z[2] = {
		center_z - rotor_offset_z,
		center_z + rotor_offset_z
	};

	benchmark.probes.clear();
	benchmark.probes.reserve(4);
	for (int iy = 0; iy < 2; iy++) {
		for (int iz = 0; iz < 2; iz++) {
			Benchmark::Probe& probe = benchmark.probes.emplace_back();
			probe.coordinate = {
				std::roundf(wake_x),
				std::roundf(probe_y[iy] - center_y + grid_center_y),
				std::roundf(probe_z[iz] - center_z + grid_center_z)
			};
			probe.history_count = 0;
			probe.history_head = 0;
			probe.vortex_persistence = 0;
		}
	}
}

void Benchmark::step() {
	lbm::d3q19::D3Q19::step();
	current_step++;

	if (probes.empty()) {
		return;
	}

	Collect();

	const float drag_x = MeanDragX();
	const float drag_y = MeanLiftY();
	const float drag_z = MeanLiftZ();
	for (Probe& probe : probes) {
		probe.result.drag_x = drag_x;
		probe.result.drag_y = drag_y;
		probe.result.drag_z = drag_z;
	}
}

void Benchmark::Collect() {
	int probe_count = static_cast<int>(probes.size());
	int block_size = 128;
	int block_count = (probe_count + block_size - 1) / block_size;

	BenchmarkCollect19<<<block_count, block_size>>>(
		d_probes,
		d_shedding_history,
		d_scale_history,
		probe_count,
		Nx,
		Ny,
		Nz,
		ux_time,
		uy_time,
		uz_time,
		solid,
		reference_ux,
		reference_uy,
		reference_uz,
		characteristic_length,
		shedding_axis,
		current_step);
	D3Q19_CUDA_CHECK(cudaGetLastError());
	D3Q19_CUDA_CHECK(cudaDeviceSynchronize());
	D3Q19_CUDA_CHECK(cudaMemcpy(
		probes.data(),
		d_probes,
		probes.size() * sizeof(Probe),
		cudaMemcpyDeviceToHost));
}

void Benchmark::SetReferenceVelocity(float ux, float uy, float uz) {
	reference_ux = ux;
	reference_uy = uy;
	reference_uz = uz;
}

void Benchmark::SetCharacteristicLength(float length) {
	characteristic_length = length;
}

void Benchmark::SetSheddingAxis(int axis) {
	shedding_axis = axis == 2 ? 2 : 1;
}

int Benchmark::GetCurrentStep() const {
	return current_step;
}

}
