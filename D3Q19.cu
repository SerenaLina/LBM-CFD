#include "D3Q19.cuh"
#include <algorithm>
#include <cmath>

namespace lbm::d3q19 {

__constant__ D3Q19::e c_e_i_19[kNumDirections];
__constant__ float c_w_i_19[kNumDirections];
__constant__ int c_opposite_19[kNumDirections] = {
	0, 2, 1, 4, 3, 6, 5, 10, 9, 8, 7,
	14, 13, 12, 11, 18, 17, 16, 15
};
__constant__ float c_m_19[kNumDirections][kNumDirections];
__constant__ float c_m_inverse_19[kNumDirections][kNumDirections];
__constant__ float c_s_19[kNumDirections];

__device__ __forceinline__
float equilibrium_19(
	int l,
	float rho,
	float ux,
	float uy,
	float uz
) {
	float eu =
		c_e_i_19[l].x * ux
		+ c_e_i_19[l].y * uy
		+ c_e_i_19[l].z * uz;

	float u2 = ux * ux + uy * uy + uz * uz;

	return c_w_i_19[l] * rho * (
		1.0f
		+ 3.0f * eu
		+ 4.5f * eu * eu
		- 1.5f * u2
		);
}

__device__ __forceinline__
float guo_force_19(
	int l,
	float ux,
	float uy,
	float uz,
	float Fx,
	float Fy,
	float Fz,
	float tau
) {
	float ex = c_e_i_19[l].x;
	float ey = c_e_i_19[l].y;
	float ez = c_e_i_19[l].z;
	float eu = ex * ux + ey * uy + ez * uz;
	float ef = ex * Fx + ey * Fy + ez * Fz;

	float term =
		3.0f * ((ex - ux) * Fx + (ey - uy) * Fy + (ez - uz) * Fz)
		+ 9.0f * eu * ef;

	return c_w_i_19[l] * (1.0f - 0.5f / tau) * term;
}

__device__ __forceinline__
void ZouheInletX19(float* f, float ux, float uy, float uz, int Nx, int Ny) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	int cell = (i * Ny + j) * Nx + k;

	float rho = (
		f[cell * kNumDirections + 0]
		+ f[cell * kNumDirections + 3]
		+ f[cell * kNumDirections + 4]
		+ f[cell * kNumDirections + 5]
		+ f[cell * kNumDirections + 6]
		+ f[cell * kNumDirections + 15]
		+ f[cell * kNumDirections + 16]
		+ f[cell * kNumDirections + 17]
		+ f[cell * kNumDirections + 18]
		+ 2.0f * (
			f[cell * kNumDirections + 2]
			+ f[cell * kNumDirections + 9]
			+ f[cell * kNumDirections + 10]
			+ f[cell * kNumDirections + 13]
			+ f[cell * kNumDirections + 14]
			)
		) / (1.0f - ux);

	float feq_1 = equilibrium_19(1, rho, ux, uy, uz);
	float feq_2 = equilibrium_19(2, rho, ux, uy, uz);
	float feq_7 = equilibrium_19(7, rho, ux, uy, uz);
	float feq_10 = equilibrium_19(10, rho, ux, uy, uz);
	float feq_8 = equilibrium_19(8, rho, ux, uy, uz);
	float feq_9 = equilibrium_19(9, rho, ux, uy, uz);
	float feq_11 = equilibrium_19(11, rho, ux, uy, uz);
	float feq_14 = equilibrium_19(14, rho, ux, uy, uz);
	float feq_12 = equilibrium_19(12, rho, ux, uy, uz);
	float feq_13 = equilibrium_19(13, rho, ux, uy, uz);

	f[cell * kNumDirections + 1] =
		feq_1 + f[cell * kNumDirections + 2] - feq_2;
	f[cell * kNumDirections + 7] =
		feq_7 + f[cell * kNumDirections + 10] - feq_10;
	f[cell * kNumDirections + 8] =
		feq_8 + f[cell * kNumDirections + 9] - feq_9;
	f[cell * kNumDirections + 11] =
		feq_11 + f[cell * kNumDirections + 14] - feq_14;
	f[cell * kNumDirections + 12] =
		feq_12 + f[cell * kNumDirections + 13] - feq_13;
}

__device__ __forceinline__
void mrt_collision_19(
	int cell,
	float* f,
	float* f_eq,
	float* f_sh,
	float rho,
	float ux,
	float uy,
	float uz,
	float Fx,
	float Fy,
	float Fz,
	float tau
) {
	float fi[kNumDirections];
	float feq[kNumDirections];
	float force[kNumDirections];
	float m[kNumDirections];
	float m_eq[kNumDirections];
	float m_force[kNumDirections];
	float m_post[kNumDirections];

	for (int l = 0; l < kNumDirections; l++) {
		fi[l] = f[cell * kNumDirections + l];
		feq[l] = equilibrium_19(l, rho, ux, uy, uz);
		f_eq[cell * kNumDirections + l] = feq[l];
		force[l] = guo_force_19(l, ux, uy, uz, Fx, Fy, Fz, tau);
	}

	for (int a = 0; a < kNumDirections; a++) {
		m[a] = 0.0f;
		m_eq[a] = 0.0f;
		m_force[a] = 0.0f;
		for (int l = 0; l < kNumDirections; l++) {
			m[a] += c_m_19[a][l] * fi[l];
			m_eq[a] += c_m_19[a][l] * feq[l];
			m_force[a] += c_m_19[a][l] * force[l];
		}
		m_post[a] =
			m[a]
			- c_s_19[a] * (m[a] - m_eq[a])
			+ m_force[a];
	}

	for (int l = 0; l < kNumDirections; l++) {
		float value = 0.0f;
		for (int a = 0; a < kNumDirections; a++) {
			value += c_m_inverse_19[l][a] * m_post[a];
		}
		f_sh[cell * kNumDirections + l] = value;
	}
}

__global__ void collision_19(
	bool* solid,
	float* rho_time,
	float* ux_time,
	float* uy_time,
	float* uz_time,
	float* f_eq,
	float* f_sh,
	float* f,
	int Nx,
	int Ny,
	int Nz,
	float* fx_field,
	float* fy_field,
	float* fz_field,
	float r
) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	if (k >= Nx || j >= Ny || i >= Nz) return;
	int cell = (i * Ny + j) * Nx + k;
	if (solid[cell]) return;

	float sum_x = 0.0f;
	float sum_y = 0.0f;
	float sum_z = 0.0f;
	for (int l = 0; l < kNumDirections; l++) {
		rho_time[cell] += f[cell * kNumDirections + l];
		sum_x += f[cell * kNumDirections + l] * c_e_i_19[l].x;
		sum_y += f[cell * kNumDirections + l] * c_e_i_19[l].y;
		sum_z += f[cell * kNumDirections + l] * c_e_i_19[l].z;
	}

	ux_time[cell] = (sum_x + 0.5f * fx_field[cell]) / rho_time[cell];
	uy_time[cell] = (sum_y + 0.5f * fy_field[cell]) / rho_time[cell];
	uz_time[cell] = (sum_z + 0.5f * fz_field[cell]) / rho_time[cell];

	mrt_collision_19(
		cell,
		f,
		f_eq,
		f_sh,
		rho_time[cell],
		ux_time[cell],
		uy_time[cell],
		uz_time[cell],
		fx_field[cell],
		fy_field[cell],
		fz_field[cell],
		r
	);
}

__global__ void ZouheBoundaryUpdate_19(
	int Nx,
	int Ny,
	int Nz,
	float* f_next,
	bool* solid,
	float ux_in,
	float uy_in,
	float uz_in
) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	int z = blockIdx.z * blockDim.z + threadIdx.z;
	if (x >= Nx || y >= Ny || z >= Nz) return;

	int cell = (z * Ny + y) * Nx + x;
	if (solid[cell]) return;

	bool Face =
		(x == 0 || x == Nx - 1)
		|| (y == 0 || y == Ny - 1)
		|| (z == 0 || z == Nz - 1);
	if (!Face) return;

	if (x == 0) {
		ZouheInletX19(f_next, ux_in, uy_in, uz_in, Nx, Ny);
	}
	if (x == Nx - 1) {
		// Zero-gradient outlet: copy the missing incoming populations
		// (e_x = -1: 2, 9, 10, 13, 14) from the last interior cell.
		int inner_cell = cell - 1;
		if (!solid[inner_cell]) {
			f_next[cell * kNumDirections + 2] =
				f_next[inner_cell * kNumDirections + 2];
			f_next[cell * kNumDirections + 9] =
				f_next[inner_cell * kNumDirections + 9];
			f_next[cell * kNumDirections + 10] =
				f_next[inner_cell * kNumDirections + 10];
			f_next[cell * kNumDirections + 13] =
				f_next[inner_cell * kNumDirections + 13];
			f_next[cell * kNumDirections + 14] =
				f_next[inner_cell * kNumDirections + 14];
		}
	}
}

__global__ void stream_19(
	int Nx,
	int Ny,
	int Nz,
	bool* solid,
	float* f_next,
	float* f_sh,
	float ux_in,
	float uy_in,
	float uz_in,
	float* d_drag,
	float* d_lift_y,
	float* d_lift_z
) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	if (k >= Nx || j >= Ny || i >= Nz) return;

	int cell = (i * Ny + j) * Nx + k;
	if (solid[cell]) return;

	for (int l = 0; l < kNumDirections; l++) {
		int nk = k + c_e_i_19[l].x;
		int nj = j + c_e_i_19[l].y;
		int ni = i + c_e_i_19[l].z;
		if (nk >= 0 && nk < Nx && nj >= 0 && nj < Ny && ni >= 0 && ni < Nz) {
			int next_cell = (ni * Ny + nj) * Nx + nk;
			if (solid[next_cell]) {
				const float bounced = f_sh[cell * kNumDirections + l];
				f_next[cell * kNumDirections + c_opposite_19[l]] =
					bounced;

				// Momentum exchange on body links only (exclude walls).
				const bool wall =
					nk == 0 || nk == Nx - 1
					|| nj == 0 || nj == Ny - 1
					|| ni == 0 || ni == Nz - 1;
				if (!wall) {
					const float ex = static_cast<float>(c_e_i_19[l].x);
					const float ey = static_cast<float>(c_e_i_19[l].y);
					const float ez = static_cast<float>(c_e_i_19[l].z);
					atomicAdd(d_drag, 2.0f * ex * bounced);
					atomicAdd(d_lift_y, 2.0f * ey * bounced);
					atomicAdd(d_lift_z, 2.0f * ez * bounced);
				}
			}
			else {
				f_next[next_cell * kNumDirections + l] =
					f_sh[cell * kNumDirections + l];
			}
		}
	}
}

__global__ void update_19(
	int Nx,
	int Ny,
	int Nz,
	float* f,
	float* rho_time,
	float* ux_time,
	float* uy_time,
	float* uz_time,
	bool* solid,
	float* f_next,
	float* fx_field,
	float* fy_field,
	float* fz_field
) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	if (k >= Nx || j >= Ny || i >= Nz) return;

	int cell = (i * Ny + j) * Nx + k;
	if (solid[cell]) {
		rho_time[cell] = 0.0f;
		ux_time[cell] = 0.0f;
		uy_time[cell] = 0.0f;
		uz_time[cell] = 0.0f;
		return;
	}

	float sum_x = 0.0f;
	float sum_y = 0.0f;
	float sum_z = 0.0f;
	float rho_new = 0.0f;
	for (int l = 0; l < kNumDirections; l++) {
		float fi = f_next[cell * kNumDirections + l];
		f[cell * kNumDirections + l] = fi;
		rho_new += fi;
		sum_x += fi * c_e_i_19[l].x;
		sum_y += fi * c_e_i_19[l].y;
		sum_z += fi * c_e_i_19[l].z;
	}

	rho_time[cell] = rho_new;
	if (rho_new > 0.0f) {
		ux_time[cell] = (sum_x + 0.5f * fx_field[cell]) / rho_new;
		uy_time[cell] = (sum_y + 0.5f * fy_field[cell]) / rho_new;
		uz_time[cell] = (sum_z + 0.5f * fz_field[cell]) / rho_new;
	}
	else {
		ux_time[cell] = 0.0f;
		uy_time[cell] = 0.0f;
		uz_time[cell] = 0.0f;
	}
}

namespace {

double mrt_basis_value(
	int row,
	const D3Q19::e& velocity
) {
	const double x = static_cast<double>(velocity.x);
	const double y = static_cast<double>(velocity.y);
	const double z = static_cast<double>(velocity.z);
	const double x2 = x * x;
	const double y2 = y * y;
	const double z2 = z * z;
	const double q2 = x2 + y2 + z2;

	if (row == 0) return 1.0;
	if (row == 1) return x;
	if (row == 2) return y;
	if (row == 3) return z;
	if (row == 4) return q2;
	if (row == 5) return q2 * q2;
	if (row == 6) return x * q2;
	if (row == 7) return y * q2;
	if (row == 8) return z * q2;
	if (row == 9) return x2 - y2;
	if (row == 10) return y2 - z2;
	if (row == 11) return x * y;
	if (row == 12) return x * z;
	if (row == 13) return y * z;
	if (row == 14) return x2 * y2;
	if (row == 15) return x2 * z2;
	if (row == 16) return x * y2;
	if (row == 17) return x2 * y;
	return y2 * z;
}

bool invert_mrt_matrix(
	const double input[kNumDirections][kNumDirections],
	double inverse[kNumDirections][kNumDirections]
) {
	double augmented[kNumDirections][2 * kNumDirections]{};

	for (int row = 0; row < kNumDirections; row++) {
		for (int column = 0; column < kNumDirections; column++) {
			augmented[row][column] = input[row][column];
			augmented[row][column + kNumDirections] =
				(row == column) ? 1.0 : 0.0;
		}
	}

	for (int column = 0; column < kNumDirections; column++) {
		int pivot = column;
		for (int row = column + 1; row < kNumDirections; row++) {
			if (std::abs(augmented[row][column])
				> std::abs(augmented[pivot][column])) {
				pivot = row;
			}
		}
		if (std::abs(augmented[pivot][column]) < 1.0e-12) {
			return false;
		}

		if (pivot != column) {
			for (int j = 0; j < 2 * kNumDirections; j++) {
				std::swap(augmented[pivot][j], augmented[column][j]);
			}
		}

		double diagonal = augmented[column][column];
		for (int j = 0; j < 2 * kNumDirections; j++) {
			augmented[column][j] /= diagonal;
		}

		for (int row = 0; row < kNumDirections; row++) {
			if (row == column) continue;
			double factor = augmented[row][column];
			for (int j = 0; j < 2 * kNumDirections; j++) {
				augmented[row][j] -= factor * augmented[column][j];
			}
		}
	}

	for (int row = 0; row < kNumDirections; row++) {
		for (int column = 0; column < kNumDirections; column++) {
			inverse[row][column] =
				augmented[row][column + kNumDirections];
		}
	}
	return true;
}

void initialize_mrt(
	const D3Q19::e e_i[kNumDirections],
	float tau
) {
	double h_m[kNumDirections][kNumDirections]{};
	double h_m_inverse[kNumDirections][kNumDirections]{};
	float h_m_float[kNumDirections][kNumDirections]{};
	float h_m_inverse_float[kNumDirections][kNumDirections]{};
	float h_s[kNumDirections]{};

	for (int row = 0; row < kNumDirections; row++) {
		for (int column = 0; column < kNumDirections; column++) {
			h_m[row][column] = mrt_basis_value(row, e_i[column]);
		}
	}

	if (!invert_mrt_matrix(h_m, h_m_inverse)) {
		std::exit(EXIT_FAILURE);
	}

	for (int row = 0; row < kNumDirections; row++) {
		for (int column = 0; column < kNumDirections; column++) {
			h_m_float[row][column] = static_cast<float>(h_m[row][column]);
			h_m_inverse_float[row][column] =
				static_cast<float>(h_m_inverse[row][column]);
		}
	}

	h_s[0] = 0.0f;
	h_s[1] = 0.0f;
	h_s[2] = 0.0f;
	h_s[3] = 0.0f;
	h_s[4] = 1.4f;
	h_s[5] = 1.4f;
	h_s[6] = 1.2f;
	h_s[7] = 1.2f;
	h_s[8] = 1.2f;
	h_s[9] = 1.0f / tau;
	h_s[10] = 1.0f / tau;
	h_s[11] = 1.0f / tau;
	h_s[12] = 1.0f / tau;
	h_s[13] = 1.0f / tau;
	h_s[14] = 1.6f;
	h_s[15] = 1.6f;
	h_s[16] = 1.6f;
	h_s[17] = 1.6f;
	h_s[18] = 1.6f;

	D3Q19_CUDA_CHECK(cudaMemcpyToSymbol(
		c_m_19,
		h_m_float,
		sizeof(h_m_float)));
	D3Q19_CUDA_CHECK(cudaMemcpyToSymbol(
		c_m_inverse_19,
		h_m_inverse_float,
		sizeof(h_m_inverse_float)));
	D3Q19_CUDA_CHECK(cudaMemcpyToSymbol(
		c_s_19,
		h_s,
		sizeof(h_s)));
}

}

void D3Q19::initialize_ptr() {
	const size_t cells =
		static_cast<size_t>(Nx)
		* static_cast<size_t>(Ny)
		* static_cast<size_t>(Nz);

	std::vector<float> h_rho(cells);
	std::vector<float> h_ux(cells);
	std::vector<float> h_uy(cells);
	std::vector<float> h_uz(cells);
	std::vector<float> h_f(cells * kNumDirections);
	std::vector<unsigned char> h_solid(cells, 0);

	for (size_t i = 0; i < static_cast<size_t>(Nz); i++) {
		for (size_t j = 0; j < static_cast<size_t>(Ny); j++) {
			for (size_t k = 0; k < static_cast<size_t>(Nx); k++) {
				const size_t cell = (i * Ny + j) * Nx + k;
				h_rho[cell] = init_rho;
				h_ux[cell] = init_ux;
				h_uy[cell] = init_uy;
				h_uz[cell] = init_uz;
				for (int l = 0; l < kNumDirections; l++) {
					float eu =
						e_i[l].x * h_ux[cell]
						+ e_i[l].y * h_uy[cell]
						+ e_i[l].z * h_uz[cell];
					float u2 =
						h_ux[cell] * h_ux[cell]
						+ h_uy[cell] * h_uy[cell]
						+ h_uz[cell] * h_uz[cell];
					h_f[cell * kNumDirections + l] =
						w_i[l] * h_rho[cell] * (
							1.0f
							+ 3.0f * eu
							+ 4.5f * eu * eu
							- 1.5f * u2
							);
				}
			}
		}
	}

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

	D3Q19_CUDA_CHECK(cudaMemcpy(
		rho, h_rho.data(),
		cells * sizeof(float),
		cudaMemcpyHostToDevice));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		ux, h_ux.data(),
		cells * sizeof(float),
		cudaMemcpyHostToDevice));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		uy, h_uy.data(),
		cells * sizeof(float),
		cudaMemcpyHostToDevice));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		uz, h_uz.data(),
		cells * sizeof(float),
		cudaMemcpyHostToDevice));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		solid, h_solid.data(),
		cells * sizeof(unsigned char),
		cudaMemcpyHostToDevice));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		f, h_f.data(),
		cells * kNumDirections * sizeof(float),
		cudaMemcpyHostToDevice));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		f_eq, h_f.data(),
		cells * kNumDirections * sizeof(float),
		cudaMemcpyHostToDevice));

	D3Q19_CUDA_CHECK(cudaMemset(
		f_next, 0,
		cells * kNumDirections * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(
		f_sh, 0,
		cells * kNumDirections * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(
		rho_time, 0,
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(
		ux_time, 0,
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(
		uy_time, 0,
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(
		uz_time, 0,
		cells * sizeof(float)));
}

void D3Q19::initialize() {
	e_i[0] = { 0, 0, 0 };
	e_i[1] = { 1, 0, 0 };
	e_i[2] = { -1, 0, 0 };
	e_i[3] = { 0, 1, 0 };
	e_i[4] = { 0, -1, 0 };
	e_i[5] = { 0, 0, 1 };
	e_i[6] = { 0, 0, -1 };
	e_i[7] = { 1, 1, 0 };
	e_i[8] = { 1, -1, 0 };
	e_i[9] = { -1, 1, 0 };
	e_i[10] = { -1, -1, 0 };
	e_i[11] = { 1, 0, 1 };
	e_i[12] = { 1, 0, -1 };
	e_i[13] = { -1, 0, 1 };
	e_i[14] = { -1, 0, -1 };
	e_i[15] = { 0, 1, 1 };
	e_i[16] = { 0, 1, -1 };
	e_i[17] = { 0, -1, 1 };
	e_i[18] = { 0, -1, -1 };

	w_i[0] = 1.0f / 3.0f;
	for (int i = 1; i <= 6; i++) {
		w_i[i] = 1.0f / 18.0f;
	}
	for (int i = 7; i < kNumDirections; i++) {
		w_i[i] = 1.0f / 36.0f;
	}

	D3Q19_CUDA_CHECK(cudaMemcpyToSymbol(
		c_e_i_19,
		e_i,
		sizeof(e_i)));
	D3Q19_CUDA_CHECK(cudaMemcpyToSymbol(
		c_w_i_19,
		w_i,
		sizeof(w_i)));

	initialize_mrt(e_i, r);
}

D3Q19::D3Q19(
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
	float uz_in
) {
	this->Nx = Nx;
	this->Ny = Ny;
	this->Nz = Nz;
	this->r = r;
	this->init_ux = init_ux;
	this->init_uy = init_uy;
	this->init_uz = init_uz;
	this->init_rho = init_rho;
	this->fx_field = fx_field;
	this->fy_field = fy_field;
	this->fz_field = fz_field;
	this->d_fx_field = nullptr;
	this->d_fy_field = nullptr;
	this->d_fz_field = nullptr;
	this->glb_f = glb_f;
	this->ux_in = ux_in;
	this->uy_in = uy_in;
	this->uz_in = uz_in;
	this->f = nullptr;
	this->f_next = nullptr;
	this->rho = nullptr;
	this->ux = nullptr;
	this->uy = nullptr;
	this->uz = nullptr;
	this->solid = nullptr;
	this->f_eq = nullptr;
	this->f_sh = nullptr;
	this->rho_time = nullptr;
	this->ux_time = nullptr;
	this->uy_time = nullptr;
	this->uz_time = nullptr;
	this->vorticity = nullptr;
	this->omega_x = nullptr;
	this->omega_y = nullptr;
	this->omega_z = nullptr;
	this->d_drag = nullptr;
	this->d_lift_y = nullptr;
	this->d_lift_z = nullptr;

	const size_t cells =
		static_cast<size_t>(Nx)
		* static_cast<size_t>(Ny)
		* static_cast<size_t>(Nz);
	const size_t distributions = cells * kNumDirections;

	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->f),
		distributions * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->f_next),
		distributions * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->rho),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->ux),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->uy),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->uz),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->solid),
		cells * sizeof(bool)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->f_eq),
		distributions * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->f_sh),
		distributions * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->rho_time),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->ux_time),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->uy_time),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->uz_time),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->d_fx_field),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->d_fy_field),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->d_fz_field),
		cells * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->d_drag),
		sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->d_lift_y),
		sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMalloc(
		reinterpret_cast<void**>(&this->d_lift_z),
		sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(this->d_drag, 0, sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(this->d_lift_y, 0, sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(this->d_lift_z, 0, sizeof(float)));

	D3Q19_CUDA_CHECK(cudaMemcpy(
		d_fx_field,
		fx_field,
		cells * sizeof(float),
		cudaMemcpyHostToDevice));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		d_fy_field,
		fy_field,
		cells * sizeof(float),
		cudaMemcpyHostToDevice));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		d_fz_field,
		fz_field,
		cells * sizeof(float),
		cudaMemcpyHostToDevice));
	D3Q19_CUDA_CHECK(cudaMemset(
		solid,
		0,
		cells * sizeof(bool)));

	initialize();
	initialize_ptr();
}

D3Q19::~D3Q19() {
	delete[] vorticity;
	vorticity = nullptr;
	delete[] omega_x;
	omega_x = nullptr;
	delete[] omega_y;
	omega_y = nullptr;
	delete[] omega_z;
	omega_z = nullptr;
	if (f) cudaFree(f);
	if (f_next) cudaFree(f_next);
	if (rho) cudaFree(rho);
	if (ux) cudaFree(ux);
	if (uy) cudaFree(uy);
	if (uz) cudaFree(uz);
	if (solid) cudaFree(solid);
	if (f_eq) cudaFree(f_eq);
	if (f_sh) cudaFree(f_sh);
	if (rho_time) cudaFree(rho_time);
	if (ux_time) cudaFree(ux_time);
	if (uy_time) cudaFree(uy_time);
	if (uz_time) cudaFree(uz_time);
	if (d_fx_field) cudaFree(d_fx_field);
	if (d_fy_field) cudaFree(d_fy_field);
	if (d_fz_field) cudaFree(d_fz_field);
	if (d_drag) cudaFree(d_drag);
	if (d_lift_y) cudaFree(d_lift_y);
	if (d_lift_z) cudaFree(d_lift_z);
}

void D3Q19::step() {
	dim3 blockDim(8, 8, 4);
	dim3 gridDim(
		(Nx + blockDim.x - 1) / blockDim.x,
		(Ny + blockDim.y - 1) / blockDim.y,
		(Nz + blockDim.z - 1) / blockDim.z
	);
	const size_t cells =
		static_cast<size_t>(Nx)
		* static_cast<size_t>(Ny)
		* static_cast<size_t>(Nz);

	D3Q19_CUDA_CHECK(cudaMemset(
		rho_time,
		0,
		cells * sizeof(float)));
	collision_19<<<gridDim, blockDim>>>(
		solid,
		rho_time,
		ux_time,
		uy_time,
		uz_time,
		f_eq,
		f_sh,
		f,
		Nx,
		Ny,
		Nz,
		d_fx_field,
		d_fy_field,
		d_fz_field,
		r
	);
	D3Q19_CUDA_CHECK(cudaGetLastError());

	D3Q19_CUDA_CHECK(cudaMemset(
		f_next,
		0,
		cells * kNumDirections * sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(d_drag, 0, sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(d_lift_y, 0, sizeof(float)));
	D3Q19_CUDA_CHECK(cudaMemset(d_lift_z, 0, sizeof(float)));
	stream_19<<<gridDim, blockDim>>>(
		Nx,
		Ny,
		Nz,
		solid,
		f_next,
		f_sh,
		ux_in,
		uy_in,
		uz_in,
		d_drag,
		d_lift_y,
		d_lift_z
	);
	D3Q19_CUDA_CHECK(cudaGetLastError());

	ZouheBoundaryUpdate_19<<<gridDim, blockDim>>>(
		Nx,
		Ny,
		Nz,
		f_next,
		solid,
		ux_in,
		uy_in,
		uz_in
	);
	D3Q19_CUDA_CHECK(cudaGetLastError());

	update_19<<<gridDim, blockDim>>>(
		Nx,
		Ny,
		Nz,
		f,
		rho_time,
		ux_time,
		uy_time,
		uz_time,
		solid,
		f_next,
		d_fx_field,
		d_fy_field,
		d_fz_field
	);
	D3Q19_CUDA_CHECK(cudaGetLastError());
	D3Q19_CUDA_CHECK(cudaDeviceSynchronize());

	float h_drag = 0.0f;
	float h_lift_y = 0.0f;
	float h_lift_z = 0.0f;
	D3Q19_CUDA_CHECK(cudaMemcpy(
		&h_drag, d_drag, sizeof(float), cudaMemcpyDeviceToHost));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		&h_lift_y, d_lift_y, sizeof(float), cudaMemcpyDeviceToHost));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		&h_lift_z, d_lift_z, sizeof(float), cudaMemcpyDeviceToHost));
	drag_sum += static_cast<double>(h_drag);
	lift_y_sum += static_cast<double>(h_lift_y);
	lift_z_sum += static_cast<double>(h_lift_z);
	++force_samples;
}

float D3Q19::MeanDragX() const {
	return force_samples > 0
		? static_cast<float>(drag_sum / static_cast<double>(force_samples))
		: 0.0f;
}

float D3Q19::MeanLiftY() const {
	return force_samples > 0
		? static_cast<float>(lift_y_sum / static_cast<double>(force_samples))
		: 0.0f;
}

float D3Q19::MeanLiftZ() const {
	return force_samples > 0
		? static_cast<float>(lift_z_sum / static_cast<double>(force_samples))
		: 0.0f;
}

void D3Q19::CalculateVorticity() {
	const size_t cells =
		static_cast<size_t>(Nx)
		* static_cast<size_t>(Ny)
		* static_cast<size_t>(Nz);

	if (vorticity == nullptr) {
		vorticity = new float[cells] {};
	}
	if (omega_x == nullptr) {
		omega_x = new float[cells] {};
	}
	if (omega_y == nullptr) {
		omega_y = new float[cells] {};
	}
	if (omega_z == nullptr) {
		omega_z = new float[cells] {};
	}

	std::vector<unsigned char> h_solid(cells);
	std::vector<float> h_ux_time(cells);
	std::vector<float> h_uy_time(cells);
	std::vector<float> h_uz_time(cells);

	D3Q19_CUDA_CHECK(cudaMemcpy(
		h_solid.data(),
		solid,
		cells * sizeof(unsigned char),
		cudaMemcpyDeviceToHost));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		h_ux_time.data(),
		ux_time,
		cells * sizeof(float),
		cudaMemcpyDeviceToHost));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		h_uy_time.data(),
		uy_time,
		cells * sizeof(float),
		cudaMemcpyDeviceToHost));
	D3Q19_CUDA_CHECK(cudaMemcpy(
		h_uz_time.data(),
		uz_time,
		cells * sizeof(float),
		cudaMemcpyDeviceToHost));

	std::fill(vorticity, vorticity + cells, 0.0f);
	std::fill(omega_x, omega_x + cells, 0.0f);
	std::fill(omega_y, omega_y + cells, 0.0f);
	std::fill(omega_z, omega_z + cells, 0.0f);

	for (int z = 1; z < Nz - 1; z++) {
		for (int y = 1; y < Ny - 1; y++) {
			for (int x = 1; x < Nx - 1; x++) {
				int id = (z * Ny + y) * Nx + x;
				if (h_solid[id] != 0) continue;

				float duy_dx =
					(h_uy_time[id + 1] - h_uy_time[id - 1]) / 2.0f;
				float dux_dy =
					(h_ux_time[id + Nx] - h_ux_time[id - Nx]) / 2.0f;
				float duz_dy =
					(h_uz_time[id + Nx] - h_uz_time[id - Nx]) / 2.0f;
				float duy_dz =
					(h_uy_time[id + Nx * Ny]
					- h_uy_time[id - Nx * Ny]) / 2.0f;
				float dux_dz =
					(h_ux_time[id + Nx * Ny]
					- h_ux_time[id - Nx * Ny]) / 2.0f;
				float duz_dx =
					(h_uz_time[id + 1] - h_uz_time[id - 1]) / 2.0f;

				float vorticity_x = duz_dy - duy_dz;
				float vorticity_y = dux_dz - duz_dx;
				float vorticity_z = duy_dx - dux_dy;
				omega_x[id] = vorticity_x;
				omega_y[id] = vorticity_y;
				omega_z[id] = vorticity_z;
				vorticity[id] = sqrtf(
					vorticity_x * vorticity_x
					+ vorticity_y * vorticity_y
					+ vorticity_z * vorticity_z
					);
			}
		}
	}
}

}
