#include "D3Q15.cuh"

namespace lbm::d3q15 {

__constant__ D3Q15::e c_e_i[kNumDirections];
__constant__ float c_w_i[kNumDirections];
__constant__ int oppsite[kNumDirections] = { 0,4,5,6,1,2,3,14,13,12,11,10,9,8,7 };

__device__ float guo_force(
	int i,
	float ux,
	float uy,
	float uz,
	float Fx,
	float Fy,
	float Fz,
	float tau
) {
	float ex = c_e_i[i].x;
	float ey = c_e_i[i].y;

	float ez = c_e_i[i].z;

	float eu = ex * ux + ey * uy + ez * uz;
	float ef = ex * Fx + ey * Fy + ez * Fz;
	float uf = ux * Fx + uy * Fy + uz * Fz;

	float term =
		3.0f * ((ex - ux) * Fx + (ey - uy) * Fy + (ez - uz) * Fz)
		+ 9.0f * eu * ef;

	return c_w_i[i] * (1.0f - 0.5f / tau) * term;
}

__device__ __forceinline__
void ZouheInletX(float* f, float ux, float uy, float uz, int Nx, int Ny) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	int cell = (i * Ny + j) * Nx + k;
	float rho = (
		f[cell * kNumDirections + 0] + f[cell * kNumDirections + 2] + f[cell * kNumDirections + 3] + f[cell * kNumDirections + 5] + f[cell * kNumDirections + 6]
		+ 2.0f * (f[cell * kNumDirections + 4] + f[cell * kNumDirections + 11] + f[cell * kNumDirections + 12] + f[cell * kNumDirections + 13] + f[cell * kNumDirections + 14])
		) / (1.0f - ux);

	f[cell * kNumDirections + 1] = f[cell * kNumDirections + 4] + (2.0f / 3.0f) * rho * ux;
	f[cell * kNumDirections + 7] = f[cell * kNumDirections + 14] + (1.0f / 12.0f) * rho * (ux + uy + uz);
	f[cell * kNumDirections + 8] = f[cell * kNumDirections + 13] + (1.0f / 12.0f) * rho * (ux + uy - uz);
	f[cell * kNumDirections + 9] = f[cell * kNumDirections + 12] + (1.0f / 12.0f) * rho * (ux - uy + uz);
	f[cell * kNumDirections + 10] = f[cell * kNumDirections + 11] + (1.0f / 12.0f) * rho * (ux - uy - uz);
}

__device__ __forceinline__
void ZouheInletY(float* f, float ux, float uy, float uz, int Nx, int Ny) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	int cell = (i * Ny + j) * Nx + k;
	float rho = (
		f[cell * kNumDirections + 0] + f[cell * kNumDirections + 1] + f[cell * kNumDirections + 3] + f[cell * kNumDirections + 4] + f[cell * kNumDirections + 6]
		+ 2.0f * (f[cell * kNumDirections + 5] + f[cell * kNumDirections + 9] + f[cell * kNumDirections + 10] + f[cell * kNumDirections + 13] + f[cell * kNumDirections + 14])
		) / (1.0f - uy);

	f[cell * kNumDirections + 2] = f[cell * kNumDirections + 5] + (2.0f / 3.0f) * rho * uy;
	f[cell * kNumDirections + 7] = f[cell * kNumDirections + 14] + (1.0f / 12.0f) * rho * (ux + uy + uz);
	f[cell * kNumDirections + 8] = f[cell * kNumDirections + 13] + (1.0f / 12.0f) * rho * (ux + uy - uz);
	f[cell * kNumDirections + 11] = f[cell * kNumDirections + 10] + (1.0f / 12.0f) * rho * (-ux + uy + uz);
	f[cell * kNumDirections + 12] = f[cell * kNumDirections + 9] + (1.0f / 12.0f) * rho * (-ux + uy - uz);
}

__device__ __forceinline__
void ZouheInletZ(float* f, float ux, float uy, float uz, int Nx, int Ny) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	int cell = (i * Ny + j) * Nx + k;
	float rho = (
		f[cell * kNumDirections + 0] + f[cell * kNumDirections + 1] + f[cell * kNumDirections + 2] + f[cell * kNumDirections + 4] + f[cell * kNumDirections + 5]
		+ 2.0f * (f[cell * kNumDirections + 6] + f[cell * kNumDirections + 8] + f[cell * kNumDirections + 10] + f[cell * kNumDirections + 12] + f[cell * kNumDirections + 14])
		) / (1.0f - uz);

	f[cell * kNumDirections + 3] = f[cell * kNumDirections + 6] + (2.0f / 3.0f) * rho * uz;
	f[cell * kNumDirections + 7] = f[cell * kNumDirections + 14] + (1.0f / 12.0f) * rho * (ux + uy + uz);
	f[cell * kNumDirections + 9] = f[cell * kNumDirections + 12] + (1.0f / 12.0f) * rho * (ux - uy + uz);
	f[cell * kNumDirections + 11] = f[cell * kNumDirections + 10] + (1.0f / 12.0f) * rho * (-ux + uy + uz);
	f[cell * kNumDirections + 13] = f[cell * kNumDirections + 8] + (1.0f / 12.0f) * rho * (-ux - uy + uz);
}

__device__ __forceinline__
float ZouheEquilibrium(
	int l,
	float rho,
	float ux,
	float uy,
	float uz
) {
	float eu =
		c_e_i[l].x * ux
		+ c_e_i[l].y * uy
		+ c_e_i[l].z * uz;

	float u2 =
		ux * ux
		+ uy * uy
		+ uz * uz;

	return c_w_i[l] * rho * (
		1.0f
		+ 3.0f * eu
		+ 4.5f * eu * eu
		- 1.5f * u2
		);
}

__device__ __forceinline__
void ZouheOutletX(float* f, float rho, float uy, float uz, int Nx, int Ny) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	int cell = (i * Ny + j) * Nx + k;
	float ux = (
		f[cell * kNumDirections + 0] + f[cell * kNumDirections + 2] + f[cell * kNumDirections + 3] + f[cell * kNumDirections + 5] + f[cell * kNumDirections + 6]
		+ 2.0f * (f[cell * kNumDirections + 1] + f[cell * kNumDirections + 7] + f[cell * kNumDirections + 8] + f[cell * kNumDirections + 9] + f[cell * kNumDirections + 10])
		) / rho - 1.0f;

	if (!(ux >= 0.0f && ux <= 0.1f)) {
		ux = 0.0f;
	}

	if (!(uy >= -0.1f && uy <= 0.1f)) {
		uy = 0.0f;
	}

	if (!(uz >= -0.1f && uz <= 0.1f)) {
		uz = 0.0f;
	}

	float feq_1 =
		ZouheEquilibrium(1, rho, ux, uy, uz);
	float feq_4 =
		ZouheEquilibrium(4, rho, ux, uy, uz);

	float feq_7 =
		ZouheEquilibrium(7, rho, ux, uy, uz);
	float feq_14 =
		ZouheEquilibrium(14, rho, ux, uy, uz);

	float feq_8 =
		ZouheEquilibrium(8, rho, ux, uy, uz);
	float feq_13 =
		ZouheEquilibrium(13, rho, ux, uy, uz);

	float feq_9 =
		ZouheEquilibrium(9, rho, ux, uy, uz);
	float feq_12 =
		ZouheEquilibrium(12, rho, ux, uy, uz);

	float feq_10 =
		ZouheEquilibrium(10, rho, ux, uy, uz);
	float feq_11 =
		ZouheEquilibrium(11, rho, ux, uy, uz);

	f[cell * kNumDirections + 4] =
		feq_4
		+ f[cell * kNumDirections + 1]
		- feq_1;

	f[cell * kNumDirections + 11] =
		feq_11
		+ f[cell * kNumDirections + 10]
		- feq_10;

	f[cell * kNumDirections + 12] =
		feq_12
		+ f[cell * kNumDirections + 9]
		- feq_9;

	f[cell * kNumDirections + 13] =
		feq_13
		+ f[cell * kNumDirections + 8]
		- feq_8;

	f[cell * kNumDirections + 14] =
		feq_14
		+ f[cell * kNumDirections + 7]
		- feq_7;
}

__device__ __forceinline__
void ZouheOutletY(float* f, float rho, float ux, float uz, int Nx, int Ny) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	int cell = (i * Ny + j) * Nx + k;
	float uy = (
		f[cell * kNumDirections + 0] + f[cell * kNumDirections + 1] + f[cell * kNumDirections + 3] + f[cell * kNumDirections + 4] + f[cell * kNumDirections + 6]
		+ 2.0f * (f[cell * kNumDirections + 2] + f[cell * kNumDirections + 7] + f[cell * kNumDirections + 8] + f[cell * kNumDirections + 11] + f[cell * kNumDirections + 12])
		) / rho - 1.0f;

	f[cell * kNumDirections + 5] = f[cell * kNumDirections + 2] - (2.0f / 3.0f) * rho * uy;
	f[cell * kNumDirections + 9] = f[cell * kNumDirections + 12] - (1.0f / 12.0f) * rho * (-ux + uy - uz);
	f[cell * kNumDirections + 10] = f[cell * kNumDirections + 11] - (1.0f / 12.0f) * rho * (-ux + uy + uz);
	f[cell * kNumDirections + 13] = f[cell * kNumDirections + 8] - (1.0f / 12.0f) * rho * (ux + uy - uz);
	f[cell * kNumDirections + 14] = f[cell * kNumDirections + 7] - (1.0f / 12.0f) * rho * (ux + uy + uz);
}

__device__ __forceinline__
void ZouheOutletZ(float* f, float rho, float ux, float uy, int Nx, int Ny) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	int cell = (i * Ny + j) * Nx + k;
	float uz = (
		f[cell * kNumDirections + 0] + f[cell * kNumDirections + 1] + f[cell * kNumDirections + 2] + f[cell * kNumDirections + 4] + f[cell * kNumDirections + 5]
		+ 2.0f * (f[cell * kNumDirections + 3] + f[cell * kNumDirections + 7] + f[cell * kNumDirections + 9] + f[cell * kNumDirections + 11] + f[cell * kNumDirections + 13])
		) / rho - 1.0f;

	f[cell * kNumDirections + 6] = f[cell * kNumDirections + 3] - (2.0f / 3.0f) * rho * uz;
	f[cell * kNumDirections + 8] = f[cell * kNumDirections + 13] - (1.0f / 12.0f) * rho * (-ux - uy + uz);
	f[cell * kNumDirections + 10] = f[cell * kNumDirections + 11] - (1.0f / 12.0f) * rho * (-ux + uy + uz);
	f[cell * kNumDirections + 12] = f[cell * kNumDirections + 9] - (1.0f / 12.0f) * rho * (ux - uy + uz);
	f[cell * kNumDirections + 14] = f[cell * kNumDirections + 7] - (1.0f / 12.0f) * rho * (ux + uy + uz);
}

void D3Q15::initialize_ptr() {
	const size_t cells = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
	std::vector<float> h_rho(cells);
	std::vector<float> h_ux(cells);
	std::vector<float> h_uy(cells);
	std::vector<float> h_uz(cells);
	std::vector<float> h_f_eq(cells * kNumDirections);
	std::vector<float> h_f(cells * kNumDirections);
	std::vector<unsigned char> h_solid(cells, 0);

	for (size_t i = 0;i < static_cast<size_t>(Nz);i++) {
		for (size_t j = 0;j < static_cast<size_t>(Ny);j++) {
			//test1:simulate some disturb
			//pointer_to_rho[cell] =
			//	(i == Ny / 2 && j == Nx / 2) ? 1.1f : 1.0f;
			for (size_t k = 0;k < static_cast<size_t>(Nx);k++) {
				const size_t cell = (i * Ny + j) * Nx + k;
				h_rho[cell] = init_rho;
				h_ux[cell] = init_ux;
				h_uy[cell] = init_uy;
				h_uz[cell] = init_uz;
				for (int l = 0;l < kNumDirections;l++) {
					float vec_mul = e_i[l].x * h_ux[cell] + e_i[l].y * h_uy[cell] + e_i[l].z * h_uz[cell];
					h_f_eq[(cell) * kNumDirections + l] = w_i[l] * h_rho[cell] * (1.0f + 3.0f * (vec_mul)+(9.0f / 2.0f) * (vec_mul) * (vec_mul)-(3.0f / 2.0f) * (h_uy[cell] * h_uy[cell] + h_ux[cell] * h_ux[cell] + h_uz[cell] * h_uz[cell]));
					h_f[(cell) * kNumDirections + l] = h_f_eq[(cell) * kNumDirections + l];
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
	CUDA_CHECK(cudaMemcpy(
		rho, h_rho.data(),
		Nx * Ny * Nz * sizeof(float),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(
		ux, h_ux.data(),
		Nx * Ny * Nz * sizeof(float),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(
		uy, h_uy.data(),
		Nx * Ny * Nz * sizeof(float),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(
		uz, h_uz.data(),
		Nx * Ny * Nz * sizeof(float),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(
		f, h_f.data(),
		Nx * Ny * Nz * kNumDirections * sizeof(float),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(
		f_eq, h_f.data(),
		Nx * Ny * Nz * kNumDirections * sizeof(float),
		cudaMemcpyHostToDevice));


	CUDA_CHECK(cudaMemset(
		f_next, 0,
		Nx * Ny * Nz * kNumDirections * sizeof(float)));

	CUDA_CHECK(cudaMemset(
		f_sh, 0,
		Nx * Ny * Nz * kNumDirections * sizeof(float)));

	CUDA_CHECK(cudaMemset(
		rho_time, 0,
		Nx * Ny * Nz * sizeof(float)));

	CUDA_CHECK(cudaMemset(
		ux_time, 0,
		Nx * Ny * Nz * sizeof(float)));

	CUDA_CHECK(cudaMemset(
		uy_time, 0,
		Nx * Ny * Nz * sizeof(float)));

	CUDA_CHECK(cudaMemset(
		uz_time, 0,
		Nx * Ny * Nz * sizeof(float)));


}

void D3Q15::initialize() {
	for (int i = 0;i < kNumDirections;i++) {
		switch (i) {
		case 0: {
			e_i[i].x = 0;
			e_i[i].y = 0;
			e_i[i].z = 0;
			w_i[i] = (2.0f / 9.0f);
			break;
		}
		case 1: {
			e_i[i].x = 1;
			e_i[i].y = 0;
			e_i[i].z = 0;
			w_i[i] = (1.0f / 9.0f);
			break;
		}
		case 2: {
			e_i[i].x = 0;
			e_i[i].y = 1;
			e_i[i].z = 0;
			w_i[i] = (1.0f / 9.0f);
			break;
		}
		case 3: {
			e_i[i].x = 0;
			e_i[i].y = 0;
			e_i[i].z = 1;
			w_i[i] = (1.0f / 9.0f);
			break;
		}
		case 4: {
			e_i[i].x = -1;
			e_i[i].y = 0;
			e_i[i].z = 0;
			w_i[i] = (1.0f / 9.0f);
			break;
		}
		case 5: {
			e_i[i].x = 0;
			e_i[i].y = -1;
			e_i[i].z = 0;
			w_i[i] = (1.0f / 9.0f);
			break;
		}
		case 6: {
			e_i[i].x = 0;
			e_i[i].y = 0;
			e_i[i].z = -1;
			w_i[i] = (1.0f / 9.0f);
			break;
		}
		case 7: {
			e_i[i].x = 1;
			e_i[i].y = 1;
			e_i[i].z = 1;
			w_i[i] = (1.0f / 72.0f);
			break;
		}
		case 8: {
			e_i[i].x = 1;
			e_i[i].y = 1;
			e_i[i].z = -1;
			w_i[i] = (1.0f / 72.0f);
			break;
		}
		case 9: {
			e_i[i].x = 1;
			e_i[i].y = -1;
			e_i[i].z = 1;
			w_i[i] = (1.0f / 72.0f);
			break;
		}
		case 10: {
			e_i[i].x = 1;
			e_i[i].y = -1;
			e_i[i].z = -1;
			w_i[i] = (1.0f / 72.0f);
			break;
		}
		case 11: {
			e_i[i].x = -1;
			e_i[i].y = 1;
			e_i[i].z = 1;
			w_i[i] = (1.0f / 72.0f);
			break;
		}
		case 12: {
			e_i[i].x = -1;
			e_i[i].y = 1;
			e_i[i].z = -1;
			w_i[i] = (1.0f / 72.0f);
			break;
		}
		case 13: {
			e_i[i].x = -1;
			e_i[i].y = -1;
			e_i[i].z = 1;
			w_i[i] = (1.0f / 72.0f);
			break;
		}
		case 14: {
			e_i[i].x = -1;
			e_i[i].y = -1;
			e_i[i].z = -1;
			w_i[i] = (1.0f / 72.0f);
			break;
		}
		}
	}
	CUDA_CHECK(cudaMemcpyToSymbol(
		c_e_i, e_i, sizeof(e_i)));

	CUDA_CHECK(cudaMemcpyToSymbol(
		c_w_i, w_i, sizeof(w_i)));
}

// run on host
D3Q15::D3Q15(int Nx, int Ny, int Nz, float r, float init_ux, float init_uy, float init_uz, float init_rho, float* fx_field, float* fy_field, float* fz_field,bool glb_f, float ux_in, float uy_in, float uz_in) {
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
	this->f = nullptr; //float : 4Bytes
	this->f_next = nullptr; //float : 4Bytes
	this->rho = nullptr;
	this->ux = nullptr;
	this->uy = nullptr;
	this->uz = nullptr;
	this->solid = nullptr;
	this->f_eq = nullptr;
	this->f_sh = nullptr;
	rho_time = nullptr;
	ux_time = nullptr;
	uy_time = nullptr;
	uz_time = nullptr;
	vorticity = nullptr;
	omega_x = nullptr;
	omega_y = nullptr;
	omega_z = nullptr;
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->f), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * kNumDirections * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->f_next), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * kNumDirections * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->rho), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->ux), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->uy), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->uz), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->solid), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(bool)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->f_eq), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * kNumDirections * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->f_sh), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * kNumDirections * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&rho_time), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ux_time), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&uy_time), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&uz_time), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_fx_field), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_fy_field), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_fz_field), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	CUDA_CHECK(cudaMemcpy(d_fx_field, fx_field, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_fy_field, fy_field, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_fz_field, fz_field, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemset(solid, 0, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(bool)));
	initialize();
	// test: Poiseuille stream
	// boundary
	//for (int y = 0;y < Ny;y++) {
	//	for (int x = 0;x < Nx;x++) {
	//		if (y == 0 || y == Ny - 1) {
	//			this ->solid[y * Nx + x] = true;
	//		}
	//	}
	//}
	initialize_ptr();
}

D3Q15::~D3Q15() {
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
}


__global__ void collision(bool* solid, float* rho_time, float* ux_time, float* uy_time, float* uz_time, float* f_eq, float* f_sh, float* f, int Nx, int Ny, int Nz, float* fx_field, float* fy_field, float* fz_field, float r) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	if (k >= Nx || j >= Ny || i >= Nz) return;
	int cell = (i * Ny + j) * Nx + k;
	if (solid[cell]) {
		return;
	}
	float sum_x = 0.0f;
	float sum_y = 0.0f;
	float sum_z = 0.0f;
	for (int l = 0;l < kNumDirections;l++) {
		rho_time[cell] += f[cell * kNumDirections + l];
		sum_x += f[cell * kNumDirections + l] * c_e_i[l].x;
		sum_y += f[cell * kNumDirections + l] * c_e_i[l].y;
		sum_z += f[cell * kNumDirections + l] * c_e_i[l].z;
	}
	ux_time[cell] = (sum_x + 0.5f * fx_field[cell]) / rho_time[cell];
	uy_time[cell] = (sum_y + 0.5f * fy_field[cell]) / rho_time[cell];
	uz_time[cell] = (sum_z + 0.5f * fz_field[cell]) / rho_time[cell];
	for (int l = 0;l < kNumDirections;l++) {
		float vec_mul = c_e_i[l].x * ux_time[cell] + c_e_i[l].y * uy_time[cell] + c_e_i[l].z * uz_time[cell];
		f_eq[cell * kNumDirections + l] = c_w_i[l] * rho_time[cell] * (1 + 3 * (vec_mul)+(9.0f / 2.0f) * (vec_mul) * (vec_mul)-(3.0f / 2.0f) * (uy_time[cell] * uy_time[cell] + ux_time[cell] * ux_time[cell] + uz_time[cell] * uz_time[cell]));
		// external force with GUO
		if (fx_field[cell] || fy_field[cell] || fz_field[cell]) {
			float force_term = guo_force(l, ux_time[cell], uy_time[cell], uz_time[cell], fx_field[cell], fy_field[cell], fz_field[cell], r);
			f_sh[cell * kNumDirections + l] = f[cell * kNumDirections + l] - (1.0f / r) * (f[cell * kNumDirections + l] - f_eq[cell * kNumDirections + l]) + force_term;
		}
		else {
			f_sh[cell * kNumDirections + l] = f[cell * kNumDirections + l] - (1.0f / r) * (f[cell * kNumDirections + l] - f_eq[cell * kNumDirections + l]);
		}
	}
}

__global__ void ZouheBoundaryUpdate(
	int Nx, int Ny, int Nz,
	float* f_next,
	bool* solid,
	float ux_in,
	float uy_in,
	float uz_in,
	float *uy_time,
	float *uz_time
) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	int z = blockIdx.z * blockDim.z + threadIdx.z;
	if (x >= Nx || y >= Ny || z >= Nz) return;
	int cell = (z * Ny + y) * Nx + x;
	if (solid[cell]) return;
	bool Face = (x == 0 || x == Nx - 1) || (y == 0 || y == Ny - 1) || (z == 0 || z == Nz - 1);
	if (!Face)
		return;
	if (x == 0) {
		ZouheInletX(f_next, ux_in, uy_in, uz_in, Nx, Ny);
	}
	if (x == Nx - 1) {
		int inner_cell = (z * Ny + y) * Nx + (x - 1);
		ZouheOutletX(f_next, 1.0f, uy_time[inner_cell], uz_time[inner_cell], Nx, Ny);
	}
}

__global__ void stream(int Nx, int Ny, int Nz, bool* solid, float* f_next, float* f_sh, float ux_in, float uy_in, float uz_in) {
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int i = blockIdx.z * blockDim.z + threadIdx.z;
	if (k >= Nx || j >= Ny || i >= Nz) return;
	int cell = (i * Ny + j) * Nx + k;
	// push stream:get data from the neighbor point.
	if (solid[cell]) {
		return;
	}
	for (int l = 0;l < kNumDirections;l++) {
		int nk = k + c_e_i[l].x;
		int nj = j + c_e_i[l].y;
		int ni = i + c_e_i[l].z;
		if (nk >= 0 && nk < Nx && nj >= 0 && nj < Ny && ni >= 0 && ni < Nz) {
			int next_cell = (ni * Ny + nj) * Nx + nk;
			if (solid[next_cell]) {
				f_next[cell * kNumDirections + oppsite[l]] = f_sh[cell * kNumDirections + l];
			}
			else {
				f_next[next_cell * kNumDirections + l] = f_sh[cell * kNumDirections + l];
			}
		}
	}
}

__global__ void update(int Nx, int Ny, int Nz, float* f, float* rho_time, float* ux_time, float* uy_time, float* uz_time, bool* solid, float* f_next, float* fx_field, float* fy_field, float* fz_field) {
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
	for (int l = 0;l < kNumDirections;l++) {
		float fi = f_next[cell * kNumDirections + l];
		f[cell * kNumDirections + l] = fi;
		rho_new += fi;
		sum_x += fi * c_e_i[l].x;
		sum_y += fi * c_e_i[l].y;
		sum_z += fi * c_e_i[l].z;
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

void D3Q15::step() {
	dim3 blockDim(8, 8, 4);
	dim3 gridDim(
		(Nx + blockDim.x - 1) / blockDim.x,
		(Ny + blockDim.y - 1) / blockDim.y,
		(Nz + blockDim.z - 1) / blockDim.z
	);
	const size_t cells = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
	std::vector<float> h_ux_time(cells);
	CUDA_CHECK(cudaMemset(rho_time, 0, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * sizeof(float)));
	collision << <gridDim, blockDim >> > (solid, rho_time, ux_time, uy_time, uz_time, f_eq, f_sh, f, Nx, Ny, Nz, d_fx_field, d_fy_field, d_fz_field, r);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaMemset(f_next, 0, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz) * kNumDirections * sizeof(float)));
	stream << <gridDim, blockDim >> > (Nx, Ny, Nz, solid, f_next, f_sh, ux_in, uy_in, uz_in);
	CUDA_CHECK(cudaGetLastError());
	ZouheBoundaryUpdate<<<gridDim, blockDim >>> (Nx, Ny, Nz, f_next, solid, ux_in, uy_in, uz_in, uy_time, uz_time);
	CUDA_CHECK(cudaGetLastError());
	update << <gridDim, blockDim >> > (Nx, Ny, Nz, f, rho_time, ux_time, uy_time, uz_time, solid, f_next, d_fx_field, d_fy_field, d_fz_field);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());
	this->CalculateVorticity();
}


void D3Q15::CalculateVorticity() {
	const size_t cells = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz);

	// vorticity is calculated on the host, so it must be host memory.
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
	std::vector<float> h_uy_time(cells);
	std::vector<float> h_ux_time(cells);
	std::vector<float> h_uz_time(cells);

	CUDA_CHECK(cudaMemcpy(
		h_solid.data(),
		solid,
		cells * sizeof(bool),
		cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(
		h_uy_time.data(),
		uy_time,
		cells * sizeof(float),
		cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(
		h_ux_time.data(),
		ux_time,
		cells * sizeof(float),
		cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(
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

				if (h_solid[id] != 0) {
					omega_x[id] = 0.0f;
					omega_y[id] = 0.0f;
					omega_z[id] = 0.0f;
					vorticity[id] = 0.0f;
					continue;
				}
				float duy_dx =
					(h_uy_time[id + 1] - h_uy_time[id - 1]) / 2.0f;

				float dux_dy =
					(h_ux_time[id + Nx] - h_ux_time[id - Nx]) / 2.0f;

				float duz_dy =
					(h_uz_time[id + Nx] - h_uz_time[id - Nx]) / 2.0f;

				float duy_dz =
					(h_uy_time[id + Nx * Ny] - h_uy_time[id - Nx * Ny]) / 2.0f;

				float dux_dz =
					(h_ux_time[id + Nx * Ny] - h_ux_time[id - Nx * Ny]) / 2.0f;

				float duz_dx =
					(h_uz_time[id + 1] - h_uz_time[id - 1]) / 2.0f;

				float vorticity_x = duz_dy - duy_dz;
				float vorticity_y = dux_dz - duz_dx;
				float vorticity_z = duy_dx - dux_dy;
				omega_x[id] = vorticity_x;
				omega_y[id] = vorticity_y;
				omega_z[id] = vorticity_z;

				vorticity[id] = sqrtf(vorticity_x * vorticity_x + vorticity_y * vorticity_y + vorticity_z * vorticity_z);
			}
		}
	}
}

}
