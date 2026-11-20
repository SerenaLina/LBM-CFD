#include "D2Q9.cuh"


__constant__ D2Q9::e c_e_i[NUM_FUNCTION];
__constant__ float c_w_i[NUM_FUNCTION];
__constant__ int oppsite[NUM_FUNCTION] = { 0,3,4,1,2,7,8,5,6 };

__device__ float guo_force(
	int i,
	float ux,
	float uy,
	float Fx,
	float Fy,
	float tau
) {
	float ex = c_e_i[i].x;
	float ey = c_e_i[i].y;

	float eu = ex * ux + ey * uy;
	float ef = ex * Fx + ey * Fy;
	float uf = ux * Fx + uy * Fy;

	float term =
		3.0f * ((ex - ux) * Fx + (ey - uy) * Fy)
		+ 9.0f * eu * ef;

	return c_w_i[i] * (1.0f - 0.5f / tau) * term;
}

void D2Q9::initialize_ptr() {
	const size_t cells = static_cast<size_t>(Nx) * static_cast<size_t>(Ny);
	std::vector<float> h_rho(cells);
	std::vector<float> h_ux(cells);
	std::vector<float> h_uy(cells);
	std::vector<float> h_f_eq(cells * NUM_FUNCTION);
	std::vector<float> h_f(cells * NUM_FUNCTION);
	for (size_t i = 0;i < static_cast<size_t>(Ny);i++) {
		for (size_t j = 0;j < static_cast<size_t>(Nx);j++) {
			//test1:simulate some disturb
			//pointer_to_rho[i * Nx + j] =
			//	(i == Ny / 2 && j == Nx / 2) ? 1.1f : 1.0f;
			h_rho[i * Nx + j] = init_rho;
			h_ux[i * Nx + j] = init_ux;
			h_uy[i * Nx + j] = init_uy;
			for (int k = 0;k < 9;k++) {
				float vec_mul = e_i[k].x * h_ux[i * Nx + j] + e_i[k].y * h_uy[i * Nx + j];
				h_f_eq[(i * Nx + j) * 9 + k] = w_i[k] * h_rho[i * Nx + j] * (1.0f + 3.0f * (vec_mul)+(9.0f / 2.0f) * (vec_mul) * (vec_mul)-(3.0f / 2.0f) * (h_uy[i * Nx + j] * h_uy[i * Nx + j] + h_ux[i * Nx + j] * h_ux[i * Nx + j]));
				h_f[(i * Nx + j) * 9 + k] = h_f_eq[(i * Nx + j) * 9 + k];
			}
		}
	}
	CUDA_CHECK(cudaMemcpy(
		rho, h_rho.data(),
		Nx * Ny * sizeof(float),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(
		ux, h_ux.data(),
		Nx * Ny * sizeof(float),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(
		uy, h_uy.data(),
		Nx * Ny * sizeof(float),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(
		f, h_f.data(),
		Nx * Ny * NUM_FUNCTION * sizeof(float),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(
		f_eq, h_f.data(),
		Nx * Ny * NUM_FUNCTION * sizeof(float),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemset(
		f_next, 0,
		Nx * Ny * NUM_FUNCTION * sizeof(float)));

	CUDA_CHECK(cudaMemset(
		f_sh, 0,
		Nx * Ny * NUM_FUNCTION * sizeof(float)));

	CUDA_CHECK(cudaMemset(
		rho_time, 0,
		Nx * Ny * sizeof(float)));

	CUDA_CHECK(cudaMemset(
		ux_time, 0,
		Nx * Ny * sizeof(float)));

	CUDA_CHECK(cudaMemset(
		uy_time, 0,
		Nx * Ny * sizeof(float)));

	CUDA_CHECK(cudaMemset(
		solid, 0,
		Nx * Ny * sizeof(bool)));

}

void D2Q9::initialize() {
	for (int i = 0;i < 9;i++) {
		switch (i) {
		case 0: {
			e_i[i].x = 0;
			e_i[i].y = 0;
			w_i[i] = (4.0f / 9.0f);
			break;
		}
		case 1: {
			e_i[i].x = 1;
			e_i[i].y = 0;
			w_i[i] = (1.0f / 9.0f);
			break;
		}
		case 2: {
			e_i[i].x = 0;
			e_i[i].y = 1;
			w_i[i] = (1.0f / 9.0f);
			break;
		}
		case 3: {
			e_i[i].x = -1;
			e_i[i].y = 0;
			w_i[i] = (1.0f / 9.0f);
			break;
		}
		case 4: {
			e_i[i].x = 0;
			e_i[i].y = -1;
			w_i[i] = (1.0f / 9.0f);
			break;
		}
		case 5: {
			e_i[i].x = 1;
			e_i[i].y = 1;
			w_i[i] = (1.0f / 36.0f);
			break;
		}
		case 6: {
			e_i[i].x = -1;
			e_i[i].y = 1;
			w_i[i] = (1.0f / 36.0f);
			break;
		}
		case 7: {
			e_i[i].x = -1;
			e_i[i].y = -1;
			w_i[i] = (1.0f / 36.0f);
			break;
		}
		case 8: {
			e_i[i].x = 1;
			e_i[i].y = -1;
			w_i[i] = (1.0f / 36.0f);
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
D2Q9::D2Q9(int Nx, int Ny, float r, float init_ux, float init_uy, float init_rho, float* fx_field, float* fy_field, bool glb_f, float ux_in, float uy_in) {
	this->Nx = Nx;
	this->Ny = Ny;
	this->r = r;
	this->init_ux = init_ux;
	this->init_uy = init_uy;
	this->init_rho = init_rho;
	this->fx_field = fx_field;
	this->fy_field = fy_field;
	this->d_fx_field = nullptr;
	this->d_fy_field = nullptr;
	this->glb_f = glb_f;
	this->ux_in = ux_in;
	this->uy_in = uy_in;
	this->f = nullptr; //float : 4Bytes
	this->f_next = nullptr; //float : 4Bytes
	this->rho = nullptr;
	this->ux = nullptr;
	this->uy = nullptr;
	this->solid = nullptr;
	this->f_eq = nullptr;
	this->f_sh = nullptr;
	rho_time = nullptr;
	ux_time = nullptr;
	uy_time = nullptr;
	vorticity = nullptr;
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->f), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * NUM_FUNCTION * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->f_next), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * NUM_FUNCTION * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->rho), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->ux), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->uy), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->solid), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(bool)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->f_eq), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * NUM_FUNCTION * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&this->f_sh), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * NUM_FUNCTION * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&rho_time), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ux_time), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&uy_time), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_fx_field), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float)));
	CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_fy_field), static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float)));
	CUDA_CHECK(cudaMemcpy(d_fx_field, fx_field, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_fy_field, fy_field, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemset(solid, 0, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(bool)));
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

D2Q9::~D2Q9() {
	delete[] vorticity;
	vorticity = nullptr;
	if (f) cudaFree(f);
	if (f_next) cudaFree(f_next);
	if (rho) cudaFree(rho);
	if (ux) cudaFree(ux);
	if (uy) cudaFree(uy);
	if (solid) cudaFree(solid);
	if (f_eq) cudaFree(f_eq);
	if (f_sh) cudaFree(f_sh);
	if (rho_time) cudaFree(rho_time);
	if (ux_time) cudaFree(ux_time);
	if (uy_time) cudaFree(uy_time);
	if (d_fx_field) cudaFree(d_fx_field);
	if (d_fy_field) cudaFree(d_fy_field);
}


__global__ void collision(bool *solid,float* rho_time,float *ux_time,float *uy_time ,float *f_eq,float *f_sh,float *f,int Nx,int Ny,float *fx_field,float *fy_field,float r) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x < Nx && y < Ny) {
		if (solid[y * Nx + x]) {
			return;
		}
		float sum_x = 0;
		float sum_y = 0;
		for (int i = 0;i < 9;i++) {
			rho_time[y * Nx + x] += f[(y * Nx + x) * 9 + i];
			sum_x += f[(y * Nx + x) * 9 + i] * c_e_i[i].x;
			sum_y += f[(y * Nx + x) * 9 + i] * c_e_i[i].y;
		}
		ux_time[y * Nx + x] = (sum_x + 0.5f * fx_field[y * Nx + x]) / rho_time[y * Nx + x];
		uy_time[y * Nx + x] = (sum_y + 0.5f * fy_field[y * Nx + x]) / rho_time[y * Nx + x];
		for (int i = 0;i < 9;i++) {
			float vec_mul = c_e_i[i].x * ux_time[y * Nx + x] + c_e_i[i].y * uy_time[y * Nx + x];
			f_eq[(y * Nx + x) * 9 + i] = c_w_i[i] * rho_time[y * Nx + x] * (1 + 3 * (vec_mul)+(9.0f / 2.0f) * (vec_mul) * (vec_mul)-(3.0f / 2.0f) * (uy_time[y * Nx + x] * uy_time[y * Nx + x] + ux_time[y * Nx + x] * ux_time[y * Nx + x]));
			// external force with GUO
			if (fx_field[y * Nx + x] || fy_field[y * Nx + x]) {
				float force_term = guo_force(i, ux_time[y * Nx + x], uy_time[y * Nx + x], fx_field[y * Nx + x], fy_field[y * Nx + x], r);
				f_sh[(y * Nx + x) * 9 + i] = f[(y * Nx + x) * 9 + i] - (1.0f / r) * (f[(y * Nx + x) * 9 + i] - f_eq[(y * Nx + x) * 9 + i]) + force_term;
			}
			else {
				f_sh[(y * Nx + x) * 9 + i] = f[(y * Nx + x) * 9 + i] - (1.0f / r) * (f[(y * Nx + x) * 9 + i] - f_eq[(y * Nx + x) * 9 + i]);
			}
		}

	}
}

__device__ float ZouheRho(float f0, float f2, float f4, float f3, float f6, float f7, float ux) {
	return (1.0f / (1 - ux)) * (f0 + f2 + f4 + 2 * (f3 + f6 + f7));
}

__device__ float ZouheRhoOut(
	float f0, float f2, float f4,
	float f1, float f5, float f8,
	float rho
) {
	return -1.0f +
		(f0 + f2 + f4 + 2.0f * (f1 + f5 + f8)) / rho;
}

__global__ void ZouheBoundaryUpdate(int Nx, int Ny, float* f_next, float ux_in, float uy_in) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (y >= Ny) return;
	if (x == 0) {
		float Zrho = ZouheRho(f_next[(y * Nx + x) * 9 + 0], f_next[(y * Nx + x) * 9 + 2], f_next[(y * Nx + x) * 9 + 4], f_next[(y * Nx + x) * 9 + 3], f_next[(y * Nx + x) * 9 + 6], f_next[(y * Nx + x) * 9 + 7], ux_in);
		f_next[(y * Nx + x) * 9 + 1] = f_next[(y * Nx + x) * 9 + 3] + (2.0f / 3.0f) * Zrho * ux_in;
		f_next[(y * Nx + x) * 9 + 5] = f_next[(y * Nx + x) * 9 + 7] - (1.0f / 2.0f) * (f_next[(y * Nx + x) * 9 + 2] - f_next[(y * Nx + x) * 9 + 4]) + (1.0f / 6.0f) * Zrho * ux_in + (1.0f / 2.0f) * Zrho * uy_in;
		f_next[(y * Nx + x) * 9 + 8] = f_next[(y * Nx + x) * 9 + 6] + (1.0f / 2.0f) * (f_next[(y * Nx + x) * 9 + 2] - f_next[(y * Nx + x) * 9 + 4]) + (1.0f / 6.0f) * Zrho * ux_in - (1.0f / 2.0f) * Zrho * uy_in;
	}
	else if (x == Nx - 1 && Nx >= 2) {

		float rho_out = 1.0f;

		float ux_out = ZouheRhoOut(
			f_next[(y * Nx + x) * 9 + 0],
			f_next[(y * Nx + x) * 9 + 2],
			f_next[(y * Nx + x) * 9 + 4],
			f_next[(y * Nx + x) * 9 + 1],
			f_next[(y * Nx + x) * 9 + 5],
			f_next[(y * Nx + x) * 9 + 8],
			rho_out
		);

		float uy_out = 0.0f;

		f_next[(y * Nx + x) * 9 + 3] =
			f_next[(y * Nx + x) * 9 + 1]
			- (2.0f / 3.0f) * rho_out * ux_out;

		f_next[(y * Nx + x) * 9 + 6] =
			f_next[(y * Nx + x) * 9 + 8]
			+ 0.5f * (f_next[(y * Nx + x) * 9 + 4] - f_next[(y * Nx + x) * 9 + 2])
			- (1.0f / 6.0f) * rho_out * ux_out
			+ 0.5f * rho_out * uy_out;

		f_next[(y * Nx + x) * 9 + 7] =
			f_next[(y * Nx + x) * 9 + 5]
			+ 0.5f * (f_next[(y * Nx + x) * 9 + 2] - f_next[(y * Nx + x) * 9 + 4])
			- (1.0f / 6.0f) * rho_out * ux_out
			- 0.5f * rho_out * uy_out;
	}
}


__global__ void stream(int Nx,int Ny,bool *solid,float *f_next,float *f_sh,float ux_in,float uy_in){
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= Nx || y >= Ny) return;
	// push stream:get data from the neighbor point.
	if (solid[y * Nx + x]) {
		return;
	}
	for (int i = 0;i < 9;i++) {
		int nx = x + c_e_i[i].x;
		int ny = y + c_e_i[i].y;
		if (nx >= 0 && nx < Nx && ny >= 0 && ny < Ny) {
			if (solid[ny * Nx + nx]) {
				f_next[(y * Nx + x) * 9 + oppsite[i]] = f_sh[(y * Nx + x) * 9 + i];
			}
			else {
				f_next[(ny * Nx + nx) * 9 + i] = f_sh[(y * Nx + x) * 9 + i];
			}
		}
	}
}

__global__ void update(int Nx, int Ny, float *f,float *rho_time,float *ux_time,float *uy_time,bool *solid,float *f_next,float *fx_field,float *fy_field) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= Nx || y >= Ny) return;
	if (solid[y * Nx + x]) {
		rho_time[y * Nx + x] = 0.0f;
		ux_time[y * Nx + x] = 0.0f;
		uy_time[y * Nx + x] = 0.0f;
		return;
	}
	float sum_x = 0.0f;
	float sum_y = 0.0f;
	float rho_new = 0.0f;
	for (int i = 0;i < 9;i++) {
		float fi = f_next[(y * Nx + x) * 9 + i];
		f[(y * Nx + x) * 9 + i] = fi;
		rho_new += fi;
		sum_x += fi * c_e_i[i].x;
		sum_y += fi * c_e_i[i].y;
	}
	rho_time[y * Nx + x] = rho_new;
	if (rho_new > 0.0f) {
		ux_time[y * Nx + x] = (sum_x + 0.5f * fx_field[y * Nx + x]) / rho_new;
		uy_time[y * Nx + x] = (sum_y + 0.5f * fy_field[y * Nx + x]) / rho_new;
	}
	else {
		ux_time[y * Nx + x] = 0.0f;
		uy_time[y * Nx + x] = 0.0f;
	}
}

void D2Q9::step() {
	dim3 blockDim(16, 16);
	dim3 gridDim(
		(Nx + blockDim.x - 1) / blockDim.x,
		(Ny + blockDim.y - 1) / blockDim.y
	);
	CUDA_CHECK(cudaMemset(rho_time, 0, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * sizeof(float)));
	collision<<<gridDim, blockDim>>>(solid,rho_time, ux_time, uy_time, f_eq, f_sh, f, Nx, Ny, d_fx_field, d_fy_field,r);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaMemset(f_next, 0, static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * NUM_FUNCTION * sizeof(float)));
	stream<<<gridDim, blockDim >>> (Nx, Ny, solid, f_next, f_sh,ux_in,uy_in);
	CUDA_CHECK(cudaGetLastError());
	ZouheBoundaryUpdate<<<gridDim, blockDim>>>(Nx, Ny, f_next, ux_in, uy_in);
	CUDA_CHECK(cudaGetLastError());
	update<<<gridDim, blockDim >>> (Nx, Ny, f, rho_time, ux_time, uy_time, solid, f_next, d_fx_field, d_fy_field);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());
	this->CalculateVorticity();
}


void D2Q9::CalculateVorticity() {
	const size_t cells = static_cast<size_t>(Nx) * static_cast<size_t>(Ny);

	// vorticity is calculated on the host, so it must be host memory.
	if (vorticity == nullptr) {
		vorticity = new float[cells]{};
	}

	std::vector<unsigned char> h_solid(cells);
	std::vector<float> h_uy_time(cells);
	std::vector<float> h_ux_time(cells);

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

	std::fill(vorticity, vorticity + cells, 0.0f);

	for (int y = 1; y < Ny - 1; y++) {
		for (int x = 1; x < Nx - 1; x++) {

			int id = y * Nx + x;

			if (h_solid[id] != 0) {
				vorticity[id] = 0.0f;
				continue;
			}

			float duy_dx =
				(h_uy_time[id + 1] - h_uy_time[id - 1]) / 2.0f;

			float dux_dy =
				(h_ux_time[id + Nx] - h_ux_time[id - Nx]) / 2.0f;

			vorticity[id] = duy_dx - dux_dy;
		}
	}
}
