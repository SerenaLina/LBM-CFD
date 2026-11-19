#include "D2Q9.h"


float D2Q9::guo_force(
	int i,
	float ux,
	float uy,
	float Fx,
	float Fy,
	float tau
) {
	float ex = e_i[i].x;
	float ey = e_i[i].y;

	float eu = ex * ux + ey * uy;
	float ef = ex * Fx + ey * Fy;
	float uf = ux * Fx + uy * Fy;

	float term =
		3.0f * ((ex - ux) * Fx + (ey - uy) * Fy)
		+ 9.0f * eu * ef;

	return w_i[i] * (1.0f - 0.5f / tau) * term;
}

void D2Q9::initialize_ptr() {
	for (int i = 0;i < Ny;i++) {
		for (int j = 0;j < Nx;j++) {
			//test1:simulate some disturb
			//pointer_to_rho[i * Nx + j] =
			//	(i == Ny / 2 && j == Nx / 2) ? 1.1f : 1.0f;
			rho[i * Nx + j] = init_rho;
			ux[i * Nx + j] = init_ux;
			uy[i * Nx + j] = init_uy;
			for (int k = 0;k < 9;k++) {
				float vec_mul = e_i[k].x * ux[i * Nx + j] + e_i[k].y * uy[i * Nx + j];
				f_eq[(i * Nx + j) * 9 + k] = w_i[k] * rho[i * Nx + j] * (1.0f + 3.0f * (vec_mul)+(9.0f / 2.0f) * (vec_mul) * (vec_mul)-(3.0f / 2.0f) * (uy[i * Nx + j] * uy[i * Nx + j] + ux[i * Nx + j] * ux[i * Nx + j]));
				f[(i * Nx + j) * 9 + k] = f_eq[(i * Nx + j) * 9 + k];
			}
		}
	}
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

}

D2Q9::D2Q9(int Nx, int Ny, float r, float init_ux, float init_uy,float init_rho, float* fx_field, float* fy_field, bool glb_f, float ux_in, float uy_in){
	this ->Nx = Nx;
	this ->Ny = Ny;
	this ->r = r;
	this -> init_ux = init_ux;
	this -> init_uy = init_uy;
	this->init_rho = init_rho;
	this->fx_field = fx_field;
	this->fy_field = fy_field;
	this->glb_f = glb_f;
	this->ux_in = ux_in;
	this->uy_in = uy_in;
	this->f = (float*)malloc(this->Nx * this->Ny * 9 * sizeof(float)); //float : 4Bytes
	this->f_next = (float*)malloc(this->Nx * this->Ny * 9 * sizeof(float)); //float : 4Bytes
	this->rho = (float*)malloc(this->Nx * this->Ny * sizeof(float));
	this->ux = (float*)malloc(this->Nx * this->Ny * sizeof(float));
	this->uy = (float*)malloc(this->Nx * this->Ny * sizeof(float));
	this->solid = (bool*)malloc(this->Nx * this->Ny * sizeof(bool));
	this->f_eq = (float*)malloc(this->Nx * this->Ny * 9 * sizeof(float));
	this->f_sh = (float*)malloc(this->Nx * this->Ny * 9 * sizeof(float));
	rho_time = (float*)malloc(this->Nx * this->Ny * sizeof(float));
	ux_time = (float*)malloc(this->Nx * this->Ny * sizeof(float));
	uy_time = (float*)malloc(this->Nx * this->Ny * sizeof(float));
	vorticity = (float*)malloc(Nx * Ny * sizeof(float));
	memset(vorticity, 0, Nx * Ny * sizeof(float));
	memset(this->solid, 0, this->Nx * this->Ny * sizeof(bool));
	memset(this->f_next, 0, this->Nx * this->Ny * 9 * sizeof(float));
	memset(rho, 0, this->Nx * this->Ny * sizeof(float));
	memset(rho_time, 0, this->Nx * this->Ny * sizeof(float));
	memset(ux_time, 0, this->Nx * this->Ny * sizeof(float));
	memset(uy_time, 0, this->Nx * this->Ny * sizeof(float));
	memset(f_eq, 0, this->Nx * this->Ny * 9 * sizeof(float));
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


void D2Q9::collision() {
	memset(rho_time, 0, Nx * Ny * sizeof(float));
	memset(ux_time, 0, Nx * Ny * sizeof(float));
	memset(uy_time, 0, Nx * Ny * sizeof(float));
	memset(f_eq, 0, Nx * Ny * 9 * sizeof(float));
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (solid[y * Nx + x]) {
				continue;
			}
			float sum_x = 0;
			float sum_y = 0;
			for (int i = 0;i < 9;i++) {
				rho_time[y * Nx + x] += f[(y * Nx + x) * 9 + i];
				sum_x += f[(y * Nx + x) * 9 + i] * e_i[i].x;
				sum_y += f[(y * Nx + x) * 9 + i] * e_i[i].y;
			}
			ux_time[y * Nx + x] = (sum_x + 0.5f * fx_field[y * Nx + x]) / rho_time[y * Nx + x];
			uy_time[y * Nx + x] = (sum_y + 0.5f * fy_field[y * Nx + x] )/ rho_time[y * Nx + x];
			for (int i = 0;i < 9;i++) {
				float vec_mul = e_i[i].x * ux_time[y * Nx + x] + e_i[i].y * uy_time[y * Nx + x];
				f_eq[(y * Nx + x) * 9 + i] = w_i[i] * rho_time[y * Nx + x] * (1 + 3 * (vec_mul)+(9.0f / 2.0f) * (vec_mul) * (vec_mul)-(3.0f / 2.0f) * (uy_time[y * Nx + x] * uy_time[y * Nx + x] + ux_time[y * Nx + x] * ux_time[y * Nx + x]));
				// external force with GUO
				if (fx_field[y*Nx + x] || fy_field[y * Nx + x]) {
					float force_term = guo_force(i, ux_time[y * Nx + x], uy_time[y * Nx + x], fx_field[y * Nx + x], fy_field[y * Nx + x], r);
					f_sh[(y * Nx + x) * 9 + i] = f[(y * Nx + x) * 9 + i] - (1.0f / r) * (f[(y * Nx + x) * 9 + i] - f_eq[(y * Nx + x) * 9 + i]) + force_term;
				}
				else {
					f_sh[(y * Nx + x) * 9 + i] = f[(y * Nx + x) * 9 + i] - (1.0f / r) * (f[(y * Nx + x) * 9 + i] - f_eq[(y * Nx + x) * 9 + i]);
				}
			}
		}
	}
}

void D2Q9::stream() {

	// push stream:get data from the neighbor point.
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (solid[y * Nx + x]) {
				continue;
			}
			for (int i = 0;i < 9;i++) {
				int nx = x + e_i[i].x ;
				int ny = y + e_i[i].y ;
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

	}
	this->ZouheBoundaryUpdate();
}

void D2Q9::update() {
	memset(rho_time, 0, Nx * Ny * sizeof(float));
	memset(ux_time, 0, Nx * Ny * sizeof(float));
	memset(uy_time, 0, Nx * Ny * sizeof(float));
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (solid[y * Nx + x]) {
				continue;
			}
			float sum_x = 0.0f;
			float sum_y = 0.0f;
			for (int i = 0;i < 9;i++) {
				f[(y * Nx + x) * 9 + i] = f_next[(y * Nx + x) * 9 + i];
				rho_time[y * Nx + x] += f_next[(y * Nx + x) * 9 + i];
				sum_x += f_next[(y * Nx + x) * 9 + i] * e_i[i].x;
				sum_y += f_next[(y * Nx + x) * 9 + i] * e_i[i].y;
			}
			ux_time[y * Nx + x] = (sum_x + 0.5f * fx_field[y * Nx + x]) / rho_time[y * Nx + x];
			uy_time[y * Nx + x] = (sum_y + 0.5f * fy_field[y * Nx + x]) / rho_time[y * Nx + x];
		}
	}
}

void D2Q9::step() {
	this->collision();
	this->stream();
	this->update();
	this->CalculateVorticity();
}

float D2Q9::ZouheRho(float f0, float f2, float f4, float f3, float f6, float f7,float ux) {
	return (1.0f / (1 - ux)) * (f0 + f2 + f4 + 2 * (f3 + f6 + f7));
}

float D2Q9::ZouheRhoOut(
	float f0, float f2, float f4,
	float f1, float f5, float f8,
	float rho
) {
	return -1.0f +
		(f0 + f2 + f4 + 2.0f * (f1 + f5 + f8)) / rho;
}

void D2Q9::ZouheBoundaryUpdate() {
	for (int y = 0;y < Ny;y++) {
		for (int x = 0; x < Nx;x++) {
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
	}
}

void D2Q9::CalculateVorticity() {
	for (int y = 1; y < Ny - 1; y++) {
		for (int x = 1; x < Nx - 1; x++) {

			int id = y * Nx + x;

			if (solid[id]) {
				vorticity[id] = 0.0f;
				continue;
			}

			float duy_dx =
				(uy_time[id + 1] - uy_time[id - 1]) / 2.0f;

			float dux_dy =
				(ux_time[id + Nx] - ux_time[id - Nx]) / 2.0f;

			vorticity[id] = duy_dx - dux_dy;
		}
	}
}