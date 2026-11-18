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

D2Q9::D2Q9(int Nx, int Ny, float r, float init_ux, float init_uy,float init_rho, float Fx, bool ext_f) {
	this ->Nx = Nx;
	this ->Ny = Ny;
	this ->r = r;
	this -> init_ux = init_ux;
	this -> init_uy = init_uy;
	this->init_rho = init_rho;
	this -> Fx = Fx;
	this ->ext_f  = ext_f;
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
			ux_time[y * Nx + x] = (sum_x + 0.5f * Fx) / rho_time[y * Nx + x];
			uy_time[y * Nx + x] = sum_y / rho_time[y * Nx + x];
			for (int i = 0;i < 9;i++) {
				float vec_mul = e_i[i].x * ux_time[y * Nx + x] + e_i[i].y * uy_time[y * Nx + x];
				f_eq[(y * Nx + x) * 9 + i] = w_i[i] * rho_time[y * Nx + x] * (1 + 3 * (vec_mul)+(9.0f / 2.0f) * (vec_mul) * (vec_mul)-(3.0f / 2.0f) * (uy_time[y * Nx + x] * uy_time[y * Nx + x] + ux_time[y * Nx + x] * ux_time[y * Nx + x]));
				// external force with GUO
				if (ext_f) {
					float force_term = guo_force(i, ux_time[y * Nx + x], uy_time[y * Nx + x], Fx, 0, r);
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

	// pull stream:get data from the neighbor point.
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (solid[y * Nx + x]) {
				continue;
			}
			for (int i = 0;i < 9;i++) {
				// assume that the boundary is periodic
				int nx = (x + e_i[i].x + Nx) % Nx;
				int ny = (y + e_i[i].y + Ny) % Ny;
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

void D2Q9::update() {
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			for (int i = 0;i < 9;i++) {
				f[(y * Nx + x) * 9 + i] = f_next[(y * Nx + x) * 9 + i];
			}
		}
	}
}

void D2Q9::step() {
	this->collision();
	this->stream();
	this->update();
}