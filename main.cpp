#include <iostream>
#include <stdlib.h>
#include <string.h>
#define NUM_FUNCTION 9
#define MAX_STEPS 10000
struct {
	short x;
	short y;
}e_i[NUM_FUNCTION];

float w_i[NUM_FUNCTION];
int oppsite[NUM_FUNCTION] = { 0,3,4,1,2,7,8,5,6 };

float guo_force(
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

void initialize() {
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

void initialize_ptr(int Nx,int Ny,float* pointer_to_rho, float* pointer_to_ux, float* pointer_to_uy, float* pointer_to_f, float* f_eq,float init_ux,float init_uy) {
	for (int i = 0;i < Ny;i++) {
		for (int j = 0;j < Nx;j++) {
			//test1:simulate some disturb
			//pointer_to_rho[i * Nx + j] =
			//	(i == Ny / 2 && j == Nx / 2) ? 1.1f : 1.0f;
			pointer_to_rho[i * Nx + j] = 1.0f;
			pointer_to_ux[i * Nx + j] = init_ux;
			pointer_to_uy[i * Nx + j] = init_uy;
			for (int k = 0;k < 9;k++) {
				float vec_mul = e_i[k].x * pointer_to_ux[i * Nx + j] + e_i[k].y * pointer_to_uy[i * Nx + j];
				f_eq[(i * Nx + j) * 9 + k] = w_i[k] * pointer_to_rho[i * Nx + j] * (1.0f + 3.0f * (vec_mul)+(9.0f / 2.0f) * (vec_mul) * (vec_mul)-(3.0f / 2.0f) * (pointer_to_uy[i * Nx + j] * pointer_to_uy[i * Nx + j] + pointer_to_ux[i * Nx + j] * pointer_to_ux[i * Nx + j]));
				pointer_to_f[(i * Nx + j) * 9 + k] = f_eq[(i * Nx + j) * 9 + k];
			}
		}
	}
}

void collision(float r,int Nx, int Ny, float* pointer_to_rho_time, float* pointer_to_ux_time, float* pointer_to_uy_time, float* f_sh, float* pointer_to_f, float* f_eq, bool* pointer_to_solid,float Fx,bool ext_f) {
	memset(pointer_to_rho_time, 0, Nx * Ny * sizeof(float));
	memset(pointer_to_ux_time, 0, Nx * Ny * sizeof(float));
	memset(pointer_to_uy_time, 0, Nx * Ny * sizeof(float));
	memset(f_eq, 0, Nx * Ny * 9 * sizeof(float));
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (pointer_to_solid[y * Nx + x]) {
				continue;
			}
			float sum_x = 0;
			float sum_y = 0;
			for (int i = 0;i < 9;i++) {
				pointer_to_rho_time[y * Nx + x] += pointer_to_f[(y * Nx + x) * 9 + i];
				sum_x += pointer_to_f[(y * Nx + x) * 9 + i] * e_i[i].x;
				sum_y += pointer_to_f[(y * Nx + x) * 9 + i] * e_i[i].y;
			}
			pointer_to_ux_time[y * Nx + x] = (sum_x + 0.5f * Fx) / pointer_to_rho_time[y * Nx + x];
			pointer_to_uy_time[y * Nx + x] = sum_y  / pointer_to_rho_time[y * Nx + x];
			for (int i = 0;i < 9;i++) {
				float vec_mul = e_i[i].x * pointer_to_ux_time[y * Nx + x] + e_i[i].y * pointer_to_uy_time[y * Nx + x];
				f_eq[(y * Nx + x) * 9 + i] = w_i[i] * pointer_to_rho_time[y * Nx + x] * (1 + 3 * (vec_mul)+(9.0f / 2.0f) * (vec_mul) * (vec_mul)-(3.0f / 2.0f) * (pointer_to_uy_time[y * Nx + x] * pointer_to_uy_time[y * Nx + x] + pointer_to_ux_time[y * Nx + x] * pointer_to_ux_time[y * Nx + x]));
				// external force with GUO
				if (ext_f) {
					float force_term = guo_force(i, pointer_to_ux_time[y * Nx + x], pointer_to_uy_time[y * Nx + x], Fx, 0, r);
					f_sh[(y * Nx + x) * 9 + i] = pointer_to_f[(y * Nx + x) * 9 + i] - (1.0f / r) * (pointer_to_f[(y * Nx + x) * 9 + i] - f_eq[(y * Nx + x) * 9 + i]) + force_term;
				}
				else {
					f_sh[(y * Nx + x) * 9 + i] = pointer_to_f[(y * Nx + x) * 9 + i] - (1.0f / r) * (pointer_to_f[(y * Nx + x) * 9 + i] - f_eq[(y * Nx + x) * 9 + i]);
				}
			}
		}
	}
}
void stream(int Nx, int Ny, bool* pointer_to_solid, float* pointer_to_f_next, float* f_sh) {

	// pull stream:get data from the neighbor point.
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (pointer_to_solid[y * Nx + x]) {
				continue;
			}
			for (int i = 0;i < 9;i++) {
				// assume that the boundary is periodic
				int nx = (x + e_i[i].x + Nx) % Nx;
				int ny = (y + e_i[i].y + Ny) % Ny;
				if (pointer_to_solid[ny * Nx + nx]) {
					pointer_to_f_next[(y * Nx + x) * 9 + oppsite[i]] = f_sh[(y * Nx + x) * 9 + i];
				}
				else {
					pointer_to_f_next[(ny * Nx + nx) * 9 + i] = f_sh[(y * Nx + x) * 9 + i];
				}
			}
		}
	}
}


int main() {

	int Nx = 17;
	int Ny = 17;
	float r = 0.8;
	float init_ux = 0.0f;
	float init_uy = 0.0f;
	float Fx = 0.000006f;
	bool ext_f = true;
	initialize();
	float*pointer_to_f = (float*)malloc(Nx * Ny * 9 * sizeof(float)); //float : 4Bytes
	float* pointer_to_f_next = (float*)malloc(Nx * Ny * 9 * sizeof(float)); //float : 4Bytes
	float* pointer_to_rho = (float*)malloc(Nx * Ny * sizeof(float));
	float* pointer_to_ux = (float*)malloc(Nx * Ny * sizeof(float));
	float* pointer_to_uy = (float*)malloc(Nx * Ny * sizeof(float));
	bool* pointer_to_solid = (bool*)malloc(Nx * Ny * sizeof(bool));
	float* f_eq = (float*)malloc(Nx * Ny * 9 * sizeof(float));
    memset(pointer_to_solid, 0, Nx * Ny * sizeof(bool));
	memset(pointer_to_f_next, 0, Nx * Ny * 9 * sizeof(float));
	// test: Poiseuille stream
	// boundary
	for (int y = 0;y < Ny;y++) {
		for (int x = 0;x < Nx;x++) {
			if (y == 0 || y == Ny - 1) {
				pointer_to_solid[y * Nx + x] = true;
			}
		}
	}

	initialize_ptr(Nx, Ny, pointer_to_rho, pointer_to_ux, pointer_to_uy, pointer_to_f, f_eq,init_ux,init_uy);


	float* pointer_to_rho_time = (float*)malloc(Nx * Ny * sizeof(float));
	float* pointer_to_ux_time = (float*)malloc(Nx * Ny * sizeof(float));
	float* pointer_to_uy_time = (float*)malloc(Nx * Ny * sizeof(float));
	float* f_sh = (float*)malloc(Nx * Ny * 9 * sizeof(float));
	memset(pointer_to_rho_time, 0, Nx * Ny * sizeof(float));
	memset(pointer_to_ux_time, 0, Nx * Ny * sizeof(float));
	memset(pointer_to_uy_time, 0, Nx * Ny * sizeof(float));
	
	// main time step
	for (int t = 0;t <= MAX_STEPS;t++) {
		if (t == 0 || t == 10 || t == 100 || t == 1000 || t == 3000 || t == 5000 || t == 10000) {
			std::cout << "rho area of t = " << t << std::endl;
			for (int y = 0;y < Ny;y++) {
				for (int x = 0;x < Nx;x++) {
					if (t == 0) {
						std::cout << pointer_to_rho[y * Nx + x] << " ";
					}
					else {
						std::cout << pointer_to_rho_time[y * Nx + x] << " ";
					}
				}
				std::cout << std::endl;
			}
			std::cout << std::endl;
			std::cout << "ux area of t = " << t << std::endl;
			for (int y = 0;y < Ny;y++) {
				for (int x = 0;x < Nx;x++) {
					if (t == 0) {
						std::cout << pointer_to_ux[y * Nx + x] << " ";
					}
					else {
						std::cout << pointer_to_ux_time[y * Nx + x] << " ";
					}
				}
				std::cout << std::endl;
			}
		}
		collision(r, Nx, Ny, pointer_to_rho_time, pointer_to_ux_time, pointer_to_uy_time, f_sh, pointer_to_f, f_eq, pointer_to_solid,Fx,ext_f);
		// pull stream:get data from the neighbor point.
		stream(Nx, Ny, pointer_to_solid, pointer_to_f_next, f_sh);
		//update
		for (int y = 0;y < Ny;y++) {
			for (int x = 0;x < Nx;x++) {
				for (int i = 0;i < 9;i++) {
					pointer_to_f[(y * Nx + x) * 9 + i] = pointer_to_f_next[(y * Nx + x) * 9 + i];
				}
			}
		}
	}

	return 0;
}