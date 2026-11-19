#pragma once
#include <iostream>
#include <stdlib.h>
#include <string.h>
#include <vector>
#define NUM_FUNCTION 9
#define MAX_STEPS 5000
static int oppsite[NUM_FUNCTION] = { 0,3,4,1,2,7,8,5,6 };

class D2Q9 {
	public:
		int Nx;
		int Ny;
		float r;
		float init_ux;
		float init_uy;
		float init_rho;
		float* fx_field;
		float* fy_field;
		float* f; //float : 4Bytes
		float* f_next; //float : 4Bytes
		float* rho;
		float* ux;
		float* uy;
		bool* solid;
		float* f_eq;
		float* rho_time;
		float* ux_time;
		float* uy_time;
		float* f_sh;
		bool glb_f;
		float ux_in;
		float uy_in;
		float* vorticity;

		D2Q9(int Nx, int Ny, float r, float init_ux, float init_uy,float init_rho, float *fx_field,float *fy_field,bool glb_f,float ux_in,float uy_in);

		void step();
	private:
		struct {
			short x;
			short y;
		}e_i[NUM_FUNCTION];

		float w_i[NUM_FUNCTION];
		void initialize_ptr();
		void initialize();
		float guo_force(
			int i,
			float ux,
			float uy,
			float Fx,
			float Fy,
			float tau
		);
		void collision();
		void stream();
		void ZouheBoundaryUpdate();
		void update();
		float ZouheRho(float f0, float f2, float f4, float f3, float f6, float f7,float ux);
		float ZouheRhoOut(float f0, float f2, float f4,
			float f1, float f5, float f8,
			float rho
		);
		void CalculateVorticity();
};