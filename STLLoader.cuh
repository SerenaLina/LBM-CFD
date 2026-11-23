#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <cstring>
#include <vector>
#include <cstddef>
#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>

#include "D3Q19.cuh"
class D3Q19;

constexpr float EPS = 1e-7f;

struct Vec3 {
	float x, y, z;
};

struct Triangle {
	Vec3 v0;
	Vec3 v1;
	Vec3 v2;
};

class STLLoader {
	public:
		float Scale;
		Vec3 CenterH;
		const aiScene* scene;
		std::vector<Triangle> triangles;
		STLLoader(const char* path,float Scale);
		void Draw(D3Q19& Grid);
};