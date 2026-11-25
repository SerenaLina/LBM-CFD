#include "STLLoader.cuh"

__device__ inline Vec3 Sub(Vec3 a, Vec3 b) {
	return {
		a.x - b.x,
		a.y - b.y,
		a.z - b.z
	};
}

__device__ inline float Dot(Vec3 a, Vec3 b) {
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ inline Vec3 Cross(Vec3 a, Vec3 b) {
	return {
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x
	};
}

__device__ bool RayTriangleIntersect(Vec3& D, Vec3& P, Triangle& tri) {
	Vec3 E1 = Sub(tri.v1,tri.v0);
	Vec3 E2 = Sub(tri.v2, tri.v0);
	Vec3 H = Cross(D, E2);
	float a = Dot(E1 , H);
	if (std::abs(a) < EPS) {
		return false;
	}
	float f = 1.0f / a;
	Vec3 S = Sub(P , tri.v0);
	float u = f*Dot(S , H);
	Vec3 Q = Cross(S , E1);
	float v = f * Dot(D , Q);
	float t = f * Dot(E2 , Q);
	if (u < 0.0f || u > 1.0f)
		return false;
	if (v < 0.0f || u + v > 1.0f)
		return false;
	return t > EPS;
}

__device__ bool IsInsideMesh(
	Vec3& P,
	Triangle* triangles,
	int triangleCount
) {
	Vec3 D = { 1.0f, 0.371f, 0.529f };

	int intersections = 0;

	for (int i = 0; i < triangleCount; ++i) {
		if (RayTriangleIntersect(D, P, triangles[i])) {
			intersections++;
		}
	}

	return intersections % 2 == 1;
}


STLLoader::STLLoader(const char* path,float Scale) {
	this->Scale = Scale;
	Assimp::Importer importer;

	scene = importer.ReadFile(
		path,
		aiProcess_Triangulate |
		aiProcess_JoinIdenticalVertices |
		aiProcess_GenNormals
	);

	if (!scene || !scene->mRootNode) {
		std::cerr << importer.GetErrorString() << std::endl;
	}

	for (unsigned int m = 0; m < scene->mNumMeshes; ++m) {
		aiMesh* mesh = scene->mMeshes[m];

		for (unsigned int i = 0; i < mesh->mNumFaces; ++i) {
			aiFace& face = mesh->mFaces[i];

			Triangle tri;

			tri.v0 = {
				mesh->mVertices[face.mIndices[0]].x,
				mesh->mVertices[face.mIndices[0]].y,
				mesh->mVertices[face.mIndices[0]].z
			};
			tri.v1 = {
				mesh->mVertices[face.mIndices[1]].x,
				mesh->mVertices[face.mIndices[1]].y,
				mesh->mVertices[face.mIndices[1]].z
			};
			tri.v2 = {
				mesh->mVertices[face.mIndices[2]].x,
				mesh->mVertices[face.mIndices[2]].y,
				mesh->mVertices[face.mIndices[2]].z
			};

			triangles.push_back(tri);
		}
	}
	aiVector3D min(
		FLT_MAX, FLT_MAX, FLT_MAX
	);
	aiVector3D max(
		-FLT_MAX, -FLT_MAX, -FLT_MAX
	);
	for (unsigned int m = 0; m < scene->mNumMeshes; ++m) {
		aiMesh* mesh = scene->mMeshes[m];
		for (unsigned int i = 0; i < mesh->mNumVertices; ++i) {
			const aiVector3D& v = mesh->mVertices[i];
			min.x = std::min(min.x, v.x);
			min.y = std::min(min.y, v.y);
			min.z = std::min(min.z, v.z);
			max.x = std::max(max.x, v.x);
			max.y = std::max(max.y, v.y);
			max.z = std::max(max.z, v.z);
		}
	}

	aiVector3D center = (min + max) * 0.5f;
	CenterH = { center.x,center.y,center.z };

	for (auto& tri : triangles) {
		tri.v0.x = (tri.v0.x - CenterH.x) * Scale + CenterH.x;
		tri.v0.y = (tri.v0.y - CenterH.y) * Scale + CenterH.y;
		tri.v0.z = (tri.v0.z - CenterH.z) * Scale + CenterH.z;

		tri.v1.x = (tri.v1.x - CenterH.x) * Scale + CenterH.x;
		tri.v1.y = (tri.v1.y - CenterH.y) * Scale + CenterH.y;
		tri.v1.z = (tri.v1.z - CenterH.z) * Scale + CenterH.z;

		tri.v2.x = (tri.v2.x - CenterH.x) * Scale + CenterH.x;
		tri.v2.y = (tri.v2.y - CenterH.y) * Scale + CenterH.y;
		tri.v2.z = (tri.v2.z - CenterH.z) * Scale + CenterH.z;
	}
}

__global__ void Load(int Nx, int Ny, int Nz,Triangle* triangles,int triangleCount,bool* solid,Vec3 center) {
	const size_t cells =
		static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	int z = blockIdx.z * blockDim.z + threadIdx.z;
	if (x >= Nx || y >= Ny || z >= Nz) return;
	int cell = (z * Ny + y) * Nx + x;
	Vec3 P{ x - (Nx - 1) * 0.5f + center.x, y - (Ny - 1) * 0.5f + center.y, z - (Nz - 1) * 0.5f + center.z };
	if (IsInsideMesh(P, triangles,triangleCount)) {
		solid[cell] = true;
	}

}

void STLLoader::Draw(lbm::d3q19::D3Q19& Grid) {
	int Nx = Grid.Nx;
	int Ny = Grid.Ny;
	int Nz = Grid.Nz;
	dim3 blockDim(8, 8, 4);
	dim3 gridDim(
		(Nx + blockDim.x - 1) / blockDim.x,
		(Ny + blockDim.y - 1) / blockDim.y,
		(Nz + blockDim.z - 1) / blockDim.z
	);
	Triangle* d_triangles = nullptr;
	size_t triangleBytes =
		triangles.size() * sizeof(Triangle);
	int triangleCount = static_cast<int>(triangles.size());
	CUDA_CHECK(cudaMalloc(
		&d_triangles,
		triangleBytes
	));

	CUDA_CHECK(cudaMemcpy(
		d_triangles,
		triangles.data(),
		triangleBytes,
		cudaMemcpyHostToDevice
	));
	Load<<<gridDim, blockDim >>>(Nx, Ny, Nz,d_triangles,triangleCount,Grid.solid,CenterH);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaFree(d_triangles));
}