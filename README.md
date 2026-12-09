# LBM-CFD

A CUDA lattice-Boltzmann solver for incompressible flow, with 2D and 3D
lattice models, two collision operators, STL geometry input, VTK export, and
probe-based flow analysis.

## Lattice models

| Lattice | Collision | Backend | Status |
|---|---|---|---|
| D2Q9 | BGK with Guo forcing | CPU | legacy channel demo, not part of the default build |
| D3Q15 | BGK with Guo forcing | CUDA | built as part of the core library |
| D3Q19 | MRT | CUDA | default 3D solver |

The D3Q19 implementation is the main solver. It uses a multiple-relaxation-time
operator built from a 19x19 moment basis, with the shear modes tied to the
relaxation parameter and the remaining modes relaxed at fixed rates.

## Features

- Velocity inlet (Zou/He), zero-gradient outlet, and halfway bounce-back on
  solid links.
- STL geometry loaded through Assimp and voxelised onto the lattice.
- VTK XML ImageData snapshots plus per-probe CSV output.
- Probe analysis: vorticity, Q criterion, vortex centroid and extent, shedding
  frequency, Strouhal number, drag and lift.
- Two drivers: a quadrotor demonstration and a pure throughput benchmark.

## Repository layout

```
Analyzer.*      reads the generated CSV/VTI files and prints flow statistics
Benchmark.*     D3Q19 subclass with probes and force/shedding diagnostics
D2Q9.*          legacy 2D CPU solver and channel demo
D3Q15.*         D3Q15 BGK solver
D3Q19.*         D3Q19 MRT solver
Grid.*          facade that owns one solver instance
STLLoader.*     Assimp-based geometry loader
VtkVisual.*     VTK/CSV snapshot writer
main.cu         quadrotor demonstration
bench.cu        throughput benchmark
stl/            example geometry
docs/           design notes
```

## Build

Requirements:

- CMake 3.24 or newer
- A CUDA toolkit with a compiler that supports your GPU
- VTK with the `CommonCore`, `CommonDataModel`, and `IOXML` components
- Assimp

With vcpkg, point `VCPKG_ROOT` at the vcpkg checkout and use the preset:

```bat
set VCPKG_ROOT=D:\vcpkg
cmake --preset x64-release
cmake --build --preset release
```

Or configure explicitly:

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%/scripts/buildsystems/vcpkg.cmake
cmake --build build
```

`CMAKE_CUDA_ARCHITECTURES` defaults to `native`. Pass an explicit value such as
`-DCMAKE_CUDA_ARCHITECTURES=89` when cross-compiling for another GPU.

## Usage

### Quadrotor demonstration

Run from the repository root so the relative paths resolve:

```bat
build\cuda-LBM_CFD.exe
```

The driver loads `stl/quadrotor.stl`, advances the solver, and writes snapshots
to `output/` (`rho_*.vti` and matching `rho_*.csv`). After the run, `Analyzer`
reads those files and prints the aggregated metrics to the console.

### Throughput benchmark

```bat
build\lbm-bench.exe --nx 128 --ny 128 --nz 128 --steps 200
```

| Option | Default | Meaning |
|---|---|---|
| `--nx`, `--ny`, `--nz` | 128 | grid size |
| `--steps` | 200 | timed steps |
| `--warmup` | 10 | untimed warm-up steps |
| `--r` | 0.505 | relaxation parameter |
| `--u-in` | 0.05 | inlet velocity in lattice units |
| `--rho` | 1.0 | initial density |

The benchmark prints the measured time, MLUPS, and milliseconds per step. It
exercises the D3Q19 step only: no geometry, no VTK output, and no analysis.

### Legacy D2Q9 demo

`main.cpp` and `D2Q9.cpp` contain the original 2D CPU channel implementation.
They are kept for reference but are not compiled by the default CMake targets.

## Output format

`VtkVisual` writes one `.vti` snapshot and one `.csv` probe table per sampled
step. `Analyzer` scans the output directory, groups the probe tables, and
prints viscosity, drag, Strouhal number, and vorticity statistics.

## License

MIT. See [LICENSE](LICENSE).
