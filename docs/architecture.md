# Architecture

## Execution model

`Grid` is a thin facade. It owns exactly one solver instance selected by
`GridType` and exposes `Initialize()`, `step()`, and the current step counter.
`GridConfig` carries the grid size, relaxation parameter, initial macroscopic
fields, body force fields, inlet velocity, step count, and the optional STL
geometry.

```
GridConfig ──► Grid ──► D3Q15 | D3Q19 | D3Q19_BENCHMARK
                             │
                             └── CUDA kernels + device buffers
```

All solvers allocate their own device memory in the constructor and free it in
the destructor. Host-side force fields are copied to the device once during
construction; the caller keeps ownership of the host vectors.

## D3Q19 step pipeline

`D3Q19::step()` launches four kernels and synchronises once at the end:

1. **Collision** (`collision_19` → `mrt_collision_19`)
   - Accumulates density and momentum from the current populations.
   - Computes the equilibrium and the Guo force term.
   - Transforms populations, equilibrium, and forcing into moment space with a
     precomputed 19×19 basis matrix.
   - Relaxes each moment with its own rate, transforms back, and stores the
     post-collision state in `f_sh`.
2. **Streaming** (`stream_19`)
   - Pulls populations from neighbours into `f_next`.
   - Applies halfway bounce-back on links that cross into a solid cell.
   - Accumulates momentum exchange on body links into drag/lift scalars with
     `atomicAdd`.
3. **Boundary update** (`ZouheBoundaryUpdate_19`)
   - Velocity inlet at `x = 0`.
   - Zero-gradient outlet at `x = Nx - 1`.
   - Side walls are solid cells created during initialisation.
4. **Macroscopic update** (`update_19`)
   - Copies `f_next` back into `f`.
   - Recomputes density and velocity, including the half-force correction.

Force accumulators are reduced to the host after the synchronisation so that
`MeanDragX()`, `MeanLiftY()`, and `MeanLiftZ()` can report time averages.

### Memory layout

Fields use cell-major ordering:

```
cell = (z * Ny + y) * Nx + x
index of direction l = cell * 19 + l
```

Lattice velocities, weights, the MRT basis, its inverse, and the relaxation
rates live in CUDA constant memory. The moment matrix is built and inverted on
the host during initialisation.

## D3Q15 solver

`D3Q15` uses the same grid and streaming structure with a single-relaxation-time
(BGK) collision operator and a Guo force term. It is useful as a lighter
15-direction model and as a cross-check against D3Q19.

## D3Q19 benchmark subclass

`lbm::benchmark::Benchmark` derives from `D3Q19` and adds:

- Probe registration from the STL geometry (`MakeQuadrotorProbes`).
- Per-step probe sampling with a 1024-sample history per probe.
- Vorticity, Q criterion, vortex centroid/extent and persistence.
- Shedding frequency, amplitude, phase and Strouhal number.
- Drag and lift coefficients from the momentum exchange.

`RegisterProbes()` allocates the device probe array and the shedding history;
`Collect()` runs after each step and writes one result record per probe.

## Geometry and output

`STLLoader` reads a triangle mesh with Assimp and provides `Draw()` to mark
solid cells along the triangle surfaces. `VtkVisual` snapshots the macroscopic
fields, writes one `.vti` file per sampled step, and writes a `.csv` table with
the probe results for that step.

`Analyzer` reads the output directory, groups the per-step CSVs by probe set,
and prints aggregated metrics: viscosity estimate, drag coefficient, Strouhal
number, and vorticity statistics.

## Adding a lattice model

1. Implement the solver class with `Initialize`/`step` and the same buffer
   conventions.
2. Add a value to `lbm::GridType`.
3. Construct and dispatch the new solver in `Grid::Initialize()` and
   `Grid::step()`.
4. Add the sources to `LBM_CORE_SOURCES` in `CMakeLists.txt`.
