# LBM-CFD

基于 CUDA 的格子玻尔兹曼（LBM）求解器，支持二维/三维格点模型、两种碰撞算子、
STL 几何导入、VTK 导出和探针式流场分析。

## 格点模型

| 格点 | 碰撞模型 | 后端 | 说明 |
|---|---|---|---|
| D2Q9 | BGK + Guo 力项 | CPU | 早期二维槽道算例，默认不参与构建 |
| D3Q15 | BGK + Guo 力项 | CUDA | 编入核心库 |
| D3Q19 | MRT | CUDA | 默认三维求解器 |

D3Q19 是主求解器：由 19×19 矩空间基构造多重松弛时间（MRT）算子，剪切模态的
松弛率由输入参数决定，其余模态使用固定松弛率。

## 功能

- 速度入口（Zou/He）、零梯度出口、固壁半程反弹。
- 通过 Assimp 读取 STL 几何并体素化到格点上。
- 输出 VTK XML ImageData 快照和逐探针 CSV。
- 探针分析：涡量、Q 判据、涡心与涡范围、脱落频率、Strouhal 数、阻力与升力。
- 两个入口：四旋翼演示程序和纯吞吐基准程序。

## 目录结构

```
Analyzer.*      读取生成的 CSV/VTI，汇总并打印流场统计
Benchmark.*     D3Q19 子类，包含探针和受力/脱落诊断
D2Q9.*          早期二维 CPU 求解器与槽道算例
D3Q15.*         D3Q15 BGK 求解器
D3Q19.*         D3Q19 MRT 求解器
Grid.*          持有单个求解器实例的门面
STLLoader.*     基于 Assimp 的几何读取
VtkVisual.*     VTK/CSV 快照输出
main.cu         四旋翼演示
bench.cu        吞吐基准
stl/            示例几何
docs/           设计说明
```

## 构建

依赖：

- CMake 3.24 及以上
- 支持本机 GPU 的 CUDA 工具链
- VTK，需包含 `CommonCore`、`CommonDataModel`、`IOXML`
- Assimp

使用 vcpkg 时，把 `VCPKG_ROOT` 指向 vcpkg 目录，然后使用预设：

```bat
set VCPKG_ROOT=D:\vcpkg
cmake --preset x64-release
cmake --build --preset release
```

也可以直接配置：

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%/scripts/buildsystems/vcpkg.cmake
cmake --build build
```

`CMAKE_CUDA_ARCHITECTURES` 默认为 `native`；如需为其他 GPU 编译，可显式传入
`-DCMAKE_CUDA_ARCHITECTURES=89` 之类的值。

## 使用

### 四旋翼演示

在仓库根目录运行，保证相对路径可用：

```bat
build\cuda-LBM_CFD.exe
```

程序读取 `stl/quadrotor.stl`，推进求解器，并把快照写入 `output/`
（`rho_*.vti` 与对应的 `rho_*.csv`）。运行结束后，`Analyzer` 读取这些文件，
在控制台打印汇总指标。

### 吞吐基准

```bat
build\lbm-bench.exe --nx 128 --ny 128 --nz 128 --steps 200
```

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--nx`、`--ny`、`--nz` | 128 | 网格尺寸 |
| `--steps` | 200 | 计时步数 |
| `--warmup` | 10 | 不计时的预热步数 |
| `--r` | 0.505 | 松弛参数 |
| `--u-in` | 0.05 | 格子单位下的入口速度 |
| `--rho` | 1.0 | 初始密度 |

基准程序输出耗时、MLUPS 和每步毫秒数，只测试 D3Q19 单步循环，不包含几何、
VTK 输出和分析。

### 早期 D2Q9 算例

`main.cpp` 和 `D2Q9.cpp` 是早期的二维 CPU 槽道实现，保留作参考，默认 CMake
目标不编译它们。

## 输出格式

`VtkVisual` 每个采样步写一个 `.vti` 快照和一个 `.csv` 探针表。`Analyzer`
扫描输出目录，按探针分组，并打印黏性、阻力、Strouhal 数和涡量统计。

## 许可证

MIT，见 [LICENSE](LICENSE)。
