#pragma once
class D2Q9;
namespace lbm::d3q15 { class D3Q15; }
namespace lbm::d3q19 { class D3Q19; }
namespace lbm::benchmark { class Benchmark; }

class Vtk_D2Q9 {
public:
    D2Q9& grid;
    explicit Vtk_D2Q9(D2Q9& grid);
    ~Vtk_D2Q9();
    void Draw(int step);
private:
    struct Impl;
    Impl* impl;
};

class Vtk_D3Q15 {
public:
    lbm::d3q15::D3Q15& grid;
    explicit Vtk_D3Q15(lbm::d3q15::D3Q15& grid);
    ~Vtk_D3Q15();
    void Draw(int step);
private:
    struct Impl;
    Impl* impl;
};

class Vtk_D3Q19 {
public:
    lbm::d3q19::D3Q19& grid;
    explicit Vtk_D3Q19(lbm::d3q19::D3Q19& grid);
    explicit Vtk_D3Q19(lbm::benchmark::Benchmark& grid);
    ~Vtk_D3Q19();
    void Draw(int step);
    void Wait();
private:
    lbm::benchmark::Benchmark* benchmark;
    struct Impl;
    Impl* impl;
};
