#pragma once
class D2Q9;
class D3Q15;
class D3Q19;
class Benchmark;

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
    D3Q15& grid;
    explicit Vtk_D3Q15(D3Q15& grid);
    ~Vtk_D3Q15();
    void Draw(int step);
private:
    struct Impl;
    Impl* impl;
};

class Vtk_D3Q19 {
public:
    D3Q19& grid;
    explicit Vtk_D3Q19(D3Q19& grid);
    explicit Vtk_D3Q19(Benchmark& grid);
    ~Vtk_D3Q19();
    void Draw(int step);
private:
    Benchmark* benchmark;
    struct Impl;
    Impl* impl;
};
