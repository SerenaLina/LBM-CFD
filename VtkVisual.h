#pragma once
class D2Q9;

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
