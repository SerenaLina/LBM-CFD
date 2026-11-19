#pragma once
#include "D2Q9.h"
#include <vtkSmartPointer.h>
#include <vtkImageData.h>
#include <vtkPointData.h>
#include <vtkFloatArray.h>
#include <vtkNew.h>
#include <vtkXMLImageDataWriter.h>
#include <algorithm>
#include <cfloat>

class Vtk_D2Q9 {
	public:
		D2Q9& grid;
		Vtk_D2Q9(D2Q9& grid);
		void Draw(int step);
	private:
		vtkNew<vtkImageData> image;
		vtkNew<vtkFloatArray> rhoArray;
		vtkNew<vtkFloatArray> uxArray;
		vtkNew<vtkFloatArray> uyArray;
		vtkNew<vtkFloatArray> valArray;
		vtkNew<vtkXMLImageDataWriter> writer;
};