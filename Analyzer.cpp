#include "Analyzer.h"
#include <vtkDataArray.h>
#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkXMLImageDataReader.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <utility>

namespace {

namespace fs = std::filesystem;

std::string Trim(std::string value) {
	while (!value.empty()
		&& (value.back() == '\r' || value.back() == '\n'
			|| value.back() == ' ' || value.back() == '\t')) {
		value.pop_back();
	}
	while (!value.empty()
		&& (value.front() == ' ' || value.front() == '\t')) {
		value.erase(value.begin());
	}
	return value;
}

std::vector<std::string> SplitCsv(const std::string& line) {
	std::vector<std::string> values;
	std::stringstream stream(line);
	std::string value;
	while (std::getline(stream, value, ',')) {
		values.push_back(Trim(value));
	}
	return values;
}

struct CsvTable {
	std::vector<std::string> headers;
	std::vector<std::vector<double>> columns;
};

CsvTable ReadCsvTable(const std::string& path) {
	CsvTable table;
	std::ifstream input(path);
	if (!input) {
		std::cerr << "Analyzer: cannot open CSV: " << path << '\n';
		return table;
	}

	std::string line;
	if (!std::getline(input, line)) {
		return table;
	}

	table.headers = SplitCsv(line);
	table.columns.assign(table.headers.size(), {});
	while (std::getline(input, line)) {
		if (line.empty()) {
			continue;
		}
		std::vector<std::string> values = SplitCsv(line);
		for (std::size_t i = 0; i < values.size()
			&& i < table.columns.size(); i++) {
			if (!values[i].empty()) {
				table.columns[i].push_back(std::stod(values[i]));
			}
		}
	}
	return table;
}

double Value(
	const CsvTable& table,
	std::size_t row,
	const std::string& name
) {
	for (std::size_t i = 0; i < table.headers.size(); i++) {
		if (table.headers[i] == name) {
			return row < table.columns[i].size()
				? table.columns[i][row]
				: 0.0;
		}
	}
	return 0.0;
}

int ExtractStep(const fs::path& path) {
	std::string stem = path.stem().string();
	std::size_t separator = stem.find_last_of('_');
	if (separator == std::string::npos) {
		return 0;
	}
	try {
		return std::stoi(stem.substr(separator + 1));
	}
	catch (...) {
		return 0;
	}
}

void CopyComponent(
	vtkDataArray* array,
	int component,
	std::vector<float>& destination
) {
	if (array == nullptr) {
		destination.clear();
		return;
	}
	destination.resize(static_cast<std::size_t>(array->GetNumberOfTuples()));
	for (vtkIdType i = 0; i < array->GetNumberOfTuples(); i++) {
		destination[static_cast<std::size_t>(i)] =
			static_cast<float>(array->GetComponent(i, component));
	}
}

bool Fluid(
	const Analyzer::FieldFrame& frame,
	int x,
	int y,
	int z
) {
	const int nx = frame.dimensions[0];
	const int ny = frame.dimensions[1];
	const int nz = frame.dimensions[2];
	if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) {
		return false;
	}
	std::size_t index =
		(static_cast<std::size_t>(z) * ny + y) * nx + x;
	return frame.solid.empty() || !frame.solid[index];
}

std::size_t Cell(
	const Analyzer::FieldFrame& frame,
	int x,
	int y,
	int z
) {
	return (static_cast<std::size_t>(z) * frame.dimensions[1] + y)
		* frame.dimensions[0] + x;
}

float Field(
	const std::vector<float>& field,
	const Analyzer::FieldFrame& frame,
	int x,
	int y,
	int z
) {
	if (!Fluid(frame, x, y, z) || field.empty()) {
		return 0.0f;
	}
	return field[Cell(frame, x, y, z)];
}

std::pair<double, double> QFraction(
	const Analyzer::FieldFrame& frame,
	int x_begin,
	int x_end
) {
	double positive = 0.0;
	double count = 0.0;
	for (int z = 1; z < frame.dimensions[2] - 1; z++) {
		for (int y = 1; y < frame.dimensions[1] - 1; y++) {
			for (int x = std::max(1, x_begin);
				x < std::min(frame.dimensions[0] - 1, x_end); x++) {
				if (!Fluid(frame, x, y, z)
					|| !Fluid(frame, x + 1, y, z)
					|| !Fluid(frame, x - 1, y, z)
					|| !Fluid(frame, x, y + 1, z)
					|| !Fluid(frame, x, y - 1, z)
					|| !Fluid(frame, x, y, z + 1)
					|| !Fluid(frame, x, y, z - 1)) {
					continue;
				}

				double dux_dx = 0.5 * (
					Field(frame.ux, frame, x + 1, y, z)
					- Field(frame.ux, frame, x - 1, y, z));
				double dux_dy = 0.5 * (
					Field(frame.ux, frame, x, y + 1, z)
					- Field(frame.ux, frame, x, y - 1, z));
				double dux_dz = 0.5 * (
					Field(frame.ux, frame, x, y, z + 1)
					- Field(frame.ux, frame, x, y, z - 1));
				double duy_dx = 0.5 * (
					Field(frame.uy, frame, x + 1, y, z)
					- Field(frame.uy, frame, x - 1, y, z));
				double duy_dy = 0.5 * (
					Field(frame.uy, frame, x, y + 1, z)
					- Field(frame.uy, frame, x, y - 1, z));
				double duy_dz = 0.5 * (
					Field(frame.uy, frame, x, y, z + 1)
					- Field(frame.uy, frame, x, y, z - 1));
				double duz_dx = 0.5 * (
					Field(frame.uz, frame, x + 1, y, z)
					- Field(frame.uz, frame, x - 1, y, z));
				double duz_dy = 0.5 * (
					Field(frame.uz, frame, x, y + 1, z)
					- Field(frame.uz, frame, x, y - 1, z));
				double duz_dz = 0.5 * (
					Field(frame.uz, frame, x, y, z + 1)
					- Field(frame.uz, frame, x, y, z - 1));

				double wx = duz_dy - duy_dz;
				double wy = dux_dz - duz_dx;
				double wz = duy_dx - dux_dy;
				double sxx = dux_dx;
				double syy = duy_dy;
				double szz = duz_dz;
				double sxy = 0.5 * (dux_dy + duy_dx);
				double sxz = 0.5 * (dux_dz + duz_dx);
				double syz = 0.5 * (duy_dz + duz_dy);
				double s2 =
					sxx * sxx + syy * syy + szz * szz
					+ 2.0 * (sxy * sxy + sxz * sxz + syz * syz);
				double w2 = wx * wx + wy * wy + wz * wz;
				double q = 0.25 * w2 - 0.5 * s2;
				positive += q > 0.0 ? 1.0 : 0.0;
				count += 1.0;
			}
		}
	}
	return { positive, count };
}

double MeanFrequency(
	const Analyzer::ProbeSet& set,
	bool strouhal
) {
	double weighted_sum = 0.0;
	double weight_sum = 0.0;
	double value_sum = 0.0;
	std::size_t value_count = 0;
	for (const Analyzer::Probe* probe : set.probes) {
		if (probe == nullptr) {
			continue;
		}
		const std::vector<double>& values =
			strouhal ? probe->strouhal_number : probe->shedding_frequency;
		const std::vector<double>& weights =
			probe->shedding_strength;
		for (std::size_t i = 0; i < values.size(); i++) {
			if (std::abs(values[i]) <= 1.0e-20) {
				continue;
			}
			value_sum += values[i];
			value_count++;
			double weight = i < weights.size()
				? std::abs(weights[i])
				: 1.0;
			if (weight <= 1.0e-20) {
				continue;
			}
			weighted_sum += values[i] * weight;
			weight_sum += weight;
		}
	}
	if (weight_sum > 0.0) {
		return weighted_sum / weight_sum;
	}
	return value_count > 0
		? value_sum / static_cast<double>(value_count)
		: 0.0;
}

}

Analyzer::Analyzer(
	const std::string& directory,
	std::function<void()> wait_for_writes
)
	: directory(directory),
	wait_for_writes(std::move(wait_for_writes)) {
}

void Analyzer::ReadAll() {
	std::map<int, fs::path> csv_by_step;
	std::map<int, fs::path> vti_by_step;
	for (const fs::directory_entry& entry :
		fs::directory_iterator(directory)) {
		if (!entry.is_regular_file()) {
			continue;
		}
		std::string extension = entry.path().extension().string();
		std::transform(extension.begin(), extension.end(),
			extension.begin(), [](unsigned char c) {
				return static_cast<char>(std::tolower(c));
			});
		if (extension == ".csv") {
			csv_by_step[ExtractStep(entry.path())] = entry.path();
		}
		else if (extension == ".vti") {
			vti_by_step[ExtractStep(entry.path())] = entry.path();
		}
	}

	int final_step = -1;
	for (const auto& pair : csv_by_step) {
		int step = pair.first;
		if (vti_by_step.find(step) != vti_by_step.end()) {
			final_step = step;
		}
	}
	if (final_step < 0) {
		return;
	}

	ReadCsv(csv_by_step[final_step].string());
	ReadVti(vti_by_step[final_step].string());
}

void Analyzer::ReadCsv(const std::string& path) {
	CsvTable table = ReadCsvTable(path);
	if (table.columns.empty() || table.columns[0].empty()) {
		return;
	}

	int file_step = ExtractStep(path);
	std::size_t row_count = table.columns[0].size();
	for (std::size_t row = 0; row < row_count; row++) {
		int set_index = static_cast<int>(row / 4);
		int probe_index = static_cast<int>(row % 4);
		while (static_cast<int>(probe_sets.size()) <= set_index) {
			ProbeSet set;
			for (int i = 0; i < 4; i++) {
				std::unique_ptr<Probe> probe = std::make_unique<Probe>();
				probe->set_index = static_cast<int>(probe_sets.size());
				probe->probe_index = i;
				set.probes[i] = probe.get();
				probes.push_back(std::move(probe));
			}
			probe_sets.push_back(set);
		}

		Probe& probe = *probe_sets[set_index].probes[probe_index];
		double row_step = Value(table, row, "step");
		probe.steps.push_back(
			row_step > 0.0 ? static_cast<int>(row_step) : file_step);
		probe.coordinate = {
			Value(table, row, "x"),
			Value(table, row, "y"),
			Value(table, row, "z")
		};
		if (probe.raw_headers.empty()) {
			probe.raw_headers = table.headers;
			probe.raw_columns.resize(probe.raw_headers.size());
		}
		for (std::size_t i = 0; i < probe.raw_headers.size(); i++) {
			probe.raw_columns[i].push_back(
				Value(table, row, probe.raw_headers[i]));
		}
		probe.vorticity_peak.push_back(
			Value(table, row, "vorticity_peak"));
		probe.local_rotation_strength.push_back(
			Value(table, row, "local_rotation_strength"));
		probe.q_positive_fraction.push_back(
			Value(table, row, "q_positive_fraction"));
		probe.wake_velocity_deficit.push_back(
			Value(table, row, "wake_velocity_deficit"));
		probe.incoming_flow_disturbance.push_back(
			Value(table, row, "incoming_flow_disturbance"));
		probe.shedding_frequency.push_back(
			Value(table, row, "shedding_frequency"));
		probe.shedding_amplitude.push_back(
			Value(table, row, "shedding_amplitude"));
		probe.shedding_strength.push_back(
			Value(table, row, "shedding_strength"));
		probe.strouhal_number.push_back(
			Value(table, row, "strouhal_number"));
		probe.drag_x.push_back(Value(table, row, "drag_x"));
		probe.drag_y.push_back(Value(table, row, "drag_y"));
		probe.drag_z.push_back(Value(table, row, "drag_z"));
	}
}

void Analyzer::ReadVti(const std::string& path) {
	vtkNew<vtkXMLImageDataReader> reader;
	reader->SetFileName(path.c_str());
	reader->Update();

	vtkImageData* image = reader->GetOutput();
	if (image == nullptr) {
		std::cerr << "Analyzer: cannot read VTI: " << path << '\n';
		return;
	}

	FieldFrame frame;
	frame.step = ExtractStep(path);
	image->GetDimensions(frame.dimensions);
	vtkPointData* point_data = image->GetPointData();
	if (point_data == nullptr) {
		return;
	}

	CopyComponent(point_data->GetArray("ux"), 0, frame.ux);
	CopyComponent(point_data->GetArray("uy"), 0, frame.uy);
	CopyComponent(point_data->GetArray("uz"), 0, frame.uz);
	CopyComponent(point_data->GetArray("omega_x"), 0, frame.omega_x);
	CopyComponent(point_data->GetArray("omega_y"), 0, frame.omega_y);
	CopyComponent(point_data->GetArray("omega_z"), 0, frame.omega_z);
	CopyComponent(point_data->GetArray("vorticity"), 0, frame.vorticity);
	CopyComponent(point_data->GetArray("rho"), 0, frame.rho);

	vtkDataArray* solid_array = point_data->GetArray("solid");
	if (solid_array != nullptr) {
		frame.solid.resize(
			static_cast<std::size_t>(solid_array->GetNumberOfTuples()));
		for (vtkIdType i = 0; i < solid_array->GetNumberOfTuples(); i++) {
			frame.solid[static_cast<std::size_t>(i)] =
				solid_array->GetComponent(i, 0) != 0.0 ? 1 : 0;
		}
	}
	fields.push_back(std::move(frame));
}

void Analyzer::analyze() {
	if (wait_for_writes) {
		wait_for_writes();
	}

	fields.clear();
	probes.clear();
	probe_sets.clear();
	ReadAll();

	if (fields.empty() || probe_sets.empty()) {
		return;
	}

	const FieldFrame& first = fields.front();
	const int nx = first.dimensions[0];
	const int ny = first.dimensions[1];
	const int nz = first.dimensions[2];

	int solid_min_x = nx;
	int solid_max_x = -1;
	for (int z = 0; z < nz; z++) {
		for (int y = 0; y < ny; y++) {
			for (int x = 0; x < nx; x++) {
				std::size_t index = Cell(first, x, y, z);
				bool interior =
					x > 0 && x < nx - 1
					&& y > 0 && y < ny - 1
					&& z > 0 && z < nz - 1;
				if (interior
					&& !first.solid.empty()
					&& first.solid[index]) {
					solid_min_x = std::min(solid_min_x, x);
					solid_max_x = std::max(solid_max_x, x);
				}
			}
		}
	}

	const int wake_begin = solid_max_x >= 0
		? std::max(1, solid_max_x + 1)
		: 1;
	const int wake_x = std::max(1, std::min(nx - 2, wake_begin));
	const int body_length = std::max(1, solid_max_x - solid_min_x + 1);
	const int q_x_begin = std::max(1, wake_begin + 1);
	const int q_x_end = std::min(nx - 1, solid_max_x + 2 * body_length);

	// Projected frontal area (y-z footprint of interior solid cells).
	double projected_area = 0.0;
	if (!first.solid.empty()) {
		std::vector<unsigned char> projected(
			static_cast<std::size_t>(ny) * nz, 0);
		for (int z = 1; z < nz - 1; z++) {
			for (int y = 1; y < ny - 1; y++) {
				for (int x = 1; x < nx - 1; x++) {
					std::size_t index = Cell(first, x, y, z);
					if (first.solid[index]) {
						projected[static_cast<std::size_t>(z) * ny + y] = 1;
					}
				}
			}
		}
		for (unsigned char value : projected) {
			projected_area += value != 0 ? 1.0 : 0.0;
		}
	}
	const double drag_reference_area = std::max(1.0, projected_area);

	double reference_area = 1.0;
	if (solid_min_x < nx) {
		double area = 0.0;
		for (int z = 0; z < nz; z++) {
			for (int y = 0; y < ny; y++) {
				std::size_t index = Cell(first, solid_min_x, y, z);
				if (!first.solid.empty() && first.solid[index]) {
					area += 1.0;
				}
			}
		}
		reference_area = std::max(1.0, area);
	}

	double ew_sum = 0.0;
	double momentum_sum = 0.0;
	double q_positive_sum = 0.0;
	double q_count_sum = 0.0;
	double enstrophy_sum = 0.0;
	double enstrophy_cells = 0.0;

	for (const FieldFrame& frame : fields) {
		double inlet_sum = 0.0;
		double inlet_count = 0.0;
		for (int z = 0; z < nz; z++) {
			for (int y = 0; y < ny; y++) {
				if (Fluid(frame, 1, y, z)) {
					inlet_sum += Field(frame.ux, frame, 1, y, z);
					inlet_count += 1.0;
				}
			}
		}
		double u_inf = inlet_count > 0.0 ? inlet_sum / inlet_count : 0.0;

		double frame_ew = 0.0;
		double frame_volume = 0.0;
		double frame_enstrophy = 0.0;
		for (int z = 1; z < nz - 1; z++) {
			for (int y = 1; y < ny - 1; y++) {
				for (int x = wake_begin; x < nx - 1; x++) {
					if (!Fluid(frame, x, y, z)) {
						continue;
					}
					double dx = Field(frame.ux, frame, x, y, z) - u_inf;
					double dy = Field(frame.uy, frame, x, y, z);
					double dz = Field(frame.uz, frame, x, y, z);
					frame_ew += 0.5 * (dx * dx + dy * dy + dz * dz);
					frame_volume += 1.0;

					double wx = Field(frame.omega_x, frame, x, y, z);
					double wy = Field(frame.omega_y, frame, x, y, z);
					double wz = Field(frame.omega_z, frame, x, y, z);
					frame_enstrophy += 0.5 * (wx * wx + wy * wy + wz * wz);
				}
			}
		}

		double frame_momentum = 0.0;
		for (int z = 0; z < nz; z++) {
			for (int y = 0; y < ny; y++) {
				if (!Fluid(frame, wake_x, y, z)) {
					continue;
				}
				double ux_wake = Field(frame.ux, frame, wake_x, y, z);
				double density = frame.rho.empty()
					? 1.0
					: frame.rho[Cell(frame, wake_x, y, z)];
				frame_momentum += density * ux_wake * (u_inf - ux_wake);
			}
		}

		std::pair<double, double> q = QFraction(frame, q_x_begin, q_x_end);
		ew_sum += frame_volume > 0.0
			? frame_ew / frame_volume
			: 0.0;
		momentum_sum += frame_momentum;
		q_positive_sum += q.first;
		q_count_sum += q.second;
		enstrophy_sum += frame_enstrophy;
		enstrophy_cells += frame_volume;
	}

	const double frame_count = static_cast<double>(fields.size());
	const double ew_bar = ew_sum / frame_count;
	const double momentum_bar = momentum_sum / frame_count;
	const double q_positive_fraction =
		q_count_sum > 0.0 ? q_positive_sum / q_count_sum : 0.0;
	const double omega_bar = enstrophy_cells > 0.0
		? enstrophy_sum / enstrophy_cells
		: 0.0;

	double inlet_sum = 0.0;
	double inlet_count = 0.0;
	for (const FieldFrame& frame : fields) {
		for (int z = 0; z < nz; z++) {
			for (int y = 0; y < ny; y++) {
				if (Fluid(frame, 1, y, z)) {
					inlet_sum += Field(frame.ux, frame, 1, y, z);
					inlet_count += 1.0;
				}
			}
		}
	}
	const double u_inf = inlet_count > 0.0 ? inlet_sum / inlet_count : 0.0;
	const double drag_coefficient = u_inf > 1.0e-20
		? momentum_bar / (0.5 * u_inf * u_inf * reference_area)
		: 0.0;

	double drag_sum = 0.0;
	std::size_t drag_count = 0;
	for (const std::unique_ptr<Probe>& probe : probes) {
		for (double value : probe->drag_x) {
			drag_sum += value;
			drag_count++;
		}
	}
	const double drag_mean = drag_count > 0
		? drag_sum / static_cast<double>(drag_count)
		: 0.0;
	const double drag_coefficient_exchange = u_inf > 1.0e-20
		? drag_mean / (0.5 * u_inf * u_inf * drag_reference_area)
		: 0.0;

	for (std::size_t set_index = 0; set_index < probe_sets.size(); set_index++) {
		const double frequency = MeanFrequency(probe_sets[set_index], false);
		const double strouhal = MeanFrequency(probe_sets[set_index], true);
		std::cout << std::scientific << std::setprecision(6);
		std::cout << "  1) Ew_bar=" << ew_bar
			<< " wake_momentum=" << momentum_bar
			<< " Cd_approx=" << drag_coefficient
			<< " Cd_drag=" << drag_coefficient_exchange
			<< " drag_x=" << drag_mean << '\n';
		std::cout << "  2) Q_positive_fraction=" << q_positive_fraction << '\n';
		std::cout << "  3) Omega_bar=" << omega_bar << '\n';
		std::cout << "  4) shedding_frequency=" << frequency
			<< " Strouhal=" << strouhal << '\n';
	}
}
