// Keep COLMAP iteration in C++ so a scan does not allocate a Python wrapper per observation.
#include <colmap/scene/reconstruction.h>
#include <pybind11/conduit/pybind11_conduit_v1.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using colmap::Reconstruction;

// The packaged pycolmap and the local compiler use different pybind11 registries.
template <class T>
T& borrow(py::handle owner) {
    auto* ptr = pybind11_conduit_v1::get_type_pointer_ephemeral<T>(owner.ptr());
    if (!ptr) throw py::error_already_set();
    return *ptr;
}

std::vector<colmap::point3D_t> range_candidates(py::handle owner,
                                               std::array<double, 3> centre,
                                               double radius) {
    const auto& model = borrow<Reconstruction>(owner);
    const Eigen::Vector3d origin(centre.data());
    std::vector<colmap::point3D_t> ids;
    for (const auto& [id, point] : model.Points3D()) {
        // A failed comparison includes NaN. The Python guard checks these tracks exactly.
        if (!point.track.Length() || !((point.xyz - origin).norm() <= radius))
            ids.push_back(id);
    }
    return ids;
}

py::tuple observation_arrays(py::handle owner) {
    const auto& image = borrow<colmap::Image>(owner);
    const auto n = static_cast<py::ssize_t>(image.NumPoints3D());
    py::array_t<double> xy({n, py::ssize_t{2}});
    py::array_t<int64_t> ids(n);
    py::ssize_t row = 0;
    for (const auto& point : image.Points2D()) {
        if (!point.HasPoint3D()) continue;
        ids.mutable_at(row) = point.point3D_id;
        xy.mutable_at(row, 0) = point.xy.x();
        xy.mutable_at(row, 1) = point.xy.y();
        ++row;
    }
    if (row != n) throw py::value_error("Inconsistent COLMAP observation count");
    return py::make_tuple(xy, ids);
}

void set_colours(py::handle owner, py::array_t<int64_t> ids, py::array_t<uint8_t> colours) {
    auto& model = borrow<Reconstruction>(owner);
    auto indices = ids.unchecked<1>();
    auto pixels = colours.unchecked<2>();
    if (pixels.shape(0) != indices.shape(0) || pixels.shape(1) != 3)
        throw py::value_error("Expected one RGB colour per point");
    for (py::ssize_t row = 0; row < indices.shape(0); ++row) {
        auto& point = model.Point3D(indices(row));
        for (int axis = 0; axis < 3; ++axis)
            point.color[axis] = pixels(row, axis);
    }
}

py::tuple layer_points(py::handle owner,
                       const std::unordered_map<colmap::image_t, int64_t>& stamps) {
    const auto& model = borrow<Reconstruction>(owner);
    const auto n = static_cast<py::ssize_t>(model.NumPoints3D());
    py::array_t<double> xyz({n, py::ssize_t{3}});
    py::array_t<uint8_t> rgb({n, py::ssize_t{3}});
    py::array_t<int64_t> times(n);
    py::ssize_t row = 0;
    for (const auto& [id, point] : model.Points3D()) {
        for (int axis = 0; axis < 3; ++axis) {
            xyz.mutable_at(row, axis) = point.xyz[axis];
            rgb.mutable_at(row, axis) = point.color[axis];
        }
        if (!point.track.Length()) throw py::value_error("Empty COLMAP track");
        int64_t first = std::numeric_limits<int64_t>::max();
        for (const auto& obs : point.track.Elements())
            first = std::min(first, stamps.at(obs.image_id));
        times.mutable_at(row++) = first;
    }
    return py::make_tuple(xyz, rgb, times);
}

PYBIND11_MODULE(_colsfm_bulk, m) {
    m.def("range_candidates", &range_candidates);
    m.def("observation_arrays", &observation_arrays);
    m.def("layer_points", &layer_points);
    m.def("set_colours", &set_colours);
}
