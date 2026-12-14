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

PYBIND11_MODULE(_colsfm_bulk, m) {
    m.def("range_candidates", &range_candidates);
    m.def("observation_arrays", &observation_arrays);
}
