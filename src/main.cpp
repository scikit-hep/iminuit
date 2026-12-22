#include "pybind11.hpp"

namespace py = pybind11;

void bind_application(py::module_&);
void bind_contours(py::module_&);
void bind_fcn(py::module_&);
void bind_functionminimum(py::module_&);
void bind_hesse(py::module_&);
void bind_machineprecision(py::module_&);
void bind_migrad(py::module_&);
void bind_minimumstate(py::module_&);
void bind_minos(py::module_&);
void bind_minuitparameter(py::module_&);
void bind_print(py::module_&);
void bind_scan(py::module_&);
void bind_simplex(py::module_&);
void bind_strategy(py::module_&);
void bind_usercovariance(py::module_&);
void bind_userparameterstate(py::module_&);
void bind_usertransformation(py::module_&);

PYBIND11_MODULE(_core, m, py::mod_gil_not_used()) {
  bind_application(m);
  bind_contours(m);
  bind_fcn(m);
  bind_functionminimum(m);
  bind_hesse(m);
  bind_machineprecision(m);
  bind_migrad(m);
  bind_minimumstate(m);
  bind_minos(m);
  bind_minuitparameter(m);
  bind_print(m);
  bind_scan(m);
  bind_simplex(m);
  bind_strategy(m);
  bind_usercovariance(m);
  bind_userparameterstate(m);
  bind_usertransformation(m);
}
