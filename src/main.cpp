#include "pybind11.hpp"

namespace py = pybind11;

void bind_application(py::module_&);
void bind_contours(py::module_&);
void bind_fcn(py::module_&);
void bind_fumili(py::module_&);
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
  // Register each class before the classes and functions that use it in their
  // signatures. Otherwise pybind11 writes the C++ name into the signature, for
  // example ROOT::Minuit2::MnStrategy, and type stubs cannot be generated.
  bind_machineprecision(m);
  bind_print(m);
  bind_strategy(m);
  bind_fcn(m);
  bind_minuitparameter(m);
  bind_usercovariance(m);
  bind_usertransformation(m);
  bind_userparameterstate(m);
  bind_minimumstate(m);
  bind_functionminimum(m);
  bind_application(m);
  bind_hesse(m);
  bind_migrad(m);
  bind_fumili(m);
  bind_scan(m);
  bind_simplex(m);
  bind_minos(m);
  bind_contours(m);
}
