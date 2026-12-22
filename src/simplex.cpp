#include "fcn.hpp"
#include "pybind11.hpp"
#include <Minuit2/FCNBase.h>
#include <Minuit2/MnSimplex.h>

namespace py = pybind11;
using namespace ROOT::Minuit2;

void bind_simplex(py::module_& m) {
  py::class_<MnSimplex, MnApplication>(m, "MnSimplex")

      .def(py::init<const FCNBase&, const MnUserParameterState&, const MnStrategy&>(),
           py::keep_alive<1, 2>())
      .def("set_print_level",
           [](MnSimplex& self, int lvl) {
             return self.Minimizer().Builder().SetPrintLevel(lvl);
           })

      ;
}
