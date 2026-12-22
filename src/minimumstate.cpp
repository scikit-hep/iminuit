#include "lasymmatrix.hpp"
#include "lavector.hpp"
#include <Minuit2/MinimumState.h>

namespace py = pybind11;
using namespace ROOT::Minuit2;

namespace {

py::tuple par2py(const MinimumParameters& pars) {
  return py::make_tuple(lavector2py(pars.Vec()), lavector2py(pars.Dirin()), pars.Fval(),
                        pars.IsValid(), pars.HasStepSize());
}

MinimumParameters py2par(py::tuple tp) {
  const auto& vec = py2lavector(tp[0]);
  const auto& dirin = py2lavector(tp[1]);
  const auto fval = tp[2].cast<double>();
  const auto valid = tp[3].cast<bool>();
  const auto has_step = tp[4].cast<bool>();

  if (!valid) return MinimumParameters(vec.size(), fval);
  if (has_step) return MinimumParameters(vec, dirin, fval);
  return MinimumParameters(vec, fval);
}

py::tuple err2py(const MinimumError& err) {
  return py::make_tuple(lasymmatrix2py(err.InvHessian()), err.Dcovar(),
                        static_cast<int>(err.GetStatus()));
}

MinimumError py2err(py::tuple tp) {
  auto status = static_cast<MinimumError::Status>(tp[2].cast<int>());
  if (status == MinimumError::MnPosDef)
    return MinimumError(py2lasymmatrix(tp[0]), tp[1].cast<double>());
  return MinimumError(py2lasymmatrix(tp[0]), status);
}

py::tuple grad2py(const FunctionGradient& g) {
  return py::make_tuple(lavector2py(g.Grad()), lavector2py(g.G2()),
                        lavector2py(g.Gstep()), g.IsValid(), g.IsAnalytical());
}

FunctionGradient py2grad(py::tuple tp) {
  const auto& gr = py2lavector(tp[0]);
  const auto& g2 = py2lavector(tp[1]);
  const auto& st = py2lavector(tp[2]);
  const auto& valid = tp[3].cast<bool>();
  const auto& analytical = tp[4].cast<bool>();

  if (valid) {
    if (analytical) {
      // G2 is only stored if the user supplied it together with the gradient
      if (g2.size() > 0) return FunctionGradient{gr, g2};
      return FunctionGradient{gr};
    }
    return FunctionGradient{gr, g2, st};
  }
  return FunctionGradient{gr.size()};
}

} // namespace

void bind_minimumstate(py::module_& m) {
  py::class_<MinimumState>(m, "MinimumState")

      .def(py::init<unsigned>())

      .def_property_readonly(
          "vec", [](const MinimumState& self) { return lavector2py(self.Vec()); })
      .def_property_readonly("fval", &MinimumState::Fval)
      .def_property_readonly("edm", &MinimumState::Edm)
      .def_property_readonly("nfcn", &MinimumState::NFcn)
      .def_property_readonly("is_valid", &MinimumState::IsValid)
      .def_property_readonly("has_parameters", &MinimumState::HasParameters)
      .def_property_readonly("has_covariance", &MinimumState::HasCovariance)

      .def(py::pickle(
          [](const MinimumState& self) {
            return py::make_tuple(par2py(self.Parameters()), err2py(self.Error()),
                                  grad2py(self.Gradient()), self.Edm(), self.NFcn());
          },
          [](py::tuple tp) {
            return MinimumState(py2par(tp[0]), py2err(tp[1]), py2grad(tp[2]),
                                tp[3].cast<double>(), tp[4].cast<int>());
          }))

      ;
}
