#include "equal.hpp"
#include "fcn.hpp"
#include "pybind11.hpp"
#include <Minuit2/FunctionMinimum.h>
#include <Minuit2/MnStrategy.h>
#include <Minuit2/MnUserParameterState.h>

namespace py = pybind11;
using namespace ROOT::Minuit2;

FunctionMinimum init(const FCN& fcn, const MnUserParameterState& st,
                     const MnStrategy& str, double edm_goal);

using darray = py::array_t<double, py::array::c_style | py::array::forcecast>;

FunctionMinimum init2(const MnUserTransformation& tr, darray par, darray hess_inv,
                      darray grad, double fval, double up, double edm_goal, int nfcn,
                      int max_nfcn, bool exact_hess_inv);

py::tuple fmin_getstate(const FunctionMinimum&);
FunctionMinimum fmin_setstate(py::tuple);

namespace {

// FunctionMinimum::HesseFailed is false if Hesse reached the call limit, or if the
// matrix could not be inverted or is not positive definite
bool hesse_failed(const FunctionMinimum& self) {
  const auto& err = self.Error();
  return err.HesseFailed() || err.HasReachedCallLimit() || err.InvertFailed() ||
         err.IsNotPosDef();
}

// Calls, function value, EDM and external parameter values of each iteration. States
// have no parameters if MnStrategy::StorageLevel is 0.
py::list iterations(const FunctionMinimum& self) {
  const auto& trafo = self.Seed().Trafo();
  const auto n = trafo.Parameters().size();
  py::list result;
  for (const auto& st : self.States()) {
    py::object values = py::none();
    if (st.HasParameters() && st.Vec().size() == trafo.VariableParameters()) {
      py::array_t<double> x(static_cast<py::ssize_t>(n));
      for (unsigned i = 0; i < n; ++i) x.mutable_at(i) = trafo.Parameter(i).Value();
      for (unsigned i = 0; i < st.Vec().size(); ++i)
        x.mutable_at(trafo.ExtOfInt(i)) = trafo.Int2ext(i, st.Vec()(i));
      values = x;
    }
    result.append(py::make_tuple(st.NFcn(), st.Fval(), st.Edm(), values));
  }
  return result;
}

} // namespace

void bind_functionminimum(py::module_& m) {
  py::class_<FunctionMinimum>(m, "FunctionMinimum")

      .def(py::init(&init))
      .def(py::init(&init2))

      .def_property_readonly("state", &FunctionMinimum::UserState)
      .def_property_readonly("iterations", iterations)
      .def_property_readonly("nfcn", &FunctionMinimum::NFcn)
      .def_property_readonly("edm", &FunctionMinimum::Edm)
      .def_property_readonly("fval", &FunctionMinimum::Fval)
      .def_property_readonly("is_valid", &FunctionMinimum::IsValid)
      // No need to wrap HasValidParameters
      // .def_property_readonly("has_valid_parameters",
      //                        &FunctionMinimum::HasValidParameters)
      .def_property_readonly("has_accurate_covar", &FunctionMinimum::HasAccurateCovar)
      .def_property_readonly("has_posdef_covar", &FunctionMinimum::HasPosDefCovar)
      .def_property_readonly("has_made_posdef_covar",
                             &FunctionMinimum::HasMadePosDefCovar)
      .def_property_readonly("hesse_failed", hesse_failed)
      .def_property_readonly("has_covariance", &FunctionMinimum::HasCovariance)
      .def_property_readonly("is_above_max_edm", &FunctionMinimum::IsAboveMaxEdm)
      .def_property_readonly("has_reached_call_limit",
                             &FunctionMinimum::HasReachedCallLimit)
      .def_property("errordef", &FunctionMinimum::Up, &FunctionMinimum::SetErrorDef)

      .def(py::self == py::self)

      .def(py::pickle(&fmin_getstate, &fmin_setstate))

      ;
}
