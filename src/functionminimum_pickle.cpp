#include "pybind11.hpp"
#include <Minuit2/FunctionMinimum.h>
#include <Minuit2/MinimumSeed.h>
#include <Minuit2/MinimumState.h>
#include <Minuit2/MnUserParameterState.h>
#include <vector>

namespace py = pybind11;
using namespace ROOT::Minuit2;

py::tuple seed2py(const MinimumSeed& seed);

MinimumSeed py2seed(py::tuple tp);

py::tuple fmin_getstate(const FunctionMinimum& self) {
  return py::make_tuple(seed2py(self.Seed()), self.Up(), self.States(),
                        self.IsAboveMaxEdm(), self.HasReachedCallLimit(),
                        self.UserState());
}

FunctionMinimum fmin_setstate(py::tuple tp) {
  if (tp.size() != 6) throw std::runtime_error("FunctionMinimum invalid state");

  const auto seed = py2seed(tp[0]);
  const auto up = tp[1].cast<double>();
  const auto states = tp[2].cast<std::vector<MinimumState>>();
  const auto above_max_edm = tp[3].cast<bool>();
  const auto reached_call_limit = tp[4].cast<bool>();

  // Both flags are only true if the EDM is NaN, and then IsAboveMaxEdm() is always
  // true. The user state in tp[5] is not needed, it is computed from the other data.
  auto status = FunctionMinimum::MnValid;
  if (reached_call_limit)
    status = FunctionMinimum::MnReachedCallLimit;
  else if (above_max_edm)
    status = FunctionMinimum::MnAboveMaxEdm;
  return FunctionMinimum(seed, states, up, status);
}
