#include "fcn.hpp"
#include "pybind11.hpp"
#include <Minuit2/FCNBase.h>
#include <Minuit2/FunctionMinimum.h>
#include <Minuit2/MnHesse.h>
#include <Minuit2/MnUserFcn.h>
#include <Minuit2/MnUserParameterState.h>

namespace py = pybind11;
using namespace ROOT::Minuit2;

namespace {

// nfcn_start is the value of the call counter from which the states of min count
void update_fmin(MnHesse& self, const FCN& fcn, FunctionMinimum& min, unsigned maxcalls,
                 double maxedm, unsigned nfcn_start) {
  // We reset call counter here in contrast to MnHesse.cxx:83
  MnUserFcn mfcn(fcn, min.UserState().Trafo(), 0);

  // Run Hesse
  MinimumState st = self(mfcn, min.State(), min.UserState().Trafo(), maxcalls);

  // Need to re-evalute status of minimum, EDM could now be over max EDM or
  // maxcalls could be exhausted, see MnMigrad.cxx:187
  const auto edm = st.Edm();
  // Count like the other states of the minimum, including calls made in between
  st = MinimumState(st.Parameters(), st.Error(), st.Gradient(), edm,
                    fcn.nfcn_ - nfcn_start);
  if (edm > 10 * maxedm)
    min.Add(st, FunctionMinimum::MnAboveMaxEdm);
  else if (st.Error().HasReachedCallLimit())
    // communicate to user that call limit was reached in MnHesse
    min.Add(st, FunctionMinimum::MnReachedCallLimit);
  else if (st.Error().IsAvailable())
    min.Add(st);
}

} // namespace

void bind_hesse(py::module_& m) {

  py::class_<MnHesse>(m, "MnHesse")

      .def(py::init<const MnStrategy&>())
      .def("__call__", update_fmin)

      ;
}
