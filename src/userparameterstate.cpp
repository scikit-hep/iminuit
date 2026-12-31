#include "equal.hpp"
#include "pybind11.hpp"
#include <Minuit2/MnUserParameterState.h>
#include <type_traits>

namespace ROOT {
namespace Minuit2 {

bool operator==(const MnUserParameterState& a, const MnUserParameterState& b) {
  return a.MinuitParameters() == b.MinuitParameters() && a.Fval() == b.Fval() &&
         a.Covariance() == b.Covariance() &&
         a.GlobalCC().GlobalCC() == b.GlobalCC().GlobalCC() &&
         a.IntParameters() == b.IntParameters() &&
         a.IntCovariance().Data() == b.IntCovariance().Data() &&
         a.CovarianceStatus() == b.CovarianceStatus() && a.IsValid() == b.IsValid() &&
         a.HasCovariance() == b.HasCovariance() && a.Edm() == b.Edm() &&
         a.NFcn() == b.NFcn();
}

} // namespace Minuit2
} // namespace ROOT

namespace py = pybind11;
using namespace ROOT::Minuit2;

namespace {

int size(const MnUserParameterState& self) {
  return static_cast<int>(self.MinuitParameters().size());
}

// Minuit2 only asserts on the index, which is compiled out in release builds
unsigned index(const MnUserParameterState& self, int i) {
  const int n = size(self);
  if (i < 0) i += n;
  if (i < 0 || i >= n) throw py::index_error();
  return static_cast<unsigned>(i);
}

const MinuitParameter& getitem(const MnUserParameterState& self, int i) {
  return self.Parameter(index(self, i));
}

// py::make_iterator ends a loop with a C++ exception, which is slow compared to a
// small fit. Iterate over a list of copies instead.
py::iterator iter(const MnUserParameterState& self) {
  return py::iter(py::cast(self.MinuitParameters()));
}

py::object globalcc2py(const MnGlobalCorrelationCoeff& gcc) {
  if (gcc.IsValid()) return py::cast(gcc.GlobalCC());
  return py::cast(nullptr);
}

} // namespace

void bind_userparameterstate(py::module_& m) {
  py::class_<MnUserParameterState>(m, "MnUserParameterState")

      .def(py::init<>())
      .def(py::init<const MnUserParameterState&>())

      .def("add",
           py::overload_cast<const std::string&, double>(&MnUserParameterState::Add))
      .def("add", py::overload_cast<const std::string&, double, double>(
                      &MnUserParameterState::Add))
      .def("add", py::overload_cast<const std::string&, double, double, double, double>(
                      &MnUserParameterState::Add))
      .def("fix", [](MnUserParameterState& self, int i) { self.Fix(index(self, i)); })
      .def("release",
           [](MnUserParameterState& self, int i) { self.Release(index(self, i)); })
      .def("set_value", [](MnUserParameterState& self, int i,
                           double x) { self.SetValue(index(self, i), x); })
      .def("set_error", [](MnUserParameterState& self, int i,
                           double x) { self.SetError(index(self, i), x); })
      .def("set_limits", [](MnUserParameterState& self, int i, double a,
                            double b) { self.SetLimits(index(self, i), a, b); })
      .def("set_upper_limit", [](MnUserParameterState& self, int i,
                                 double x) { self.SetUpperLimit(index(self, i), x); })
      .def("set_lower_limit", [](MnUserParameterState& self, int i,
                                 double x) { self.SetLowerLimit(index(self, i), x); })
      .def("add_covariance",
           [](MnUserParameterState& self, const MnUserCovariance& cov) {
             // Minuit2 only asserts this
             if (cov.Nrow() != self.VariableParameters())
               throw py::value_error("size does not match number of free parameters");
             self.AddCovariance(cov);
           })
      .def("remove_limits",
           [](MnUserParameterState& self, int i) { self.RemoveLimits(index(self, i)); })
      .def_property_readonly("fval", &MnUserParameterState::Fval)
      .def_property_readonly("edm", &MnUserParameterState::Edm)
      .def_property_readonly("covariance", &MnUserParameterState::Covariance)
      .def_property_readonly(
          "globalcc",
          [](const MnUserParameterState& self) { return globalcc2py(self.GlobalCC()); })
      .def_property_readonly("is_valid", &MnUserParameterState::IsValid)
      .def_property_readonly("has_covariance", &MnUserParameterState::HasCovariance)

      .def_property_readonly("trafo", &MnUserParameterState::Trafo)
      .def_property(
          "precision",
          [](const MnUserParameterState& self) { return self.Precision().Eps(); },
          [](MnUserParameterState& self, double eps) { self.SetPrecision(eps); })

      .def("__len__", size)
      .def("__getitem__", getitem)
      .def("__iter__", iter)
      .def(py::self == py::self)

      .def(py::pickle(
          [](const MnUserParameterState& self) {
            return py::make_tuple(self.IsValid(), self.HasCovariance(),
                                  self.CovarianceStatus(), self.Fval(), self.Edm(),
                                  self.NFcn(), self.Trafo(), self.Covariance(),
                                  self.IntParameters(), self.IntCovariance());
          },
          [](py::tuple tp) {
            static_assert(std::is_standard_layout<MnUserParameterState>(), "");
            static_assert(std::is_standard_layout<MnUserParameters>(), "");

            if (tp.size() != 10)
              throw std::runtime_error("MnUserParameterState invalid state");

            struct Layout {
              bool fValid;
              bool fCovarianceValid;
              int fCovStatus; // covariance matrix status
              double fFVal;
              double fEDM;
              unsigned int fNFcn;

              MnUserParameters fParameters;
              MnUserCovariance fCovariance;

              std::vector<double> fIntParameters;
              MnUserCovariance fIntCovariance;
            };

            static_assert(sizeof(Layout) == sizeof(MnUserParameterState), "");
            static_assert(sizeof(MnUserParameters) == sizeof(MnUserTransformation), "");

            MnUserParameterState st;

            // evil workaround, will segfault or cause UB if source layout changes
            auto d = reinterpret_cast<Layout*>(&st);

            d->fValid = tp[0].cast<bool>();
            d->fCovarianceValid = tp[1].cast<bool>();
            d->fCovStatus = tp[2].cast<int>();
            d->fFVal = tp[3].cast<double>();
            d->fEDM = tp[4].cast<double>();
            d->fNFcn = tp[5].cast<unsigned>();
            reinterpret_cast<MnUserTransformation&>(d->fParameters) =
                tp[6].cast<MnUserTransformation>();
            d->fCovariance = tp[7].cast<MnUserCovariance>();
            d->fIntParameters = tp[8].cast<std::vector<double>>();
            d->fIntCovariance = tp[9].cast<MnUserCovariance>();

            return st;
          }))

      ;
}
