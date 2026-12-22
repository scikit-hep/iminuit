#include "equal.hpp"
#include "pybind11.hpp"
#include <Minuit2/MinuitParameter.h>

namespace ROOT {
namespace Minuit2 {

bool operator==(const MinuitParameter& a, const MinuitParameter& b) {
  return a.Number() == b.Number() && a.GetName() == b.GetName() &&
         a.Value() == b.Value() && a.Error() == b.Error() &&
         a.IsConst() == b.IsConst() && a.IsFixed() == b.IsFixed() &&
         a.HasLimits() == b.HasLimits() && a.HasLowerLimit() == b.HasLowerLimit() &&
         a.HasUpperLimit() == b.HasUpperLimit() &&
         nan_equal(a.LowerLimit(), b.LowerLimit()) &&
         nan_equal(a.UpperLimit(), b.UpperLimit());
}

} // namespace Minuit2
} // namespace ROOT

namespace py = pybind11;
using namespace ROOT::Minuit2;

void bind_minuitparameter(py::module_& m) {
  py::class_<MinuitParameter>(m, "MinuitParameter")

      .def_property_readonly("number", &MinuitParameter::Number)
      .def_property_readonly("name", &MinuitParameter::GetName)
      .def_property_readonly("value", &MinuitParameter::Value)
      .def_property_readonly("error", &MinuitParameter::Error)
      .def_property_readonly("is_const", &MinuitParameter::IsConst)
      .def_property_readonly("is_fixed", &MinuitParameter::IsFixed)
      .def_property_readonly("has_limits", &MinuitParameter::HasLimits)
      .def_property_readonly("has_lower_limit", &MinuitParameter::HasLowerLimit)
      .def_property_readonly("has_upper_limit", &MinuitParameter::HasUpperLimit)
      .def_property_readonly("lower_limit", &MinuitParameter::LowerLimit)
      .def_property_readonly("upper_limit", &MinuitParameter::UpperLimit)

      .def(py::self == py::self)

      .def(py::pickle(
          [](const MinuitParameter& self) {
            return py::make_tuple(self.Number(), self.GetName(), self.Value(),
                                  self.Error(), self.IsConst(), self.IsFixed(),
                                  self.LowerLimit(), self.UpperLimit(),
                                  self.HasLowerLimit(), self.HasUpperLimit());
          },
          [](py::tuple tp) {
            if (tp.size() != 10)
              throw std::runtime_error("MinuitParameter invalid state");

            const auto num = tp[0].cast<unsigned>();
            const auto name = tp[1].cast<std::string>();
            const auto val = tp[2].cast<double>();
            const auto err = tp[3].cast<double>();
            const auto is_const = tp[4].cast<bool>();
            const auto is_fixed = tp[5].cast<bool>();
            const auto low = tp[6].cast<double>();
            const auto up = tp[7].cast<double>();
            const auto has_low = tp[8].cast<bool>();
            const auto has_up = tp[9].cast<bool>();

            auto p = is_const ? MinuitParameter(num, name, val)
                              : MinuitParameter(num, name, val, err);
            p.SetError(err);
            if (is_fixed) p.Fix();
            if (has_low && has_up)
              p.SetLimits(low, up);
            else if (has_low)
              p.SetLowerLimit(low);
            else if (has_up)
              p.SetUpperLimit(up);

            return p;
          }))

      ;
}
