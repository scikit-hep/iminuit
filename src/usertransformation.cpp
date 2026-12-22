#include "pybind11.hpp"
#include <Minuit2/MnUserTransformation.h>

namespace py = pybind11;
using namespace ROOT::Minuit2;

namespace {

int size(const MnUserTransformation& self) {
  return static_cast<int>(self.Parameters().size());
}

auto iter(const MnUserTransformation& self) {
  return py::make_iterator(self.Parameters().begin(), self.Parameters().end());
}

// Minuit2 only asserts on the index, which is compiled out in release builds
unsigned ext_index(const MnUserTransformation& self, int i) {
  const int n = size(self);
  if (i < 0) i += n;
  if (i < 0 || i >= n) throw py::index_error();
  return static_cast<unsigned>(i);
}

unsigned int_index(const MnUserTransformation& self, int i) {
  const int n = static_cast<int>(self.VariableParameters());
  if (i < 0) i += n;
  if (i < 0 || i >= n) throw py::index_error();
  return static_cast<unsigned>(i);
}

const auto& getitem(const MnUserTransformation& self, int i) {
  return self.Parameter(ext_index(self, i));
}

// Add a copy of the parameter. Its value differs from the initial value if the user
// set a value outside of the limits, because only the former is clipped.
void add(MnUserTransformation& self, const MinuitParameter& p, double initial) {
  const auto i = static_cast<unsigned>(self.Parameters().size());
  if (p.IsConst())
    self.Add(p.GetName(), p.Value());
  else
    self.Add(p.GetName(), p.Value(), p.Error());
  self.SetError(i, p.Error());

  if (initial < p.Value())
    self.SetLowerLimit(i, p.Value());
  else if (initial > p.Value())
    self.SetUpperLimit(i, p.Value());
  self.SetValue(i, initial);

  if (p.HasLowerLimit() && p.HasUpperLimit())
    self.SetLimits(i, p.LowerLimit(), p.UpperLimit());
  else if (p.HasLowerLimit())
    self.SetLowerLimit(i, p.LowerLimit());
  else if (p.HasUpperLimit())
    self.SetUpperLimit(i, p.UpperLimit());
  else
    self.RemoveLimits(i);

  if (p.IsFixed()) self.Fix(i);
}

} // namespace

void bind_usertransformation(py::module_& m) {
  py::class_<MnUserTransformation>(m, "MnUserTransformation")

      .def(py::init<>())

      .def("name",
           [](const MnUserTransformation& self, int i) -> const std::string& {
             return self.GetName(ext_index(self, i));
           })
      .def("index", &MnUserTransformation::FindIndex)
      .def("ext2int", [](const MnUserTransformation& self, int i,
                         double x) { return self.Ext2int(ext_index(self, i), x); })
      .def("int2ext", [](const MnUserTransformation& self, int i,
                         double x) { return self.Int2ext(int_index(self, i), x); })
      .def("dint2ext", [](const MnUserTransformation& self, int i,
                          double x) { return self.DInt2Ext(int_index(self, i), x); })
      .def("ext_of_int", [](const MnUserTransformation& self,
                            int i) { return self.ExtOfInt(int_index(self, i)); })
      .def("int_of_ext", [](const MnUserTransformation& self,
                            int i) { return self.IntOfExt(ext_index(self, i)); })
      .def_property_readonly("variable_parameters",
                             &MnUserTransformation::VariableParameters)

      .def("__len__", size)
      .def("__iter__", iter, py::keep_alive<0, 1>())
      .def("__getitem__", getitem)

      .def(py::pickle(
          [](const MnUserTransformation& self) {
            std::vector<unsigned> ext_of_int;
            for (unsigned i = 0; i < self.VariableParameters(); ++i)
              ext_of_int.push_back(self.ExtOfInt(i));
            return py::make_tuple(self.Precision().Eps(), self.Parameters(), ext_of_int,
                                  self.InitialParValues());
          },
          [](py::tuple tp) {
            if (tp.size() != 4)
              throw std::runtime_error("MnUserTransformation invalid state");

            MnUserTransformation tr;
            tr.SetPrecision(tp[0].cast<double>());

            const auto pars = tp[1].cast<std::vector<MinuitParameter>>();
            const auto initial = tp[3].cast<std::vector<double>>();
            for (unsigned i = 0; i < pars.size(); ++i) add(tr, pars[i], initial.at(i));

            // the variable parameters
            for (auto i : tp[2].cast<std::vector<unsigned>>()) tr.Release(i);
            return tr;
          }))

      ;
}
