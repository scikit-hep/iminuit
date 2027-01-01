#include "fcn.hpp"
#include "pybind11.hpp"
#include <Minuit2/FumiliFCNBase.h>
#include <Minuit2/FumiliMinimizer.h>
#include <Minuit2/FunctionMinimum.h>
#include <Minuit2/MnStrategy.h>
#include <Minuit2/MnUserParameterState.h>
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace ROOT::Minuit2;

namespace {

/**
   Adds the gradient and the approximate Hessian to an FCN.

   Both functions are called with the parameter vector as a Numpy array. value returns
   the cost and may keep intermediate results for linearize, which returns the
   gradient with shape (K,) and the approximate Hessian with shape (K, K), both summed
   over the data. The sum is computed in Python, where it is a vectorized operation, so
   there is one Python call per iteration and none per data point.
*/
class FumiliFCN : public FumiliFCNBase {
public:
  FumiliFCN(const FCN& fcn, py::function value, py::function linearize, unsigned npar)
      : FumiliFCNBase(npar)
      , fcn_{fcn}
      , value_{std::move(value)}
      , linearize_{std::move(linearize)} {}

  double operator()(const std::vector<double>& x) const override {
    return fcn_.check_value(py::cast<double>(value_(as_array(x))), x);
  }

  double Up() const override { return fcn_.Up(); }

  void EvaluateAll(const std::vector<double>& x) override {
    const auto n = static_cast<py::ssize_t>(x.size());
    using darray = py::array_t<double, py::array::c_style | py::array::forcecast>;
    const auto result = py::cast<std::pair<darray, darray>>(linearize_(as_array(x)));
    const auto& [g, h] = result;
    if (g.ndim() != 1 || g.shape(0) != n)
      throw std::runtime_error("gradient must have shape (K,)");
    if (h.ndim() != 2 || h.shape(0) != n || h.shape(1) != n)
      throw std::runtime_error("approximate Hessian must have shape (K, K)");
    std::copy(g.data(), g.data() + n, Gradient().begin());
    // Minuit2 stores the lower triangle
    auto out = Hessian().begin();
    for (py::ssize_t i = 0; i < n; ++i)
      out = std::copy(h.data(i, 0), h.data(i, 0) + i + 1, out);
  }

private:
  static py::array_t<double> as_array(const std::vector<double>& x) {
    return py::array_t<double>(static_cast<py::ssize_t>(x.size()), x.data());
  }

  const FCN& fcn_;
  py::function value_, linearize_;
};

FunctionMinimum fumili(const FCN& fcn, py::function value, py::function linearize,
                       MnUserParameterState state, unsigned ncall, double tolerance,
                       std::optional<double> precision, const std::string& method) {
  FumiliFCN ffcn(fcn, std::move(value), std::move(linearize),
                 static_cast<unsigned>(state.Params().size()));
  FumiliMinimizer minimizer;
  minimizer.SetMethod(method);
  if (precision) state.SetPrecision(*precision);
  // The strategy only decides whether Minuit2 runs Hesse at the end. The caller does
  // that.
  return minimizer.Minimize(ffcn, state, MnStrategy(0), ncall, tolerance);
}

} // namespace

void bind_fumili(py::module_& m) {
  m.def("fumili", &fumili, py::arg("fcn"), py::arg("value"), py::arg("linearize"),
        py::arg("state"), py::arg("ncall"), py::arg("tolerance"),
        py::arg("precision") = py::none(), py::arg("method") = "tr");
}
