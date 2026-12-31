#include "Minuit2/MnPrint.h"
#include "pybind11.hpp"

using ROOT::Minuit2::MnPrint;

void MnPrint::Impl(MnPrint::Verbosity level, const std::string& s) {
  try {
    pybind11::module_::import("iminuit._logging")
        .attr("_message")(static_cast<int>(level), s);
  } catch (pybind11::error_already_set& e) {
    // Minuit2 also logs from destructors, where an exception terminates the process.
    // So report the exception and go on, but let Python raise Ctrl-C again when it runs
    // next, usually in the cost function.
    // PyErr_SetInterrupt is not available on PyPy.
    if (e.matches(PyExc_KeyboardInterrupt))
      pybind11::module_::import("_thread").attr("interrupt_main")();
    else
      e.discard_as_unraisable("message of Minuit2");
  }
}
