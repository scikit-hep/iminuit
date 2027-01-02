#include "Minuit2/MnPrint.h"
#include "pybind11.hpp"

using ROOT::Minuit2::MnPrint;
using namespace pybind11::literals;

void MnPrint::Impl(MnPrint::Verbosity level, const std::string& s) {
  const char* label[5] = {"E ", "W ", "I ", "D ", "T "};
  const int ilevel = static_cast<int>(level);
  try {
    // one write per message, so that threads do not write into the lines of each other
    pybind11::print(label[ilevel] + s + "\n", "end"_a = "");
  } catch (const pybind11::error_already_set& e) {
    // Minuit2 also logs from destructors, where an exception terminates the process.
    // So drop a message that cannot be printed, but let Python raise Ctrl-C again when
    // it runs next, usually in the cost function.
    // PyErr_SetInterrupt is not available on PyPy.
    if (e.matches(PyExc_KeyboardInterrupt))
      pybind11::module_::import("_thread").attr("interrupt_main")();
  }
}
