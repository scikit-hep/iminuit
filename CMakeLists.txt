cmake_minimum_required(VERSION 3.15...4.4)

project(iminuit LANGUAGES CXX)

if(NOT DEFINED SKBUILD)
  message(
    WARNING
      "You should call this through Python so that all variables are set; pip install -v ."
  )
endif()

include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported OUTPUT error)
# Set before pybind11_add_module() so it skips linking its own pybind11::lto
# target
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ${ipo_supported})

set(CMAKE_CXX_STANDARD
    17
    CACHE STRING "C++ version selection") # or 11, 14, 17, 20
set(CMAKE_CXX_STANDARD_REQUIRED ON) # optional, ensure standard is supported
set(CMAKE_CXX_EXTENSIONS OFF) # optional, keep compiler extensions off
find_package(pybind11 CONFIG REQUIRED)

# Minuit2 is linked statically into a Python module
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
add_subdirectory(extern/Minuit2 EXCLUDE_FROM_ALL)

file(GLOB SOURCES CONFIGURE_DEPENDS "src/*.cpp")
# App Store requires a dylib on iOS, MODULE makes a bundle
if(CMAKE_SYSTEM_NAME STREQUAL "iOS" OR PYTHON_MODULE_EXTENSION MATCHES
                                       "-iphone")
  set(core_type SHARED)
else()
  set(core_type MODULE)
endif()
pybind11_add_module(_core ${core_type} ${SOURCES})
target_include_directories(_core PRIVATE src)
target_link_libraries(_core PRIVATE Minuit2::Minuit2)
target_compile_definitions(_core PRIVATE PYBIND11_DETAILED_ERROR_MESSAGES=1)

# Add compiler-specific extra warnings
if(MSVC)
  target_compile_options(_core PRIVATE /Y-)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # lots of warnings from gcc, including odr violations
  target_compile_options(
    _core
    PRIVATE -Wall
            -Wextra
            -Werror
            -Werror=odr
            -Werror=lto-type-mismatch
            -Werror=strict-aliasing
            -pedantic
            -fstrict-aliasing)
  target_link_options(_core PRIVATE -Werror -Wodr -Wlto-type-mismatch)
else()
  # lots of warnings from clang
  target_compile_options(_core PRIVATE -Wall -Wextra -pedantic -Werror
                                       -Werror=odr -fstrict-aliasing)
  target_link_options(_core PRIVATE -Werror -Wodr)
endif()

install(
  TARGETS _core
  DESTINATION iminuit
  COMPONENT python)
