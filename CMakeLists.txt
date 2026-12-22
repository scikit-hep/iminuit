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
# ROOT's Minuit2 sources never get warnings as errors; unset restores the cache
# value
set(CMAKE_COMPILE_WARNING_AS_ERROR OFF)
# SYSTEM hides warnings from Minuit2 headers
if(CMAKE_VERSION VERSION_LESS 3.25)
  add_subdirectory(extern/Minuit2 EXCLUDE_FROM_ALL)
else()
  add_subdirectory(extern/Minuit2 EXCLUDE_FROM_ALL SYSTEM)
endif()
unset(CMAKE_COMPILE_WARNING_AS_ERROR)

file(GLOB SOURCES CONFIGURE_DEPENDS "src/*.cpp")
# Apple's app stores require a dylib on mobile platforms, MODULE makes a bundle
if(SKBUILD_SOABI MATCHES "(iphone|appletv|watch|xr)(os|simulator)$")
  set(core_type SHARED)
else()
  set(core_type MODULE)
endif()
pybind11_add_module(_core ${core_type} ${SOURCES})
target_include_directories(_core PRIVATE src)
target_link_libraries(_core PRIVATE Minuit2::Minuit2)
target_compile_definitions(_core PRIVATE PYBIND11_DETAILED_ERROR_MESSAGES=1)

# Warnings are not errors by default, so new compilers do not break user builds.
# CI turns them on with -DCMAKE_COMPILE_WARNING_AS_ERROR=ON (CMake 3.24+).
if(MSVC)
  target_compile_options(_core PRIVATE /Y- /W4)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(
    _core
    PRIVATE -Wall
            -Wextra
            -Wodr
            -Wlto-type-mismatch
            -Wstrict-aliasing
            -pedantic
            -fstrict-aliasing)
  # ODR and LTO type mismatches are found at link time
  target_link_options(_core PRIVATE -Wodr -Wlto-type-mismatch)
else()
  target_compile_options(_core PRIVATE -Wall -Wextra -Wodr -pedantic
                                       -fstrict-aliasing)
  target_link_options(_core PRIVATE -Wodr)
endif()
if(CMAKE_COMPILE_WARNING_AS_ERROR AND NOT MSVC)
  target_link_options(_core PRIVATE -Werror)
endif()

install(
  TARGETS _core
  DESTINATION iminuit
  COMPONENT python)
