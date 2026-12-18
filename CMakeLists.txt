cmake_minimum_required(VERSION 3.20)
project(tthresh VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(TTHRESH_NATIVE "Optimize for the host CPU (-march=native)" OFF)
option(TTHRESH_OPENMP "Use OpenMP if available" ON)
option(TTHRESH_TESTS "Build the tests" ON)
option(TTHRESH_FUZZ "Build everything with sanitizers, plus the decompression fuzzer" OFF)
if(TTHRESH_FUZZ)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
endif()
# A fast BLAS (Accelerate, MKL, OpenBLAS...) speeds up the Tucker decomposition
# several-fold. Off by default except on Apple, since elsewhere CMake may find
# the slow reference BLAS; set BLA_VENDOR to pick one (e.g. -DBLA_VENDOR=Intel10_64lp).
if(APPLE)
  option(TTHRESH_BLAS "Use BLAS for matrix products" ON)
else()
  option(TTHRESH_BLAS "Use BLAS for matrix products" OFF)
endif()

# Eigen: use an installed copy if there is one, otherwise fetch a pinned release
find_package(Eigen3 NO_MODULE QUIET)
if(Eigen3_FOUND AND Eigen3_VERSION VERSION_GREATER_EQUAL 3.4)
  message(STATUS "Using installed Eigen ${Eigen3_VERSION}")
else()
  include(FetchContent)
  FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
    URL_HASH SHA256=e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
    SOURCE_SUBDIR do-not-build  # headers only: don't configure Eigen's own project
    DOWNLOAD_EXTRACT_TIMESTAMP ON)
  FetchContent_MakeAvailable(eigen)
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  target_include_directories(Eigen3::Eigen SYSTEM INTERFACE ${eigen_SOURCE_DIR})
  message(STATUS "Using fetched Eigen 5.0.1")
endif()

if(TTHRESH_OPENMP)
  if(APPLE AND NOT OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
    # Apple Clang ships without OpenMP; pick up Homebrew's libomp if present
    find_program(BREW brew)
    if(BREW)
      execute_process(COMMAND ${BREW} --prefix libomp OUTPUT_VARIABLE _libomp
                      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      if(EXISTS "${_libomp}")
        set(OpenMP_ROOT "${_libomp}")
      endif()
    endif()
  endif()
  find_package(OpenMP)
endif()

add_library(tthresh_lib STATIC
  src/bitstream.cpp
  src/coder.cpp
  src/compress.cpp
  src/decompress.cpp
  src/slice.cpp
  src/tucker.cpp)
# The version lives in project() above; this exposes it to the code
configure_file(src/version.hpp.in ${PROJECT_BINARY_DIR}/generated/version.hpp @ONLY)
target_include_directories(tthresh_lib PUBLIC src ${PROJECT_BINARY_DIR}/generated)
target_link_libraries(tthresh_lib PUBLIC Eigen3::Eigen)
target_compile_options(tthresh_lib PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>)
# The coders replay the decoder's arithmetic on the encoder side; keep compilers
# from fusing multiply-adds so that every platform rounds the same way
set_source_files_properties(src/coder.cpp PROPERTIES COMPILE_OPTIONS
  "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>")
if(OpenMP_CXX_FOUND)
  target_link_libraries(tthresh_lib PUBLIC OpenMP::OpenMP_CXX)
endif()
if(TTHRESH_BLAS)
  if(APPLE AND NOT BLA_VENDOR)
    set(BLA_VENDOR Apple)
  endif()
  find_package(BLAS)
  if(BLAS_FOUND)
    target_compile_definitions(tthresh_lib PUBLIC EIGEN_USE_BLAS)
    target_link_libraries(tthresh_lib PUBLIC BLAS::BLAS)
  else()
    message(WARNING "TTHRESH_BLAS is on, but no BLAS was found: using Eigen's own products")
  endif()
endif()
if(TTHRESH_NATIVE)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
  if(HAS_MARCH_NATIVE)
    target_compile_options(tthresh_lib PUBLIC -march=native)
  else()
    target_compile_options(tthresh_lib PUBLIC -mcpu=native)
  endif()
endif()

add_executable(tthresh src/main.cpp)
target_link_libraries(tthresh PRIVATE tthresh_lib)
install(TARGETS tthresh RUNTIME DESTINATION bin)

if(TTHRESH_TESTS)
  enable_testing()
  add_executable(tthresh_tests tests/tests.cpp)
  target_link_libraries(tthresh_tests PRIVATE tthresh_lib)
  add_test(NAME unit COMMAND tthresh_tests ${PROJECT_SOURCE_DIR}/tests/data)
  add_test(NAME cli_roundtrip
    COMMAND ${CMAKE_COMMAND} -DTTHRESH=$<TARGET_FILE:tthresh>
            -DDATA=${PROJECT_SOURCE_DIR}/data/3D_sphere_64_uchar.raw
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}
            -P ${PROJECT_SOURCE_DIR}/tests/cli_roundtrip.cmake)
  add_test(NAME cli_version COMMAND tthresh --version)
  set_tests_properties(cli_version PROPERTIES
    PASS_REGULAR_EXPRESSION "^tthresh ${PROJECT_VERSION} \\(compressed format version [0-9]+\\)")
endif()

if(TTHRESH_FUZZ)
  add_executable(fuzz_decompress tests/fuzz_decompress.cpp)
  target_link_libraries(fuzz_decompress PRIVATE tthresh_lib)
endif()
