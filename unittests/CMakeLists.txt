cmake_minimum_required(VERSION 3.18)
project(libri_tensor_tests LANGUAGES CXX)

find_package(BLAS REQUIRED)
set(CEREAL_ROOT
    ""
    CACHE PATH "Existing cereal installation")
find_path(CEREAL_INCLUDE_DIR cereal/archives/binary.hpp
          HINTS "${CEREAL_ROOT}/include" REQUIRED)

add_executable(test_tensor_external test_tensor_external.cpp)
target_compile_features(test_tensor_external PRIVATE cxx_std_11)
set_target_properties(
  test_tensor_external
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)
target_include_directories(
  test_tensor_external PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include"
                               "${CEREAL_INCLUDE_DIR}")
target_link_libraries(test_tensor_external PRIVATE BLAS::BLAS)

enable_testing()
add_test(NAME tensor_external COMMAND test_tensor_external)
set_tests_properties(
  tensor_external
  PROPERTIES ENVIRONMENT
             "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")
