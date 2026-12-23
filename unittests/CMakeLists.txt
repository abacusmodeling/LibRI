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

option(BUILD_NODE_SHARED_TESTS "Build MPI shared window tests" ON)
if(NOT BUILD_NODE_SHARED_TESTS)
  return()
endif()
find_package(MPI 3 REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED)
find_path(LIBCOMM_INCLUDE_DIR Comm/Comm_Tools.h HINTS "${LIBCOMM_ROOT}/include"
                                                      REQUIRED)
add_executable(test_node_shared_tensors test_node_shared_tensors.cpp)
set_target_properties(
  test_node_shared_tensors
  PROPERTIES CXX_STANDARD 11
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO)
target_include_directories(
  test_node_shared_tensors
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include" "${LIBCOMM_INCLUDE_DIR}"
          "${CEREAL_INCLUDE_DIR}")
target_link_libraries(test_node_shared_tensors
                      PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX BLAS::BLAS)
foreach(ranks IN ITEMS 1 2 4)
  add_test(
    NAME tensor_external_${ranks}
    COMMAND
      ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_tensor_external>
      ${MPIEXEC_POSTFLAGS})
  add_test(
    NAME node_shared_tensors_${ranks}
    COMMAND
      ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_node_shared_tensors>
      ${MPIEXEC_POSTFLAGS})
  set_tests_properties(
    node_shared_tensors_${ranks} tensor_external_${ranks}
    PROPERTIES PROCESSORS ${ranks} TIMEOUT 120 ENVIRONMENT
               "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")
endforeach()
