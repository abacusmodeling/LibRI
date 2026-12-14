cmake_minimum_required(VERSION 3.18)
project(lri_gamma_test LANGUAGES CXX)

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_path(LIBCOMM_INCLUDE Comm/Comm_Assemble/Comm_Assemble.h HINTS "${LIBCOMM_ROOT}/include" REQUIRED)
find_path(CEREAL_INCLUDE cereal/cereal.hpp HINTS "${CEREAL_ROOT}/include" REQUIRED)

add_executable(test_lri_gamma LRI-gamma-test.cpp)
target_compile_features(test_lri_gamma PRIVATE cxx_std_14)
target_include_directories(test_lri_gamma PRIVATE ../../include "${LIBCOMM_INCLUDE}" "${CEREAL_INCLUDE}")
target_link_libraries(test_lri_gamma PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX LAPACK::LAPACK BLAS::BLAS)

option(ENABLE_GPU "Test Gamma contractions on a DDLA/CUDA device" OFF)
if(ENABLE_GPU)
  find_package(LibDDLA CONFIG REQUIRED HINTS "${DDLA_ROOT}")
  target_compile_features(test_lri_gamma PRIVATE cxx_std_17)
  target_compile_definitions(test_lri_gamma PRIVATE __GPU_RI __DDLA_RI)
  target_link_libraries(test_lri_gamma PRIVATE ddla::ddla)
endif()

enable_testing()
set(rank_counts 1)
if(NOT ENABLE_GPU)
  list(APPEND rank_counts 2)
endif()
foreach(ranks IN LISTS rank_counts)
  add_test(NAME gamma_mpi_${ranks} COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${ranks}
    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_lri_gamma> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(gamma_mpi_${ranks} PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=2;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
endforeach()

if(NOT ENABLE_GPU)
  add_executable(test_ordered_gw ordered-gw.cpp)
  target_compile_features(test_ordered_gw PRIVATE cxx_std_14)
  target_include_directories(test_ordered_gw PRIVATE ../../include "${LIBCOMM_INCLUDE}" "${CEREAL_INCLUDE}")
  target_link_libraries(test_ordered_gw PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX LAPACK::LAPACK BLAS::BLAS)
  foreach(ranks IN ITEMS 1 2)
    add_test(NAME ordered_gw_mpi_${ranks} COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" ${ranks}
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_ordered_gw> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(ordered_gw_mpi_${ranks} PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=2;OMP_DYNAMIC=FALSE;MKL_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1"
      SKIP_RETURN_CODE 77 TIMEOUT 120)
  endforeach()
endif()
