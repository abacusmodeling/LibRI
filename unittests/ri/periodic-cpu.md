# Periodic CPU exchange and GW contraction check

Build the CPU tests in this directory with MPI, OpenMP, BLAS, LAPACK,
LibComm and cereal. Run the sparse correctness tests first.

```sh
cmake -S unittests/ri -B build-ri -DCMAKE_BUILD_TYPE=Release \
  -DLIBCOMM_ROOT="$LIBCOMM_ROOT" -DCEREAL_ROOT="$CEREAL_ROOT"
cmake --build build-ri --target test_lri_periodic
ctest --test-dir build-ri -R periodic_cpu --output-on-failure
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  mpirun -np 1 build-ri/test_lri_periodic --benchmark
```

The small regression uses a 3×2×1 mesh, distinct left and right
coefficients, unequal basis sizes, sparse links and a negative scale.
It compares the local result on every rank with the direct contraction
restricted to one final partner at a time for terms 11, 12 and 21.
Both CPU locking modes run with real and complex FP64 tensors.

The optional benchmark uses a dense 4×4×4 mesh with two atoms, 8 and 9
orbitals and 24 and 25 auxiliary functions. It runs the 11 term and all
four EXX/GW terms separately. Each timing is the median of five calls
after warm-up, using the maximum elapsed time across ranks per call.
It includes cal_loop3 setup and output assembly. Input redistribution,
validation and the outer application are outside this timer.

For a baseline, compile this same test against the original headers.
Use identical compiler flags, libraries, rank count and thread settings.
The no-op filter within the test selects the direct 11 implementation
for validation. It does not turn off reuse in 12 or 21.

## Example on Apple M3

One MPI rank with two OpenMP threads, Apple Clang 21 (-O3 -DNDEBUG,
C++17), Open MPI 5.0.11 and OpenBLAS 0.3.34. The baseline is upstream
02b47ea. Times are seconds per contraction.

| CPU locks | Terms | Baseline | Grouped | Speedup |
|---|---|---:|---:|---:|
| Per atom | 11 | 2.73245 | 0.121661 | 22.46× |
| Per atom | All four | 2.95638 | 0.435037 | 6.80× |
| Per block | 11 | 2.47959 | 0.123620 | 20.06× |
| Per block | All four | 2.91481 | 0.431228 | 6.76× |

Separate instrumented builds counted calls to dgemm_ and summed 2mnk.
For either lock mode, term 11 went from 2,162,688 to 98,304 calls
and all four terms from 2,457,600 to 328,192 calls (81.483 to 13.634
GFLOP). Comparing the original and optimized outputs for all four terms
gave a maximum absolute difference of 1.14e-12 over 18,496 entries per
mode. This synthetic test exercises periodic reuse. The gain depends on
the retained coefficient graph and the local distribution of cells.
