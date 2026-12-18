# Node shared tensor transport prototype

This opt-in prototype builds on the external Tensor storage interface. It shares
the numerical payload of rank-overlapping input tensors on each MPI shared-memory
node. It does not change existing setters or GPU placement, and does not require
a LibComm change.

Include `RI/ri/LRI_Node_Shared.h` and initialize ordinary periodic
`RI::LRI` with `set_parallel` first. The adapter uses the existing
`std::map` setter in `ri/LRI/LRI-set.hpp`. The separate Gamma class and
its key representation are outside this adapter's scope.

`RI::set_tensors_map2_node_shared(lri, context, source, labels, threshold, name)`
folds periodic keys and invokes the existing parallel policy with scalar markers
to discover exactly the keys each rank needs. Only key/shape/provider metadata is
replicated globally. The large numerical payload follows a separate transport:

1. Form each node's union of requested keys. Assign each block to one local writer.
2. Reserve writer segments in an MPI-3 shared window. Stream each contribution
   once to each requesting node. Receive the first contribution directly into its
   final segment; add subsequent contributions through a buffer bounded at 1 MiB.
3. Accumulate providers in rank order, then apply the existing screening predicate
   once per block per node. Retained blocks compact in place; rejected blocks reuse
   the same cursor. No full private receive map precedes the shared allocation.
4. Publish the window and create only the views required by each rank. Install
   through the existing setter with communication/period folding/screening off,
   preserving index construction and label registration.

For layouts with one rank per shared-memory domain, the public LRI helper uses the
existing private path. The lower-level `Node_Shared::communicate` primitive always
allocates a window, including for a singleton; its caller supplies periodic keys
and a rank-local set of requested keys directly.

## Lifetime and mutation contract

The caller creates `RI::MPI_Wrapper::Shared_Context` collectively on a communicator
congruent with LRI's communicator, and keeps it alive longer than all resulting
Tensor/LRI aliases. Shared data is read-only after publication. Tensor's historical
shallow const interface cannot enforce this contract. Code needing to mutate a
block must first call `copy()`.

Erasing a Tensor or an LRI pack does not call MPI. The context retains the windows.
Call `release_unused()` collectively to retire windows whose views have disappeared
on **every rank**, or `close()` after erasing all views. `close()` collectively rejects
outstanding aliases; it never invalidates their addresses. Calls, including context
destruction, must occur in the same order and before `MPI_Finalize`. The destructor
calls `close()` and terminates on a violated lifetime contract. It is not a general
asynchronous distributed garbage collector.

For replacement, install the new pack, then collectively call `release_unused()`.
For repeated force evaluations, retain the context and packs through their final
use. Do not release data merely because one force call has returned.

All ranks must use the same labels, threshold and pure read-only filter functions.
Multiple providers of the same key contribute additively; they are not redundant
copies. Screening before accumulation would change the mathematics.

For the shared path, a throwing screening predicate causes writers to drain
scheduled transfers and report failure collectively before publication.
Do not retain predicate arguments. The context can be reused after this error.
MPI failures and rank-local exhaustion during metadata exchange may still
require aborting the job. Use homogeneous nodes with matching scalar layouts.
Supported types are float, double and their std::complex counterparts.
Each writer constructs aligned arrays in its segment before receiving bytes.

## Scope and costs

This is an exploratory transport, not a replacement for every LibRI communication.
Metadata is globally replicated and numeric transfers follow a deterministic,
blocking block order. Those choices bound staging memory but may limit scaling or
overlap compared with the existing transport. Writers rotate across local ranks;
there is no leader holding an additional complete numerical copy.

The window reserves the unscreened union size. Compaction bounds touched output
pages by the retained payload plus the largest rejected block per writer, but the
MPI implementation can affect actual page commitment. Use node cgroup/PSS metrics
to measure physical memory; summed RSS counts shared pages repeatedly. Metadata,
the original integral arrays and other SCF workspaces remain outside this saving.
GPU upload packing and per-device tensor ownership remain unchanged.

Statistics report per-rank numerical sends (including a separate cross-node count),
the equivalent global rank-delivery payload, node union/retained sizes, local view
size, staging bound and stage times. Rank-delivery byte counts describe this input's
numerical contributions, not LibComm's metadata/protocol overhead. Do not sum the
global or node-level counters across ranks without deduplicating them.

## Verification entry points

The standalone `unittests` CMake project builds `test_node_shared_tensors` in C++11.
Use MPI-3 with thread-multiple support, OpenMP and BLAS.

```bash
cmake -S unittests -B build -DCEREAL_ROOT=/path/to/cereal -DLIBCOMM_ROOT=/path/to/LibComm
cmake --build build
ctest --test-dir build --output-on-failure
```

CTest runs one, two and four ranks. Run it across two physical nodes as well to
exercise inter-node transport, node unions and an empty destination node. Tests
cover real/complex values, chunked large blocks, contribution sums exceeding a
screening threshold, overlapping/disjoint demands, actual shared-page visibility,
empty exchanges, rebuilding and aliases held on only one rank during close.

ABACUS end-to-end validation needs an explicit caller adapter; this prototype does
not silently enable sharing or add an INPUT/environment switch. The adapter and
benchmark evidence are maintained separately from the library change.
