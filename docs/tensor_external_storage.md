# Externally owned Tensor values

`Tensor<T>::from_external(shape, owner, values, count)` creates a
Tensor over an existing contiguous array. It does not allocate or copy the
numerical payload. `owner` is a `shared_ptr<const void>` whose control block
keeps that array alive; an aliasing shared pointer points at `values`.

```cpp
const std::shared_ptr<const void> owner = buffer;
double *values = buffer->data() + offset;
const std::size_t count = shape.get_shape_all();
const RI::Tensor<double> tensor =
    RI::Tensor<double>::from_external(shape, owner, values, count);
```

The caller must check that the selected range fits in the buffer and ensure
that its address remains stable while views exist. A nonempty
view requires non-null values, a live owner, and a matching element count.

Copies and reshapes retain the same external storage. `copy()` explicitly
creates a private Tensor. The existing shallow-const access contract is
unchanged: even a const Tensor exposes `T*` and `T&`. Writes are visible through
all aliases. Only a mutable `T*` may be supplied to the factory; this interface
does not accept truly const arrays or enforce read-only publication. For
shared input data, the caller must finish all writes before publication and
prevent writes by subsequent consumers.

The existing `data` member remains the private valarray owner. It is null for
external views; use `ptr()`, `size()`, and `reshape()` when accepting either
storage kind. Arithmetic results and explicit copies own their output arrays.

Private Tensor serialization retains the existing `ar(shape, data)` format.
External views reject serialization before writing a Tensor payload. An
explicit `copy()` is required to use the existing serialization path, making
the extra allocation visible to the caller.

This interface is independent of MPI and GPU backends. An MPI shared window
can supply its storage, but the caller must coordinate publication and
collective destruction. Shared-pointer reference counts are local to each
process: keep a coordinated window owner, release all views before freeing
that owner, and finish before MPI finalization. See the separate
[node sharing adapter](node_shared_tensors.md) for MPI window transport.

The focused CPU tests use an existing BLAS and cereal installation:

```bash
cmake -S unittests -B build-tensor -DCEREAL_ROOT=/path/to/cereal -DBUILD_NODE_SHARED_TESTS=OFF
cmake --build build-tensor --target test_tensor_external
OMP_NUM_THREADS=1 ctest --test-dir build-tensor --output-on-failure
```
