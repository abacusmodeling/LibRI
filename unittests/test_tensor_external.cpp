#include <RI/global/Tensor.h>
#include <cereal/archives/binary.hpp>

#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

void require(const bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template<typename Exception, typename Function>
void require_throws(const Function &function, const char *message)
{
    try
    {
        function();
    }
    catch (const Exception &)
    {
        return;
    }
    throw std::runtime_error(message);
}

void check_aliases_and_lifetime()
{
    std::weak_ptr<std::vector<double>> lifetime;
    RI::Tensor<double> retained;
    double *original = nullptr;
    {
        std::shared_ptr<std::vector<double>> storage =
            std::make_shared<std::vector<double>>(12, 0.0);
        lifetime = storage;
        for (std::size_t i = 0; i < storage->size(); ++i)
            (*storage)[i] = static_cast<double>(i + 1);
        std::shared_ptr<const void> owner = storage;
        original = storage->data();
        double *second_block = original + 4;
        const RI::Shape_Vector matrix_shape = {2, 2};
        const RI::Tensor<double> first =
            RI::Tensor<double>::from_external(matrix_shape, owner, original, 4);
        const RI::Tensor<double> same_block = first;
        const RI::Tensor<double> second =
            RI::Tensor<double>::from_external(matrix_shape, owner, second_block, 4);
        const RI::Shape_Vector flat_shape = {4};
        const RI::Tensor<double> flat = first.reshape(flat_shape);

        require(first.ptr() == original, "external view copied the numerical buffer");
        require(same_block.ptr() == original, "Tensor copy lost the alias");
        require(flat.ptr() == original, "reshape copied the numerical buffer");
        require(second.ptr() == second_block, "block offset was lost");
        require(first.data == nullptr, "external view allocated a private valarray");
        require(first(1, 1) == 4.0 && second(0, 0) == 5.0, "view values are incorrect");
        require(flat(3) == 4.0, "reshaped indexing is incorrect");
        retained = same_block;
        storage.reset();
        owner.reset();
        require(!lifetime.expired(), "owner died while views were alive");
    }
    const RI::Tensor<double> &reader = retained;
    require(reader.ptr() == original && reader(0, 0) == 1.0, "retained view is dangling");
    RI::Tensor<double> moved = std::move(retained);
    const RI::Tensor<double> &moved_reader = moved;
    require(moved_reader.ptr() == original, "move lost the external buffer");
    moved = RI::Tensor<double>();
    require(lifetime.expired(), "last view did not release its owner");
}

void check_alias_mutation_and_owned_copy()
{
    std::shared_ptr<std::vector<double>> storage =
        std::make_shared<std::vector<double>>(4, 3.0);
    const std::shared_ptr<const void> owner = storage;
    double *values = storage->data();
    const RI::Shape_Vector shape = {2, 2};
    RI::Tensor<double> view = RI::Tensor<double>::from_external(shape, owner, values, 4);
    const RI::Tensor<double> &reader = view;
    RI::Tensor<double> copy = reader.copy();
    require(copy.ptr() != reader.ptr(), "explicit copy retained the external buffer");
    copy(0, 0) = 9.0;
    require(reader(0, 0) == 3.0, "private copy wrote through to shared input");
    reader(0, 1) = 5.0; // Preserve the existing shallow-const Tensor contract.
    require((*storage)[1] == 5.0, "view did not write to the external buffer");
    require(copy(0, 1) == 3.0, "external write changed the explicit private copy");
    view += copy;
    require(reader(0, 0) == 12.0 && (*storage)[0] == 12.0, "external += failed");
    view -= copy;
    require(reader(0, 0) == 3.0 && reader(0, 1) == 5.0, "external -= failed");
}

void check_computation()
{
    const std::vector<double> initial = {1.0, 2.0, 3.0, 4.0};
    const std::shared_ptr<std::vector<double>> storage =
        std::make_shared<std::vector<double>>(initial);
    const std::shared_ptr<const void> owner = storage;
    double *values = storage->data();
    const RI::Shape_Vector shape = {2, 2};
    const RI::Tensor<double> a = RI::Tensor<double>::from_external(shape, owner, values, 4);
    const RI::Tensor<double> b = a.copy();
    const RI::Tensor<double> sum = a + b;
    const RI::Tensor<double> difference = b - a;
    const RI::Tensor<double> negative = -a;
    const RI::Tensor<double> scaled_left = 2.0 * a;
    const RI::Tensor<double> scaled_right = a * 2.0;
    require(sum(1, 1) == 8.0 && difference(1, 1) == 0.0, "mixed-storage arithmetic failed");
    require(negative(1, 1) == -4.0, "external negation failed");
    require(scaled_left(0, 1) == 4.0 && scaled_right(0, 1) == 4.0, "external scaling failed");
    RI::Tensor<double> accumulated = b.copy();
    accumulated += a;
    require(accumulated(1, 1) == 8.0, "private += external failed");
    accumulated -= a;
    require(accumulated(1, 1) == 4.0, "private -= external failed");
    const RI::Tensor<double> transposed = a.transpose();
    const RI::Tensor<double> conjugated = a.conjugate();
    require(transposed(0, 1) == 3.0 && conjugated(0, 1) == 2.0, "external transform failed");
    const double one_norm = a.norm(1.0);
    const double two_norm = a.norm(2.0);
    const double maximum_p = std::numeric_limits<double>::max();
    const double max_norm = a.norm(maximum_p);
    const double norm_error = std::abs(two_norm - std::sqrt(30.0));
    require(one_norm == 10.0 && max_norm == 4.0 && norm_error < 1.0e-12, "external norm failed");

    // Exercise a real consumer of Tensor::ptr(), not just element-wise access.
    const RI::Tensor<double> product = RI::Blas_Interface::gemm('N', 'N', 1.0, a, a);
    require(product(0, 0) == 7.0 && product(0, 1) == 10.0, "BLAS first row differs");
    require(product(1, 0) == 15.0 && product(1, 1) == 22.0, "BLAS second row differs");
    require(a.ptr() == values && a(1, 1) == 4.0, "computation modified shared input");
}

void check_complex_and_reshape()
{
    typedef std::complex<double> Complex;
    const Complex value(2.0, 3.0);
    const std::shared_ptr<std::vector<Complex>> storage =
        std::make_shared<std::vector<Complex>>(8, value);
    const std::shared_ptr<const void> owner = storage;
    Complex *values = storage->data();
    const RI::Shape_Vector shape = {2, 2, 2};
    const RI::Tensor<Complex> a = RI::Tensor<Complex>::from_external(shape, owner, values, 8);
    const RI::Shape_Vector matrix_shape = {4, 2};
    const RI::Tensor<Complex> matrix = a.reshape(matrix_shape);
    const RI::Shape_Vector four_dimensional_shape = {1, 2, 2, 2};
    const RI::Tensor<Complex> four_dimensional = a.reshape(four_dimensional_shape);
    require(a(1, 1, 1) == value && four_dimensional(0, 1, 1, 1) == value, "multidimensional view failed");
    const RI::Tensor<Complex> conjugated = a.conjugate();
    const RI::Tensor<Complex> adjoint = matrix.dagger();
    const Complex expected(2.0, -3.0);
    require(conjugated(1, 1, 1) == expected && adjoint(1, 3) == expected, "complex conjugation failed");
    require(matrix.ptr() == values, "3D to 2D reshape copied shared input");
    const RI::Tensor<double> real_part = RI::Global_Func::convert<double>(a);
    require(real_part(1, 1, 1) == 2.0, "external type conversion failed");
}

void check_serialization()
{
    RI::Tensor<double> private_tensor({2, 2});
    private_tensor(0, 0) = 7.0;
    RI::Tensor<double> private_alias = private_tensor;
    std::stringstream stream;
    {
        cereal::BinaryOutputArchive output(stream);
        output(private_tensor, private_alias);
    }
    RI::Tensor<double> restored;
    RI::Tensor<double> restored_alias;
    {
        cereal::BinaryInputArchive input(stream);
        input(restored, restored_alias);
    }
    require(restored(0, 0) == 7.0, "private serialization lost values");
    require(restored.ptr() == restored_alias.ptr(), "private serialization lost alias identity");
    const std::shared_ptr<const void> owner = private_tensor.data;
    double *values = private_tensor.ptr();
    const RI::Shape_Vector shape = {2, 2};
    RI::Tensor<double> external = RI::Tensor<double>::from_external(shape, owner, values, 4);
    std::stringstream external_stream;
    cereal::BinaryOutputArchive output(external_stream);
    require_throws<std::logic_error>([&output, &external]() { output(external); },
                                    "external serialization silently omitted its values");
    require(external_stream.str().empty(), "external serialization wrote a partial Tensor");
}

void check_invalid_and_empty_views()
{
    const std::shared_ptr<std::vector<double>> storage =
        std::make_shared<std::vector<double>>(4, 0.0);
    const std::shared_ptr<const void> owner = storage;
    double *values = storage->data();
    const RI::Shape_Vector shape = {2, 2};
    require_throws<std::invalid_argument>([&]() {
        RI::Tensor<double>::from_external(shape, owner, values, 3);
    }, "shape/count mismatch was accepted");
    require_throws<std::invalid_argument>([&]() {
        RI::Tensor<double>::from_external(shape, owner, nullptr, 4);
    }, "nonempty view accepted a null pointer");
    const std::shared_ptr<const void> no_owner;
    require_throws<std::invalid_argument>([&]() {
        RI::Tensor<double>::from_external(shape, no_owner, values, 4);
    }, "view accepted an unowned pointer");
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    const RI::Shape_Vector overflowing_shape = {maximum, 2};
    require_throws<std::overflow_error>([&]() {
        RI::Tensor<double>::from_external(overflowing_shape, owner, values, 4);
    }, "overflowing shape was accepted");
    const RI::Shape_Vector empty_shape = {0};
    const RI::Tensor<double> empty = RI::Tensor<double>::from_external(empty_shape, owner, nullptr, 0);
    const RI::Tensor<double> empty_copy = empty.copy();
    require(empty.size() == 0 && empty.ptr() == nullptr, "empty view is invalid");
    require(empty.norm(2) == 0 && empty.reshape({0, 1}).uses_external_storage(), "empty reshape/norm");
    require_throws<std::invalid_argument>([&]() {
        RI::Tensor<double>::from_external(shape, owner, values, 4).reshape({3});
    }, "invalid reshape accepted");
    require(empty_copy.size() == 0 && empty_copy.ptr() == nullptr, "empty copy is invalid");
}

} // namespace

int main()
{
    static_assert(std::is_same<decltype(std::declval<const RI::Tensor<double>&>().ptr()),
                               double*>::value, "preserve the existing shallow-const Tensor interface");
    try
    {
        check_aliases_and_lifetime();
        check_alias_mutation_and_owned_copy();
        check_computation();
        check_complex_and_reshape();
        check_serialization();
        check_invalid_and_empty_views();
        std::cout << "external Tensor storage checks passed\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
