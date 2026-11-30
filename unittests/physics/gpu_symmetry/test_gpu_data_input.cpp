#include <RI/global/Tensor.hpp>
#include <RI/ri/gpu/GPU_Data_Input.h>

#include <array>
#include <complex>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <valarray>
#include <vector>

namespace
{
using Pair = std::pair<int, std::array<int, 3>>;
template<typename T> using Input = RI::GPU_Data::Input<int, Pair, T>;

void require(const bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template<typename T>
void check_ownership_and_offsets(const T& multiplier)
{
    omp_set_num_threads(1);
    Input<T> input;
    std::weak_ptr<std::valarray<T>> owner;
    std::vector<T> expected;
    {
        RI::Tensor<T> first({2, 3});
        RI::Tensor<T> second({3});
        RI::Tensor<T> duplicate({2, 3});
        for (std::size_t i = 0; i < 6; ++i)
        {
            first.ptr()[i] = multiplier * static_cast<double>(i + 1);
            duplicate.ptr()[i] = multiplier * -7.0;
            expected.push_back(first.ptr()[i]);
        }
        for (std::size_t i = 0; i < 3; ++i)
        {
            second.ptr()[i] = multiplier * static_cast<double>(i + 11);
            expected.push_back(second.ptr()[i]);
        }
        const Pair key_first{1, {0, 0, 0}};
        const Pair key_second{1, {1, 0, 0}};
        input.insert(0, key_first, first);
        input.insert_data(first);
        input.insert(0, key_second, second);
        input.insert_data(second);
        input.insert(0, key_first, duplicate);
        input.insert_data(duplicate);
        owner = first.data;
        require(input.h_data[0].empty(), "Registration copied the payload");
    }
    require(!owner.expired(), "Pending input lost source ownership");
    input.prepare_host_data();
    require(owner.expired(), "Materialized input retained source ownership");
    require(input.h_data[0] == expected, "Deduplication or periodic-key packing differs");
    require(input.h_array.size() == 3, "Duplicate batch was discarded");
    require(input.h_array[0].pos == 0 && input.h_array[1].pos == 6
                && input.h_array[2].pos == 0, "Incorrect packed offsets");
    require(input.h_array[0].shape.size() == 2, "Original tensor shape was lost");
    const T* pointer = input.h_data[0].data();
    input.prepare_host_data();
    require(input.h_data[0] == expected && input.h_data[0].data() == pointer,
            "Repeated materialization changed the payload");

    RI::Tensor<T> appended({1});
    appended.ptr()[0] = multiplier * 21.0;
    const Pair key_appended{2, {0, 0, 0}};
    input.insert(0, key_appended, appended);
    input.insert_data(appended);
    input.prepare_host_data();
    expected.push_back(appended.ptr()[0]);
    require(input.h_data[0] == expected && input.h_array.back().pos == 9,
            "Appending after materialization changed existing offsets");
}

void check_empty_and_capacity()
{
    omp_set_num_threads(1);
    Input<double> input;
    input.prepare_host_data();
    require(input.h_data[0].empty() && input.h_array.empty(), "Empty input is not empty");
    const RI::Tensor<double> zero({0});
    const Pair key_zero{0, {0, 0, 0}};
    input.insert(0, key_zero, zero);
    input.insert_data(zero);
    input.prepare_host_data();
    require(input.h_data[0].empty() && input.h_array.size() == 1,
            "Zero-sized input was dereferenced or discarded");

    const std::size_t count = input.h_data[0].max_size() + 1;
    const RI::Shape_Vector shape{count};
    RI::Tensor<double> impossible({1});
    // Corrupt public shape metadata to check rejection before payload access.
    impossible.shape = shape;
    const Pair key_impossible{1, {0, 0, 0}};
    bool rejected = false;
    try
    {
        input.insert(0, key_impossible, impossible);
    }
    catch (const std::length_error&)
    {
        rejected = true;
    }
    require(rejected, "Impossible capacity was accepted");
}

template<typename T>
void check_parallel_roundtrip(const int threads, const T& multiplier, RI::GPU_Backend::Queue queue)
{
    omp_set_num_threads(threads);
    Input<T> input;
    RI::Tensor<T> shared({3});
    shared.ptr()[0] = multiplier * 7.0;
    shared.ptr()[1] = multiplier * 8.0;
    shared.ptr()[2] = multiplier * 9.0;
    #pragma omp parallel num_threads(threads)
    {
        const int thread = omp_get_thread_num();
        RI::Tensor<T> local({2});
        local.ptr()[0] = multiplier * static_cast<double>(thread + 1);
        local.ptr()[1] = multiplier * static_cast<double>(thread + 101);
        const Pair own_key{thread, {1, 0, 0}};
        const Pair shared_key{-1, {0, 0, 0}};
        for (int repeat = 0; repeat < 2; ++repeat)
        {
            #pragma omp critical(input_registration)
            {
                input.insert(thread, own_key, local);
            }
            input.insert_data(local);
        }
        #pragma omp critical(input_registration)
        {
            input.insert(-1, shared_key, shared);
        }
        input.insert_data(shared);
    }
    // Local tensor objects have gone out of scope before materialization.
    input.upload(queue);
    std::vector<T> expected;
    std::vector<std::size_t> begins;
    for (const std::vector<T>& data : input.h_data)
    {
        begins.push_back(expected.size());
        expected.insert(expected.end(), data.begin(), data.end());
    }
    const std::size_t expected_size = 2 * threads + 3;
    require(expected.size() == expected_size, "Cross-thread keys were not deduplicated");
    const std::size_t expected_batches = 3 * threads;
    require(input.h_array.size() == expected_batches, "Parallel batch count differs");
    for (int thread = 0; thread < threads; ++thread)
    {
        const Pair own_key{thread, {1, 0, 0}};
        const RI::GPU_Data::Pack& pack = input.ptrList.at(thread).at(own_key);
        const std::vector<T>& data = input.h_data.at(pack.thread_num);
        require(data.at(pack.pos) == multiplier * static_cast<double>(thread + 1)
                    && data.at(pack.pos + 1) == multiplier * static_cast<double>(thread + 101),
                "Per-thread payload values or offsets differ");
    }
    const Pair shared_key{-1, {0, 0, 0}};
    const RI::GPU_Data::Pack& shared_pack = input.ptrList.at(-1).at(shared_key);
    for (std::size_t i = 0; i < 3; ++i)
        require(input.h_data.at(shared_pack.thread_num).at(shared_pack.pos + i) == shared.ptr()[i],
                "Shared payload values differ");

    std::vector<T> actual(expected.size());
    const std::size_t count = expected.size();
    RI::GPU_Backend::download(count, input.d_data, actual.data(), queue);
    std::vector<T*> pointers(input.h_array.size());
    const std::size_t pointer_count = pointers.size();
    RI::GPU_Backend::download(pointer_count, input.d_array, pointers.data(), queue);
    RI::GPU_Backend::sync(queue);
    require(actual == expected, "GPU payload roundtrip differs");
    for (std::size_t i = 0; i < input.h_array.size(); ++i)
    {
        const RI::GPU_Data::Pack& pack = input.h_array[i];
        const T* expected_pointer = input.d_data + begins.at(pack.thread_num) + pack.pos;
        require(pointers[i] == expected_pointer, "GPU batch pointer differs");
    }
}
}

int main()
{
    RI::GPU_Backend::Queue queue = nullptr;
    try
    {
        omp_set_dynamic(0);
        const std::complex<double> phase(1.0, 0.5);
        check_ownership_and_offsets(1.0);
        check_ownership_and_offsets(phase);
        check_empty_and_capacity();
        ddla::DDLA_CHECK(ddla::ddlaInit(queue, ddla::DdlaBackend::GPU));
        for (const int threads : {1, 2, 4})
        {
            check_parallel_roundtrip(threads, 1.0, queue);
            check_parallel_roundtrip(threads, phase, queue);
        }
        ddla::DDLA_CHECK(ddla::ddlaDestroy(queue));
        queue = nullptr;
        std::cout << "GPU input checks passed: ownership, offsets, capacity, empty input, "
                     "real/complex GPU roundtrips with 1/2/4 threads\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        if (queue != nullptr)
            ddla::ddlaDestroy(queue);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
