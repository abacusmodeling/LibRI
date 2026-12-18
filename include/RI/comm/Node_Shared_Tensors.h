#ifndef RI_NODE_SHARED_TENSORS_H
#define RI_NODE_SHARED_TENSORS_H

#include "../global/MPI_Shared_Context.h"
#include "../global/Tensor.h"
#include "../global/Cereal_Types.h"
#include <cereal/archives/binary.hpp>
#include <algorithm>
#include <chrono>
#include <functional>
#include <limits>
#include <map>
#include <new>
#include <complex>
#include <type_traits>
#include <exception>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace RI
{
namespace Node_Shared
{

struct Statistics
{
    bool shared = false;
    std::size_t logical_bytes = 0;        // This rank's retained view payload.
    std::size_t node_union_bytes = 0;     // Before numerical screening, this node.
    std::size_t node_retained_bytes = 0;  // After screening, this node.
    std::size_t sent_bytes = 0;           // This rank's numerical MPI sends.
    std::size_t inter_node_sent_bytes = 0;
    std::size_t rank_delivery_bytes = 0;  // Global hypothetical private deliveries.
    std::size_t rank_inter_node_bytes = 0;
    std::size_t staging_bytes = 0;
    std::size_t filtered_blocks = 0;      // Evaluated once per node, not per rank.
    double metadata_seconds = 0;
    double allocation_seconds = 0;
    double transfer_filter_seconds = 0;
    double filter_seconds = 0;           // This rank's writer work.
    double publish_seconds = 0;
};

inline double seconds()
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double>(now).count();
}

template<typename T>
void broadcast_metadata(T& value, int root, MPI_Comm comm)
{
    std::string bytes;
    const int rank = MPI_Wrapper::mpi_get_rank(comm);
    if (rank == root)
    {
        std::ostringstream output(std::ios::binary);
        cereal::BinaryOutputArchive archive(output);
        archive(value);
        bytes = output.str();
    }
    unsigned long long count = bytes.size();
    const std::size_t count_bytes = sizeof(count);
    MPI_Wrapper::shared_broadcast(&count, count_bytes, root, comm);
    if (count > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Tensor metadata exceeds address space");
    const std::size_t size = static_cast<std::size_t>(count);
    bytes.resize(size);
    if (size != 0) MPI_Wrapper::shared_broadcast(&bytes[0], size, root, comm);
    if (rank != root)
    {
        std::istringstream input(bytes, std::ios::binary);
        cereal::BinaryInputArchive archive(input);
        archive(value);
    }
}

inline std::size_t checked_add(std::size_t left, std::size_t right)
{
    if (right > std::numeric_limits<std::size_t>::max() - left)
        throw std::overflow_error("Shared tensor size sum overflow");
    return left + right;
}

inline std::size_t checked_product(std::size_t left, std::size_t right)
{
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right)
        throw std::overflow_error("Shared tensor size product overflow");
    return left * right;
}

// All inputs already have periodic keys. Each provider contributes once to a
// destination node, including when several ranks on that node need the key.
// keep must be the same pure, read-only predicate on every rank.
template<typename TA, typename TAC, typename T>
std::map<TA, std::map<TAC, Tensor<T>>> communicate(
    MPI_Wrapper::Shared_Context& context,
    const std::map<TA, std::map<TAC, Tensor<T>>>& source,
    const std::set<std::pair<TA, TAC>>& wanted,
    const std::function<bool(const Tensor<T>&)>& keep,
    Statistics& stats)
{
    static_assert((std::is_same<T, float>::value || std::is_same<T, double>::value ||
                   std::is_same<T, std::complex<float>>::value ||
                   std::is_same<T, std::complex<double>>::value) &&
                  std::is_trivially_copyable<T>::value &&
                  std::is_trivially_destructible<T>::value, "Unsupported shared scalar type");
    using Key = std::pair<TA, TAC>;
    using Map = std::map<TA, std::map<TAC, Tensor<T>>>;
    struct Block
    {
        std::vector<std::size_t> shape;
        std::vector<int> providers;
        std::size_t count = 0;
    };
    const double start = seconds();
    stats = Statistics();
    stats.shared = context.has_sharing();
    const int rank = context.rank();
    const MPI_Comm world = context.world();
    if (world == MPI_COMM_NULL) throw std::logic_error("Shared context is closed");
    const MPI_Comm node = context.node();
    const int size = MPI_Wrapper::mpi_get_size(world);
    std::map<Key, std::vector<std::size_t>> local_shapes;
    for (const auto& row : source)
        for (const auto& item : row.second)
        {
            const auto& shape = item.second.shape;
            const Key key(row.first, item.first);
            local_shapes[key] = std::vector<std::size_t>(shape.begin(), shape.end());
        }
    std::map<Key, Block> directory;
    std::vector<std::set<Key>> requests(size);
    for (int provider = 0; provider < size; ++provider)
    {
        std::map<Key, std::vector<std::size_t>> shapes;
        if (provider == rank) shapes = local_shapes;
        broadcast_metadata(shapes, provider, world);
        for (const auto& item : shapes)
        {
            Block& block = directory[item.first];
            if (!block.providers.empty() && block.shape != item.second)
                throw std::invalid_argument("Contributions to a tensor have different shapes");
            block.shape = item.second;
            if (block.shape.size() > 4)
                throw std::invalid_argument("Shared Tensor has more than four dimensions");
            block.count = block.shape.empty() ? 0 : 1;
            for (const std::size_t extent : block.shape)
                block.count = checked_product(block.count, extent);
            block.providers.push_back(provider);
        }
        if (provider == rank) requests[provider] = wanted;
        broadcast_metadata(requests[provider], provider, world);
    }
    std::map<int, std::vector<int>> nodes;
    const auto& leaders = context.leaders();
    for (int target = 0; target < size; ++target) nodes[leaders[target]].push_back(target);
    const int my_node = leaders[rank];
    std::vector<std::size_t> capacity(context.local_size(), 0);
    std::size_t index = 0;
    for (const auto& entry : directory)
    {
        const std::size_t bytes = checked_product(entry.second.count, sizeof(T));
        bool needed_here = false;
        for (int target = 0; target < size; ++target)
        {
            if (!requests[target].count(entry.first)) continue;
            if (leaders[target] == my_node) needed_here = true;
            for (const int provider : entry.second.providers)
            {
                if (provider != target)
                    stats.rank_delivery_bytes = checked_add(stats.rank_delivery_bytes, bytes);
                if (leaders[provider] != leaders[target])
                    stats.rank_inter_node_bytes = checked_add(stats.rank_inter_node_bytes, bytes);
            }
        }
        if (needed_here)
        {
            const std::size_t writer = index % capacity.size();
            capacity[writer] = checked_add(capacity[writer], entry.second.count);
            stats.node_union_bytes = checked_add(stats.node_union_bytes, bytes);
        }
        ++index;
    }
    stats.metadata_seconds = seconds() - start;
    const double allocation_start = seconds();
    const std::size_t local_bytes = checked_product(capacity[context.local_rank()], sizeof(T));
    const std::size_t chunk_elements = 1024 * 1024 / sizeof(T);
    std::vector<T> staging;
    int failed = 0;
    try { staging.resize(chunk_elements); }
    catch (...) { failed = 1; }
    MPI_Wrapper::mpi_allreduce(failed, MPI_MAX, world);
    if (failed) throw std::bad_alloc();
    auto allocation = context.allocate(local_bytes, alignof(T));
    stats.allocation_seconds = seconds() - allocation_start;
    stats.staging_bytes = checked_product(staging.size(), sizeof(T));
    // Kept blocks compact in place. A rejected block is overwritten by the next
    // block, without allocating another complete output buffer.
    std::size_t cursor = 0;
    std::map<Key, std::size_t> offsets;
    const double transfer_start = seconds();
    index = 0;
    for (const auto& entry : directory)
    {
        const Block& block = entry.second;
        for (const auto& destination : nodes)
        {
            bool required = false;
            for (const int target : destination.second)
                required = required || requests[target].count(entry.first) != 0;
            if (!required) continue;
            const std::size_t writer_local = index % destination.second.size();
            const int writer = destination.second[writer_local];
            T* target = nullptr;
            if (rank == writer && block.count != 0)
            {
                auto* base = static_cast<unsigned char*>(allocation.segments[writer_local]);
                target = ::new (base + cursor * sizeof(T)) T[block.count];
            }
            for (std::size_t contribution = 0; contribution < block.providers.size(); ++contribution)
            {
                const int provider = block.providers[contribution];
                if (rank != provider && rank != writer) continue;
                const T* values = nullptr;
                if (rank == provider) values = source.at(entry.first.first).at(entry.first.second).ptr();
                for (std::size_t offset = 0; offset < block.count; offset += chunk_elements)
                {
                    const std::size_t remaining = block.count - offset;
                    const std::size_t count = std::min(chunk_elements, remaining);
                    const std::size_t bytes = checked_product(count, sizeof(T));
                    if (provider == writer)
                    {
                        if (contribution == 0) std::copy_n(values + offset, count, target + offset);
                        else for (std::size_t i = 0; i < count; ++i) target[offset + i] += values[offset + i];
                    }
                    else
                    {
                        const T* send = nullptr;
                        T* receive = nullptr;
                        if (rank == provider) send = values + offset;
                        if (rank == writer) receive = contribution == 0 ? target + offset : staging.data();
                        MPI_Wrapper::shared_transfer(send, receive, bytes, provider, writer, rank, world);
                        if (rank == provider)
                        {
                            stats.sent_bytes += bytes;
                            if (leaders[provider] != destination.first) stats.inter_node_sent_bytes += bytes;
                        }
                        if (rank == writer && contribution != 0)
                            for (std::size_t i = 0; i < count; ++i) target[offset + i] += staging[i];
                    }
                }
            }
            // Drain all scheduled transfers even after a writer's predicate throws.
            if (rank == writer && !failed)
            try
            {
                const Shape_Vector shape(block.shape);
                const Tensor<T> tensor = Tensor<T>::from_external(shape, allocation.owner, target, block.count);
                const double filter_start = seconds();
                const bool retained = keep(tensor);
                stats.filter_seconds += seconds() - filter_start;
                ++stats.filtered_blocks;
                if (retained)
                {
                    offsets[entry.first] = cursor;
                    cursor = checked_add(cursor, block.count);
                }
            }
            catch (...) { failed = 1; }
        }
        ++index;
    }
    MPI_Wrapper::mpi_allreduce(failed, MPI_MAX, world);
    if (failed)
    {
        allocation.owner.reset();
        context.release_unused();
        throw std::runtime_error("Shared tensor screening failed on a writer");
    }
    stats.transfer_filter_seconds = seconds() - transfer_start;
    const double publish_start = seconds();
    context.publish();
    Map result;
    for (int writer = 0; writer < context.local_size(); ++writer)
    {
        std::map<Key, std::size_t> writer_offsets;
        if (writer == context.local_rank()) writer_offsets = offsets;
        broadcast_metadata(writer_offsets, writer, node);
        for (const auto& entry : writer_offsets)
        {
            const Block& block = directory.at(entry.first);
            const std::size_t bytes = checked_product(block.count, sizeof(T));
            stats.node_retained_bytes += bytes;
            if (!wanted.count(entry.first)) continue;
            T* values = nullptr;
            if (block.count != 0)
            {
                auto* base = static_cast<unsigned char*>(allocation.segments[writer]);
                values = reinterpret_cast<T*>(base + entry.second * sizeof(T));
            }
            const Shape_Vector shape(block.shape);
            result[entry.first.first][entry.first.second] =
                Tensor<T>::from_external(shape, allocation.owner, values, block.count);
            stats.logical_bytes += bytes;
        }
    }
    stats.publish_seconds = seconds() - publish_start;
    return result;
}

}
}
#endif
