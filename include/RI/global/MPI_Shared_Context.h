#ifndef RI_MPI_SHARED_CONTEXT_H
#define RI_MPI_SHARED_CONTEXT_H

#include "MPI_Wrapper-func.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace RI
{
namespace MPI_Wrapper
{

inline void shared_check(int error)
{
    if (error != MPI_SUCCESS)
        throw std::runtime_error("MPI operation in shared tensor transport failed");
}

inline void shared_broadcast(void* data, std::size_t bytes, int root, MPI_Comm comm)
{
    char* cursor = static_cast<char*>(data);
    while (bytes != 0)
    {
        const std::size_t part = std::min(bytes, static_cast<std::size_t>(INT_MAX));
        const int count = static_cast<int>(part);
        shared_check(MPI_Bcast(cursor, count, MPI_BYTE, root, comm));
        cursor += part;
        bytes -= part;
    }
}

// Called by the source and receiver only, with identical chunk boundaries.
inline void shared_transfer(const void* source, void* target, std::size_t bytes,
                            int provider, int receiver, int rank, MPI_Comm comm)
{
    if (bytes > static_cast<std::size_t>(INT_MAX))
        throw std::overflow_error("Shared tensor transfer chunk exceeds MPI count");
    const int count = static_cast<int>(bytes);
    if (rank == provider)
        shared_check(MPI_Send(source, count, MPI_BYTE, receiver, 0, comm));
    else if (rank == receiver)
        shared_check(MPI_Recv(target, count, MPI_BYTE, provider, 0, comm, MPI_STATUS_IGNORE));
}

// The context, not a Tensor's process-local reference count, owns collective MPI
// resources. All ranks must call allocate/release_unused/close in the same order.
// Destroy all views (including LRI copies) before closing, and close before Finalize.
class Shared_Context
{
public:
    struct Allocation
    {
        std::shared_ptr<const void> owner;
        std::vector<void*> segments;
    };

    explicit Shared_Context(MPI_Comm parent)
    {
        shared_check(MPI_Comm_dup(parent, &world_));
        rank_ = mpi_get_rank(world_);
        shared_check(MPI_Comm_split_type(world_, MPI_COMM_TYPE_SHARED, rank_, MPI_INFO_NULL, &node_));
        local_rank_ = mpi_get_rank(node_);
        local_size_ = mpi_get_size(node_);
        int leader = rank_;
        mpi_allreduce(leader, MPI_MIN, node_);
        const int size = mpi_get_size(world_);
        leaders_.resize(size);
        shared_check(MPI_Allgather(&leader, 1, MPI_INT, leaders_.data(), 1, MPI_INT, world_));
        max_local_size_ = local_size_;
        mpi_allreduce(max_local_size_, MPI_MAX, world_);
    }

    Shared_Context(const Shared_Context&) = delete;
    Shared_Context& operator=(const Shared_Context&) = delete;

    ~Shared_Context()
    {
        if (world_ == MPI_COMM_NULL) return;
        try { close(); }
        catch (const std::exception& error)
        {
            std::fprintf(stderr, "Shared_Context lifetime error: %s\n", error.what());
            std::terminate();
        }
    }

    MPI_Comm world() const { return world_; }
    MPI_Comm node() const { return node_; }
    int rank() const { return rank_; }
    int local_rank() const { return local_rank_; }
    int local_size() const { return local_size_; }
    bool has_sharing() const { return max_local_size_ > 1; }
    const std::vector<int>& leaders() const { return leaders_; }

    void require_congruent(MPI_Comm other) const
    {
        int relation = MPI_UNEQUAL;
        shared_check(MPI_Comm_compare(world_, other, &relation));
        if (relation != MPI_IDENT && relation != MPI_CONGRUENT)
            throw std::invalid_argument("Shared context and LRI must use the same ordered ranks");
    }

    Allocation allocate(std::size_t local_bytes)
    {
        const std::size_t maximum = static_cast<std::size_t>(std::numeric_limits<MPI_Aint>::max());
        int invalid = local_bytes > maximum;
        mpi_allreduce(invalid, MPI_MAX, world_);
        if (invalid) throw std::overflow_error("Shared tensor allocation exceeds MPI_Aint");
        windows_.emplace_back(new Window);
        Window& window = *windows_.back();
        const MPI_Aint bytes = static_cast<MPI_Aint>(local_bytes);
        void* base = nullptr;
        shared_check(MPI_Win_allocate_shared(bytes, 1, MPI_INFO_NULL, node_, &base, &window.handle));
        shared_check(MPI_Win_lock_all(0, window.handle));
        Allocation result;
        result.owner = window.token;
        result.segments.resize(local_size_);
        for (int rank = 0; rank < local_size_; ++rank)
        {
            MPI_Aint size = 0;
            int displacement = 0;
            shared_check(MPI_Win_shared_query(window.handle, rank, &size, &displacement,
                                            &result.segments[rank]));
        }
        return result;
    }

    void publish()
    {
        Window& window = *windows_.back();
        shared_check(MPI_Win_sync(window.handle));
        shared_check(MPI_Barrier(node_));
        shared_check(MPI_Win_sync(window.handle));
    }

    void release_unused()
    {
        check_active();
        for (auto iter = windows_.begin(); iter != windows_.end();)
        {
            int busy = (*iter)->token.use_count() > 1;
            mpi_allreduce(busy, MPI_MAX, world_);
            if (busy) { ++iter; continue; }
            shared_check(MPI_Win_unlock_all((*iter)->handle));
            shared_check(MPI_Win_free(&(*iter)->handle));
            iter = windows_.erase(iter);
        }
    }

    void close()
    {
        if (world_ == MPI_COMM_NULL) return;
        release_unused();
        if (!windows_.empty())
            throw std::logic_error("Destroy all shared Tensor views before closing their context");
        shared_check(MPI_Comm_free(&node_));
        shared_check(MPI_Comm_free(&world_));
    }

private:
    struct Window
    {
        MPI_Win handle = MPI_WIN_NULL;
        std::shared_ptr<int> token = std::make_shared<int>(0);
    };

    void check_active() const
    {
        int finalized = 0;
        shared_check(MPI_Finalized(&finalized));
        if (finalized) throw std::logic_error("Shared_Context outlived MPI_Finalize");
    }

    MPI_Comm world_ = MPI_COMM_NULL;
    MPI_Comm node_ = MPI_COMM_NULL;
    int rank_ = 0;
    int local_rank_ = 0;
    int local_size_ = 0;
    int max_local_size_ = 0;
    std::vector<int> leaders_;
    std::vector<std::unique_ptr<Window>> windows_;
};

}
}
#endif
