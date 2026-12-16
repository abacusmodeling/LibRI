#ifndef RI_GPU_RESIDENT_BLOCKS_H
#define RI_GPU_RESIDENT_BLOCKS_H

#ifdef __GPU_RI

#include "../../global/gpu/GPU_Backend.h"
#include "../../global/Tensor.h"

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace RI
{
namespace GPU_Data
{

// Owns geometry-fixed input blocks on one GPU. The caller invalidates a name
// whenever its C/V tensors are replaced; D tensors are never registered here.
template<typename TA, typename TAC, typename Tdata_CPU>
class Resident_Blocks
{
  public:
    using Tdata_GPU = GPU_Backend::Type_to_GPU<Tdata_CPU>;
    using Matrix_Map = std::map<TA, std::map<TAC, Tensor<Tdata_CPU>>>;
    using Block_Map = std::map<TA, std::map<TAC, Tdata_GPU*>>;

    explicit Resident_Blocks(const MPI_Comm &communicator)
        : Resident_Blocks(communicator, 0) {}

    Resident_Blocks(const MPI_Comm &communicator, std::size_t requested_bytes)
        : Resident_Blocks(std::make_shared<GPU_Backend::Context>(communicator), requested_bytes) {}

    // Detach tensor values into an empty cache, retaining the established MPI/GPU context.
    Resident_Blocks(const Resident_Blocks &other)
        : Resident_Blocks(other.context, other.requested_budget_bytes) {}

  private:
    explicit Resident_Blocks(const std::shared_ptr<GPU_Backend::Context> &context_in,
                             std::size_t requested_bytes)
        : context(context_in), requested_budget_bytes(requested_bytes), budget_bytes(requested_bytes)
    {
        // Explicit budgets bypass the automatic fraction/cap; allocation remains demand-driven.
        if(requested_bytes) return;
#ifdef __DDLA_RI
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if(ddla::ddlaMemGetInfo(this->context->queue(), &free_bytes, &total_bytes) == ddla::ddlaStatus_t::DDLA_STATUS_SUCCESS)
        {
            const std::size_t cap = std::size_t(4) * 1024 * 1024 * 1024;
            this->budget_bytes = std::min(free_bytes / 3, cap);
        }
#endif
    }

  public:
    GPU_Backend::Queue& queue() { return this->context->queue(); }
    // Layout buffers may outlive a contraction call and retain their allocator context.
    const std::shared_ptr<GPU_Backend::Context>& context_owner() const { return context; }


    // If caches hits, return the key-address table;
    // else, allocate device memory, build the table and upload the data.
    // Return null when the budget cannot hold the whole named tensor pack.
    // Cached pointers remain valid until invalidate() or destruction.
    template<class TensorMap>
    const Block_Map* ensure(const std::string &name, int variant, const TensorMap &source)
    {
        const Key key(name, variant);
        const auto found = this->packs.find(key);
        if(found != this->packs.end()) return &found->second->blocks;

        std::size_t count = 0;
        for(const auto &row : source)
            for(const auto &block : row.second)
                count += block.second.shape.get_shape_all();
        const std::size_t bytes = count * sizeof(Tdata_GPU);
        if(bytes > this->budget_bytes - this->used_bytes) return nullptr;

        std::unique_ptr<Pack> pack(new Pack(this->context->queue()));
        pack->bytes = bytes;
        std::vector<Tdata_GPU> host(count);
        GPU_Backend::allocate(&pack->data, count, this->context->queue());
        std::size_t offset = 0;
        for(const auto &row : source)
        {
            for(const auto &block : row.second)
            {
                const Tensor<Tdata_CPU> &tensor = block.second;
                const std::size_t block_size = tensor.shape.get_shape_all();
                pack->blocks[row.first][block.first] = block_size ? pack->data + offset : nullptr;
                if(block_size) copy_tensor(host.data() + offset, tensor, Same_data_layout());
                offset += block_size;
            }
        }
        GPU_Backend::upload(count, host.data(), pack->data, this->context->queue());
        GPU_Backend::sync(this->context->queue());
        this->used_bytes += bytes;
        const Block_Map *blocks = &pack->blocks;
        this->packs.emplace(key, std::move(pack));
        return blocks;
    }

    void invalidate(const std::string &name)
    {
        for(auto it = this->packs.begin(); it != this->packs.end();)
        {
            if(it->first.first == name)
            {
                this->used_bytes -= it->second->bytes;
                it = this->packs.erase(it);
            }
            else ++it;
        }
    }

  private:
    using Key = std::pair<std::string, int>;
    using Same_data_layout = std::integral_constant<bool,
        sizeof(Tdata_CPU) == sizeof(Tdata_GPU) && alignof(Tdata_CPU) == alignof(Tdata_GPU)>;

    struct Pack
    {
        explicit Pack(GPU_Backend::Queue queue_in) : queue(queue_in) {}
        GPU_Backend::Queue queue;
        Tdata_GPU *data = nullptr;
        Block_Map blocks;
        std::size_t bytes = 0;
        ~Pack() { GPU_Backend::free(data, queue); }
    };

    static void copy_tensor(Tdata_GPU *dest, const Tensor<Tdata_CPU> &tensor, std::true_type)
    {
        std::copy(tensor.ptr(), tensor.ptr() + tensor.shape.get_shape_all(), dest);
    }

    static void copy_tensor(Tdata_GPU *dest, const Tensor<Tdata_CPU> &tensor, std::false_type)
    {
        const Tdata_CPU *source = tensor.ptr();
        for(std::size_t i = 0; i < tensor.shape.get_shape_all(); ++i)
            dest[i] = GPU_Backend::data_to_GPU(source[i]);
    }

    std::shared_ptr<GPU_Backend::Context> context;
    std::map<Key, std::unique_ptr<Pack>> packs;
    std::size_t requested_budget_bytes = 0;
    std::size_t budget_bytes = 0;
    std::size_t used_bytes = 0;
};

}
}

#endif
#endif
