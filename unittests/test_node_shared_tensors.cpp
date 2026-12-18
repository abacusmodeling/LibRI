#include <RI/ri/LRI_Node_Shared.h>
#include <RI/ri/LRI_Cal_Aux.h>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>

namespace
{
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template<typename T>
void run_case(RI::MPI_Wrapper::Shared_Context& context, bool sparse)
{
    using Tensor = RI::Tensor<T>;
    using Map = std::map<int, std::map<int, Tensor>>;
    const int rank = context.rank();
    const int size = RI::MPI_Wrapper::mpi_get_size(context.world());
    Map source;
    const std::size_t large_count = 300001; // More than one transport chunk.
    if (!sparse || rank == 0)
    {
        source[0][0] = Tensor({large_count});
        std::fill_n(source[0][0].ptr(), large_count, T(0.6));
        source[1][rank] = Tensor({2, 3});
        std::fill_n(source[1][rank].ptr(), 6, T(rank + 2));
        source[2][0] = Tensor({7}); // Rejected, and its space must be reused.
        source[3][0] = Tensor({0});
    }
    std::set<std::pair<int, int>> wanted;
    if (!sparse || rank == 0)
    {
        wanted.emplace(0, 0);
        wanted.emplace(2, 0);
        wanted.emplace(3, 0);
    }
    const int neighbor = (rank + 1) % size;
    if (!sparse) wanted.emplace(1, neighbor);
    const double threshold = sparse || size == 1 ? 0.5 : 1.0;
    const std::function<bool(const Tensor&)> keep = [threshold](const Tensor& tensor)
    {
        if (tensor.size() == 0) return false;
        const double norm = tensor.norm(std::numeric_limits<double>::max());
        return norm > threshold;
    };
    RI::Node_Shared::Statistics stats;
    Map result = RI::Node_Shared::communicate(context, source, wanted, keep, stats);
    const bool wants_common = wanted.count(std::make_pair(0, 0)) != 0;
    require(result.count(0) == static_cast<std::size_t>(wants_common), "Wrong rank demand subset");
    if (wants_common)
    {
        const Tensor& tensor = result.at(0).at(0);
        const double factor = sparse ? 1 : size;
        const T expected = T(0.6 * factor);
        require(tensor.uses_external_storage(), "Shared result did not retain external view");
        for (std::size_t i = 0; i < large_count; ++i)
            require(std::abs(tensor.ptr()[i] - expected) < 1e-12, "Wrong accumulated value");
    }
    const bool neighbor_exists = !sparse;
    require(result.count(1) == static_cast<std::size_t>(neighbor_exists), "Disjoint demand failed");
    if (neighbor_exists)
        require(result.at(1).at(neighbor)(1, 2) == T(neighbor + 2), "Unique contribution changed");
    require(result.count(2) == 0 && result.count(3) == 0, "Screening retained an empty/zero block");
    require(stats.staging_bytes <= 1024 * 1024, "Unbounded receive staging");
    if (!sparse)
    {
        // Numerical agreement alone cannot prove that the views actually share
        // pages. Publish a write by one local rank and observe it in its peers.
        context.publish();
        if (context.local_rank() == 0) result.at(0).at(0)(0) = T(1234);
        context.publish();
        require(result.at(0).at(0)(0) == T(1234), "Ranks received private copies instead of a shared block");
        context.publish();
        if (context.local_rank() == 0) result.at(0).at(0)(0) = T(0.6 * size);
        context.publish();
    }
    const std::size_t logical_bytes = stats.logical_bytes;
    std::size_t total_logical = logical_bytes;
    RI::MPI_Wrapper::mpi_allreduce(total_logical, MPI_SUM, context.node());
    require(stats.node_retained_bytes <= total_logical, "Node union exceeds logical rank payloads");
    // One rank alone keeps an alias. An attempted collective close must fail on
    // every rank, without releasing any live shared address.
    Tensor alias;
    if (rank == 0 && wants_common) alias = result.at(0).at(0);
    result.clear();
    bool refused = false;
    try { context.close(); }
    catch (const std::logic_error&) { refused = true; }
    require(refused, "Context closed while another rank retained an alias");
    if (rank == 0) require(std::abs(alias(0) - T(sparse ? 0.6 : 0.6 * size)) < 1e-12,
                          "Alias invalidated before collective release");
    alias = Tensor();
    context.release_unused();
}
}

int main(int argc, char** argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    try
    {
        {
            RI::MPI_Wrapper::Shared_Context context(MPI_COMM_WORLD);
            {
                auto data = std::make_shared<std::vector<double>>(9, 2.);
                auto view = RI::Tensor<double>::from_external({2, 2, 2}, data, data->data() + 1, 8);
                for (bool mode : {false, true})
                    require(RI::LRI_Cal_Aux::tensor3_merge(view, mode).ptr() == view.ptr(),
                            "LRI flatten lost an external slice");
            }
            {
                using LRI = RI::LRI<int, int, 1, double>;
                LRI lri;
                lri.set_parallel(MPI_COMM_WORLD, {{0, {0.0}}}, {{{1.0}}}, {1},
                                 {RI::Label::ab_ab::a1b1_a2b2});
                std::map<int, std::map<LRI::TAC, RI::Tensor<double>>> input;
                input[0][{0, {1}}] = RI::Tensor<double>({1, 1});
                input[0][{0, {1}}](0, 0) = 1;
                auto stats = RI::set_tensors_map2_node_shared(
                    lri, context, input, {RI::Label::ab::a1b1}, 0.5, "default");
                require(stats.shared == context.has_sharing(), "Wrong LRI fallback");
                int found = 0;
                for (const auto& row : lri.data_pool.begin()->second.Ds_ab)
                {
                    const auto& value = row.second.at({0, {0}});
                    require(value(0, 0) == RI::MPI_Wrapper::mpi_get_size(context.world()), "LRI sum");
                    require(value.uses_external_storage() == stats.shared, "Wrong LRI storage");
                    ++found;
                }
                RI::MPI_Wrapper::mpi_allreduce(found, MPI_SUM, context.world());
                require(found > 0, "LRI lost all keys");
            }
            context.release_unused();
            {
                using Tensor = RI::Tensor<double>;
                std::map<int, std::map<int, Tensor>> input;
                input[0][0] = Tensor({1});
                input[1][0] = Tensor({300001});
                const std::function<bool(const Tensor&)> fail = [](const Tensor& t) {
                    if (t.size() == 1) throw std::domain_error("screening");
                    return true;
                };
                RI::Node_Shared::Statistics stats;
                bool caught = false;
                try { RI::Node_Shared::communicate(context, input, {{0, 0}, {1, 0}}, fail, stats); }
                catch (const std::runtime_error&) { caught = true; }
                require(caught, "Writer exception was not propagated");
            }
            run_case<double>(context, false);
            run_case<std::complex<double>>(context, false);
            run_case<double>(context, true);
            // No provider and no consumer on any node.
            const std::map<int, std::map<int, RI::Tensor<double>>> empty;
            const std::set<std::pair<int, int>> wanted;
            const std::function<bool(const RI::Tensor<double>&)> keep = [](const RI::Tensor<double>&) { return true; };
            RI::Node_Shared::Statistics stats;
            auto result = RI::Node_Shared::communicate(context, empty, wanted, keep, stats);
            require(result.empty() && stats.node_retained_bytes == 0, "Empty exchange failed");
            result.clear();
            context.close();
        }
        const int rank = RI::MPI_Wrapper::mpi_get_rank(MPI_COMM_WORLD);
        if (rank == 0) std::cout << "Node shared tensor tests passed\n";
        MPI_Finalize();
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
