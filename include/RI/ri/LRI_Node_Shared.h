#ifndef RI_LRI_NODE_SHARED_H
#define RI_LRI_NODE_SHARED_H

#include "../comm/Node_Shared_Tensors.h"
#include "LRI/LRI.h"
#include "Label_Tools.h"
#include <array>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace RI
{

// Explicit opt-in. The caller owns the collective context and must keep it alive
// until all LRI packs/copies/views using it have been erased. Existing setters and
// parallel policies keep their behavior; only scalar markers use their transport.
template<typename TA, typename Tcell, std::size_t Ndim, typename T>
Node_Shared::Statistics set_tensors_map2_node_shared(
    LRI<TA, Tcell, Ndim, T>& lri,
    MPI_Wrapper::Shared_Context& context,
    const std::map<TA, std::map<std::pair<TA, std::array<Tcell, Ndim>>, Tensor<T>>>& source,
    const std::vector<Label::ab>& labels,
    double threshold,
    const std::string& name)
{
    context.require_congruent(lri.mpi_comm);
    Node_Shared::Statistics stats;
    if (!context.has_sharing())
    {
        const std::map<std::string, double> options{{"threshold_filter", threshold}};
        lri.set_tensors_map2(source, labels, options, name);
        const auto key = name == "default" ? Label_Tools::get_name(labels) : name;
        for (const auto& row : lri.data_pool.at(key).Ds_ab)
            for (const auto& entry : row.second) stats.logical_bytes += entry.second.size() * sizeof(T);
        stats.node_retained_bytes = stats.logical_bytes;
        return stats;
    }
    using TAC = std::pair<TA, std::array<Tcell, Ndim>>;
    using Map = std::map<TA, std::map<TAC, Tensor<T>>>;
    const double start = Node_Shared::seconds();
    const Map periodic = RI_Tools::cal_period<TA, std::array<Tcell, Ndim>, T, std::map>(source, lri.period);
    Map markers;
    const Tensor<T> marker({1});
    for (const auto& row : periodic)
        for (const auto& entry : row.second) markers[row.first][entry.first] = marker;
    const Map required = lri.parallel->comm_tensors_map2(labels, std::move(markers));
    std::set<std::pair<TA, TAC>> wanted;
    for (const auto& row : required)
        for (const auto& entry : row.second) wanted.emplace(row.first, entry.first);
    const double marker_seconds = Node_Shared::seconds() - start;
    const std::function<bool(const Tensor<T>&)> keep = [&lri, &labels, threshold](const Tensor<T>& tensor)
    {
        for (const auto label : labels)
            if (lri.filter_funcs.at(label)(tensor, threshold)) return true;
        return false;
    };
    Map shared = Node_Shared::communicate(context, periodic, wanted, keep, stats);
    stats.metadata_seconds += marker_seconds;
    const std::map<std::string, double> install{{"flag_period", 0}, {"flag_comm", 0}, {"flag_filter", 0}};
    lri.set_tensors_map2(shared, labels, install, name);
    return stats;
}

}
#endif
