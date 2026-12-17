#ifndef RI_GPU_LR_BATCH_PLAN_H
#define RI_GPU_LR_BATCH_PLAN_H

#ifdef __GPU_RI

#include "../Data_Pack.h"
#include "../Label_Tools.h"
#include "../LRI_Cal_Aux.h"
#include "GPU_Data_Input.h"
#include "GPU_Data_Mul.h"
#include "GPU_Data_Tmp.h"
#include "GPU_Data_Output.h"
#include "Dim.h"
#include "../../parallel/Parallel_LRI.h"
#include <algorithm>
#include <initializer_list>
#include <stdexcept>

namespace RI
{

// Symbolic layout of the two GEMM stages for one LR contraction label.
// The plan owns immutable host layouts and device dimensions; calls borrow layouts
// and bind offsets to current C, V, D allocations without copying the batch graph.
template<typename TA, typename TAC, typename Tdata, template<class...> class Map = std::map>
struct Gpu_LR_Case_Plan
{
    using Input = GPU_Data::Input<TA, TAC, Tdata>;
    using Mul = GPU_Data::Mul<TA, TAC, Tdata>;
    using Tmp = GPU_Data::Tmp<TA, TAC, Tdata>;
    using Output = GPU_Data::Output<TA, TAC, Tdata>;
    using Matrix_Map = Map<TA, Map<TAC, Tensor<Tdata>>>;
    using Pack_Map = std::map<TA, std::map<TAC, GPU_Data::Pack>>;

    struct Stage
    {
        bool ready = false;
        std::vector<typename Input::Layout> inputs;
        Pack_Map mul_map;
        std::vector<std::size_t> mul_first_offsets;
        std::vector<std::size_t> mul_second_offsets;
        std::size_t mul_size = 0;
        std::vector<std::size_t> tmp_array;
        std::size_t tmp_size = 0;
        Pack_Map output_map;
        std::vector<std::size_t> output_offsets;
        std::size_t output_size = 0;
        Dim_mnk::Layout dimensions0, dimensions1;
    } first, second;

    static void save_inputs(Stage &stage, std::initializer_list<Input*> inputs)
    {
        stage.inputs.clear();
        stage.inputs.reserve(inputs.size());
        for(Input *input : inputs)
        {
            stage.inputs.push_back(input->take_layout());
            input->bind_layout(stage.inputs.back());
        }
    }

    static void load_inputs(const Stage &stage,
                            std::initializer_list<Input*> inputs,
                            std::initializer_list<const Matrix_Map*> sources)
    {
        if(inputs.size() != stage.inputs.size() || sources.size() != inputs.size())
            throw std::logic_error("GPU LR batch plan input count changed");
        typename std::initializer_list<const Matrix_Map*>::const_iterator source = sources.begin();
        std::size_t i = 0;
        for(Input *input : inputs)
        {
            input->load_layout(stage.inputs[i], **source);
            ++source;
            ++i;
        }
    }

    static void save_dims(Stage &stage, Dim_mnk &dim0, Dim_mnk *dim1)
    {
        stage.dimensions0 = dim0.save_layout();
        if(dim1) stage.dimensions1 = dim1->save_layout();
    }

    static void load_dims(const Stage &stage, Dim_mnk &dim0, Dim_mnk *dim1)
    {
        dim0.load_layout(stage.dimensions0);
        if(dim1) dim1->load_layout(stage.dimensions1);
    }

    void save_first(std::initializer_list<Input*> inputs, Mul &mul,
                    Tmp *tmp, Dim_mnk &dim0, Dim_mnk *dim1)
    {
        mul.prepare_first(); if(tmp) tmp->prepare_layout();
        save_inputs(first, inputs);
        first.mul_map = std::move(mul.ptrList);
        first.mul_first_offsets = std::move(mul.first_batch_offsets);
        mul.bind_first(first.mul_map, first.mul_first_offsets);
        first.mul_size = mul.totalSize;
        if(tmp)
        {
            first.tmp_array = std::move(tmp->h_array);
            tmp->bind_layout(first.tmp_array);
            first.tmp_size = tmp->totalSize;
        }
        save_dims(first, dim0, dim1);
        first.ready = true;
    }

    void load_first(std::initializer_list<Input*> inputs,
                    std::initializer_list<const Matrix_Map*> sources,
                    Mul &mul, Tmp *tmp, Dim_mnk &dim0, Dim_mnk *dim1) const
    {
        load_inputs(first, inputs, sources);
        mul.bind_first(first.mul_map, first.mul_first_offsets);
        mul.totalSize = first.mul_size;
        if(tmp)
        {
            tmp->bind_layout(first.tmp_array);
            tmp->totalSize = first.tmp_size;
        }
        load_dims(first, dim0, dim1);
    }

    void save_second(std::initializer_list<Input*> inputs, Mul &mul,
                     Tmp *tmp, Output &output,
                     Dim_mnk &dim0, Dim_mnk *dim1)
    {
        mul.prepare_second(); output.prepare_layout(); if(tmp) tmp->prepare_layout();
        save_inputs(second, inputs);
        second.mul_second_offsets = std::move(mul.second_batch_offsets);
        mul.bind_second(second.mul_second_offsets);
        if(tmp)
        {
            second.tmp_array = std::move(tmp->h_array);
            tmp->bind_layout(second.tmp_array);
            second.tmp_size = tmp->totalSize;
        }
        second.output_map = std::move(output.ptrList);
        second.output_offsets = std::move(output.batch_offsets);
        output.bind_layout(second.output_map, second.output_offsets);
        second.output_size = output.totalSize;
        save_dims(second, dim0, dim1);
        second.ready = true;
    }

    void load_second(std::initializer_list<Input*> inputs,
                     std::initializer_list<const Matrix_Map*> sources,
                     Mul &mul, Tmp *tmp, Output &output,
                     Dim_mnk &dim0, Dim_mnk *dim1) const
    {
        load_inputs(second, inputs, sources);
        mul.bind_second(second.mul_second_offsets);
        if(tmp)
        {
            tmp->bind_layout(second.tmp_array);
            tmp->totalSize = second.tmp_size;
        }
        output.bind_layout(second.output_map, second.output_offsets);
        output.totalSize = second.output_size;
        load_dims(second, dim0, dim1);
    }
};

// Periodic LRI uses (atom, cell) columns. Gamma columns are atoms, with no cell.
template<typename TA, typename TC, typename Tdata, typename TAC = std::pair<TA, TC>,
         template<class...> class Map = std::map>
struct Gpu_LR_Plan_Cache
{
    using Data_Pool = std::map<std::string, Data_Pack<TA, TAC, Tdata, Map>>;
    using List_Map = std::unordered_map<Label::Aab_Aab, List_A<TA, TAC>>;
    using Shape_Map = std::map<TA, std::map<TAC, Shape_Vector>>;
    using Name_Map = std::unordered_map<Label::ab, std::string>;

    // Keep allocation-context lifetime independent of rank-local shape/key changes.
    // Clearing a batch graph must not conditionally destroy an MPI/GPU context.
    std::shared_ptr<GPU_Backend::Context> dimension_context;
    MPI_Comm dimension_communicator = MPI_COMM_NULL;
    MPI_Comm communicator = MPI_COMM_NULL;
    TC period{};
    int threads = 0;
    Name_Map data_names;
    List_Map lists;
    std::map<std::string, Shape_Map> shapes;
    std::map<Label::ab_ab, Gpu_LR_Case_Plan<TA, TAC, Tdata, Map>> cases;

    static bool same_shape(const Shape_Vector &a, const Shape_Vector &b)
    {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
    }

    // EXX binds all four density roles to the same spin. Only their source
    // changes on a spin switch; load_inputs reads values from the current pack.
    bool can_rebind_spin(const Name_Map &names) const
    {
        const Name_Map::const_iterator first = data_names.find(Label::ab::a1b1);
        if(first == data_names.end() || names.size() != data_names.size()) return false;
        const std::string &from = first->second;
        if(from != "Ds_0" && from != "Ds_1") return false;
        const std::string to = from == "Ds_0" ? "Ds_1" : "Ds_0";
        int roles = 0;
        for(const Name_Map::value_type &entry : data_names)
        {
            const Name_Map::const_iterator current = names.find(entry.first);
            if(current == names.end()) return false;
            if(entry.first == Label::ab::a1b1 || entry.first == Label::ab::a1b2 ||
               entry.first == Label::ab::a2b1 || entry.first == Label::ab::a2b2)
            {
                if(entry.second != from || current->second != to) return false;
                ++roles;
            }
            else if(entry.second != current->second) return false;
        }
        if(roles != 4 || !shapes.count(from) || !shapes.count(to)) return false;

        // Compare the saved channels. matches() still checks both against the live pool.
        const Shape_Map &left = shapes.at(from);
        const Shape_Map &right = shapes.at(to);
        if(left.size() != right.size()) return false;
        typename Shape_Map::const_iterator other = right.begin();
        for(const typename Shape_Map::value_type &row : left)
        {
            if(row.first != other->first || row.second.size() != other->second.size()) return false;
            typename Shape_Map::mapped_type::const_iterator block = other->second.begin();
            for(const typename Shape_Map::mapped_type::value_type &item : row.second)
            {
                if(item.first != block->first || !same_shape(item.second, block->second)) return false;
                ++block;
            }
            ++other;
        }
        return true;
    }

    // Reject reuse when screening, geometry distribution, or block shapes change.
    bool matches(const TC &current_period, int current_threads,
                 const Name_Map &current_names, const List_Map &current_lists,
                 const Data_Pool &pool, bool allow_spin_rebind = false) const
    {
        if(period != current_period || threads != current_threads ||
           lists.size() != current_lists.size() || shapes.size() != pool.size()) return false;
        if(data_names != current_names && !(allow_spin_rebind && can_rebind_spin(current_names)))
            return false;
        for(const auto &entry : current_lists)
        {
            const auto old = lists.find(entry.first);
            if(old == lists.end()) return false;
            const List_A<TA,TAC> &a = old->second;
            const List_A<TA,TAC> &b = entry.second;
            if(a.a01 != b.a01 || a.a2 != b.a2 || a.b01 != b.b01 || a.b2 != b.b2)
                return false;
        }
        for(const auto &named : pool)
        {
            const auto old_name = shapes.find(named.first);
            if(old_name == shapes.end()) return false;
            const Shape_Map &old_map = old_name->second;
            const auto &current_map = named.second.Ds_ab;
            if(old_map.size() != current_map.size()) return false;
            for(const auto &row : current_map)
            {
                const auto old_row = old_map.find(row.first);
                if(old_row == old_map.end() || old_row->second.size() != row.second.size())
                    return false;
                for(const auto &block : row.second)
                {
                    const auto old_block = old_row->second.find(block.first);
                    if(old_block == old_row->second.end() ||
                       !same_shape(old_block->second, block.second.shape)) return false;
                }
            }
        }
        return true;
    }

    void capture(const TC &current_period, int current_threads,
                 const Name_Map &current_names,
                 const List_Map &current_lists, const Data_Pool &pool)
    {
        period = current_period;
        threads = current_threads;
        data_names = current_names;
        lists = current_lists;
        shapes.clear();
        cases.clear();
        for(const auto &named : pool)
        {
            Shape_Map &named_shapes = shapes[named.first];
            for(const auto &row : named.second.Ds_ab)
            {
                auto &row_shapes = named_shapes[row.first]; // Empty rows also participate in matches().
                for(const auto &block : row.second)
                    row_shapes[block.first] = block.second.shape;
            }
        }
    }
};

}

#endif
#endif
