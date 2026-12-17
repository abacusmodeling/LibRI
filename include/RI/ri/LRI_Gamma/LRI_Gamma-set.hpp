// ===================
//  Author: Peize Lin
//  date: 2022.06.02
// ===================

#pragma once

#include "LRI_Gamma.h"
#include "../RI_Tools.h"
#include "../Label_Tools.h"
#include "../../global/Map_Operator.h"
#include "../../global/MPI_Wrapper-func.h"
#include <iterator>

namespace RI
{

template<typename TA, typename Tdata, template<class...> class Map>
void LRI_Gamma<TA,Tdata,Map>::set_parallel(
	const MPI_Comm &mpi_comm_in,
	const std::vector<TA> &atoms,
	const std::vector<Label::ab_ab> &labels_all)
{
	#ifdef __GPU_RI
	gpu_loop3.reset();
	#endif
	this->mpi_comm = mpi_comm_in;
	this->parallel->set_parallel(
		this->mpi_comm, atoms,
		Label_Tools::to_Aab_Aab_set(labels_all));
}

template<typename TA, typename Tdata, template<class...> class Map>
void LRI_Gamma<TA,Tdata,Map>::set_tensors_map2(
	const Map<TA, Map<TAC, Tensor<Tdata>>> &Ds_local,
	const std::vector<Label::ab> &label_list,
	const std::map<std::string, double> &para_in,
	const std::string &save_name_in)
{
	const std::map<std::string, double> para_default = {
		{"flag_comm",        (MPI_Wrapper::mpi_get_size(this->mpi_comm)>1)
		                     ? true : false},
		{"flag_filter",      true},
		{"threshold_filter", 0.0}};
	const std::map<std::string, double> para = Map_Operator::cover(para_default, para_in);

	Map<TA, Map<TAC, Tensor<Tdata>>> Ds_new =
		para.at("flag_comm")
		? this->parallel->comm_tensors_map2(label_list, Ds_local)
		: Ds_local;

	// Gamma keys already have the sole cell index. Explicit periodic folding,
	// like RI_Tools::cal_period, also skips rows containing no atom pairs.
	if(para_in.count("flag_period") && para_in.at("flag_period"))
	{
		for(auto row = Ds_new.begin(); row != Ds_new.end(); )
			if(row->second.empty()) row = Ds_new.erase(row);
			else ++row;
	}

	if(para.at("flag_filter"))
	{
		std::vector<RI_Tools::T_filter_func<Tdata>> filter_func_list;
		for(const Label::ab &label : label_list)
			filter_func_list.push_back(this->filter_funcs.at(label));
		Ds_new = RI_Tools::filter<TA, TAC, Tdata, Map>(std::move(Ds_new), filter_func_list, para.at("threshold_filter"));
	}

	const std::string save_name =
		save_name_in!="default"
		? save_name_in
		: Label_Tools::get_name(label_list);
	#ifdef __GPU_RI
	gpu_loop3.invalidate(save_name);
	#endif
	for(const Label::ab &label : label_list)
		this->data_ab_name[label] = save_name;

	this->data_pool[save_name].Ds_ab = std::move(Ds_new);

	this->data_pool[save_name].index_Ds_ab = RI_Tools::get_index<TA,Tensor<Tdata>,Map>(this->data_pool[save_name].Ds_ab);
}

template<typename TA, typename Tdata, template<class...> class Map>
void LRI_Gamma<TA,Tdata,Map>::free_tensors_map2(
	const std::string &save_name)
{
	#ifdef __GPU_RI
	gpu_loop3.invalidate(save_name);
	#endif
	this->data_pool.erase(save_name);
}

}