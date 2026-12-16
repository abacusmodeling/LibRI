// ===================
//  Author: Peize Lin
//  date: 2022.06.02
// ===================

#pragma once

#include "LRI.h"
#include "../RI_Tools.h"
#include "../Label_Tools.h"
#include "../../global/Map_Operator.h"
#include "../../global/MPI_Wrapper-func.h"
#include <algorithm>
#ifdef __GPU_RI
#include "../gpu/GPU_Resident_Blocks.h"
#endif

namespace RI
{

template<typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void LRI<TA,Tcell,Ndim,Tdata>::set_parallel(
	const MPI_Comm &mpi_comm_in,
	const std::map<TA,Tatom_pos> &atoms_pos,
	const std::array<Tatom_pos,Ndim> &latvec,
	const std::array<Tcell,Ndim> &period_in,
	const std::vector<Label::ab_ab> &labels_all)
{
	#ifdef __GPU_RI
	this->gpu_lr_plan_cache.reset();
	this->gpu_resident_blocks.reset();
	#endif
	this->mpi_comm = mpi_comm_in;
	this->period = period_in;
	this->parallel->set_parallel(
		this->mpi_comm, atoms_pos, latvec, this->period,
		Label_Tools::to_Aab_Aab_set(labels_all));
}

template<typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void LRI<TA,Tcell,Ndim,Tdata>::set_tensors_map2(
	const std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_local,
	const std::vector<Label::ab> &label_list,
	const std::map<std::string, double> &para_in,
	const std::string &save_name_in)
{
	const std::map<std::string, double> para_default = {
		{"flag_period",      true},
		{"flag_comm",        (MPI_Wrapper::mpi_get_size(this->mpi_comm)>1)
		                     ? true : false},
		{"flag_filter",      true},
		{"threshold_filter", 0.0}};
	const std::map<std::string, double> para = Map_Operator::cover(para_default, para_in);

	std::map<TA, std::map<TAC, Tensor<Tdata>>> Ds_new =
		para.at("flag_period")
		? RI_Tools::cal_period<TA,TC,Tdata,std::map>(Ds_local, this->period)
		: Ds_local;

	if(para.at("flag_comm"))
		Ds_new = this->parallel->comm_tensors_map2(label_list, std::move(Ds_new));

	if(para.at("flag_filter"))
	{
		std::vector<RI_Tools::T_filter_func<Tdata>> filter_func_list;
		for(const Label::ab &label : label_list)
			filter_func_list.push_back(this->filter_funcs.at(label));
		Ds_new = RI_Tools::filter<TA,TAC,Tdata,std::map>(std::move(Ds_new), filter_func_list, para.at("threshold_filter"));
	}

	const std::string save_name =
		save_name_in!="default"
		? save_name_in
		: Label_Tools::get_name(label_list);
	#ifdef __GPU_RI
	this->invalidate_gpu_resident_data(save_name);
	#endif
	for(const Label::ab &label : label_list)
		this->data_ab_name[label] = save_name;

	this->data_pool[save_name].Ds_ab = std::move(Ds_new);

	this->data_pool[save_name].index_Ds_ab = RI_Tools::get_index<TA,TAC,Tensor<Tdata>,std::map>(this->data_pool[save_name].Ds_ab);
}

template<typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void LRI<TA,Tcell,Ndim,Tdata>::free_tensors_map2(
	const std::string &save_name)
{
	#ifdef __GPU_RI
	this->invalidate_gpu_resident_data(save_name);
	#endif
	this->data_pool.erase(save_name);
}

#ifdef __GPU_RI
template<typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void LRI<TA,Tcell,Ndim,Tdata>::invalidate_gpu_resident_data(const std::string &save_name)
{
	if(!this->gpu_resident_blocks) return;
	// Copies may share unchanged C/V. Updating one copy must not replace the other's values.
	// The detached cache shares its context: owner counts can differ between MPI ranks.
	if(this->gpu_resident_blocks.use_count() > 1 && this->gpu_resident_options.data_names.count(save_name))
		this->gpu_resident_blocks.reset(
			new GPU_Data::Resident_Blocks<TA, TAC, Tdata>(*this->gpu_resident_blocks));
	else
		this->gpu_resident_blocks->invalidate(save_name);
}

template<typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void LRI<TA,Tcell,Ndim,Tdata>::set_gpu_resident_options(
	const GPU_Resident_Options &options)
{
	gpu_resident_budget_bytes(options.budget_gib);
	if(this->gpu_resident_options.enabled == options.enabled
	   && this->gpu_resident_options.data_names == options.data_names
	   && this->gpu_resident_options.budget_gib == options.budget_gib) return;
	this->gpu_resident_options = options;
	// Layouts borrow resident addresses; retire them together without creating a context here.
	this->gpu_lr_plan_cache.reset();
	this->gpu_resident_blocks.reset();
}
#endif

}
