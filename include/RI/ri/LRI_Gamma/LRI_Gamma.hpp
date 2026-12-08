// ===================
//  Author: Peize Lin
//  date: 2022.06.02
// ===================

#pragma once

#include "LRI_Gamma.h"
#include "../Label.h"
#include <limits>
#include <stdexcept>

namespace RI
{

template<typename TA, typename Tdata, template<class...> class Map>
LRI_Gamma<TA,Tdata,Map>::LRI_Gamma()
{
	auto func_norm_max =
		[](const Tensor<Tdata> &D, const Tdata_real &threshold) -> bool
		{	return D.norm(std::numeric_limits<double>::max()) > threshold;	};
	for(const Label::ab &label : Label::array_ab)
		this->filter_funcs[label] = func_norm_max;
}

template<typename TA, typename Tdata, template<class...> class Map>
void LRI_Gamma<TA,Tdata,Map>::cal_loop3(
	const std::vector<Label::ab_ab> &labels,
	Map<TA, Map<TAC, Tensor<Tdata>>> &Ds_result,
	const Tdata fac_add_Ds)
{
	if(this->cal_mode == LRI_Cal_Mode::CPU)
		this->cal_loop3_CPU(labels, Ds_result, fac_add_Ds);
	else if(this->cal_mode == LRI_Cal_Mode::CPU_fine_grained_lock)
		this->cal_loop3_CPU_fine_grained_lock(labels, Ds_result, fac_add_Ds);
  #ifdef __GPU_RI
	else if(this->cal_mode == LRI_Cal_Mode::GPU)
		this->cal_loop3_GPU(labels, Ds_result, fac_add_Ds);
  #endif
	else
		throw std::invalid_argument("LRI_Gamma cal_mode cannot be " + std::to_string(static_cast<std::underlying_type<LRI_Cal_Mode>::type>(this->cal_mode)));
}

}