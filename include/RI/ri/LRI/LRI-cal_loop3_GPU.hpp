// =================================
//  Author: Laiyuan Yang, Peize Lin
//  date: 2026.01.01
// =================================

#pragma once

#ifdef __GPU_RI

#include "LRI.h"

namespace RI
{

template<typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void LRI<TA,Tcell,Ndim,Tdata>::cal_loop3_GPU(
	const std::vector<Label::ab_ab> &labels,
	std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_result,
	const Tdata fac_add_Ds)
{
	const LRI_Cal_Tools<TA,TC,Tdata,std::map> tools(this->period, this->data_pool, this->data_ab_name);
	gpu_loop3.run(*this, this->period, tools, labels, Ds_result, fac_add_Ds);
}

}

#endif
