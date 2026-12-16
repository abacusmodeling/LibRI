// =================================
//  Author: Laiyuan Yang, Peize Lin
//  date: 2026.01.01
// =================================

#pragma once

#ifdef __GPU_RI

#include "LRI_Gamma.h"

namespace RI
{

template<typename TA, typename Tdata, template<class...> class Map>
void LRI_Gamma<TA,Tdata,Map>::cal_loop3_GPU(
	const std::vector<Label::ab_ab> &labels,
	Map<TA, Map<TAC, Tensor<Tdata>>> &Ds_result,
	const Tdata fac_add_Ds)
{
	const LRI_Cal_Tools_Gamma<TA,TAC,Tdata,Map> tools(this->data_pool, this->data_ab_name);
	gpu_loop3.run(*this, {}, tools, labels, Ds_result, fac_add_Ds);
}

}

#endif
