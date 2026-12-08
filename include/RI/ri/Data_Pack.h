// ===================
//  Author: Peize Lin
//  date: 2023.08.25
// ===================

#pragma once

#include "../global/Tensor.h"
#include "../global/Global_Func-1.h"
#include "Label.h"

#include <vector>
#include <map>
#include <set>

namespace RI
{

template<typename TA, typename TAC, typename Tdata, template<class...> class Map>
struct Data_Pack
{
	using Tdata_real = Global_Func::To_Real_t<Tdata>;

	Map<TA, Map<TAC, Tensor<Tdata>>> Ds_ab;					// Ds_ab[A0][{A1,C1}]
	std::vector<std::set<TA>> index_Ds_ab;								// index_Ds_ab[0]=A1
};


template<typename TA, typename TAC, typename Tdata, template<class...> class Map>
class Data_Pack_Wrapper
{
public:
	Data_Pack_Wrapper(
		const std::map<std::string, Data_Pack<TA,TAC,Tdata,Map>> &data_pool_in,
		const std::unordered_map<Label::ab, std::string> &data_ab_name_in)
			:data_pool(data_pool_in), data_ab_name(data_ab_name_in){}
	const Data_Pack<TA,TAC,Tdata,Map> &operator()(const Label::ab &label) const
	{
		return this->data_pool.at( this->data_ab_name.at(label) );
	}

	const std::map<std::string, Data_Pack<TA,TAC,Tdata,Map>> &data_pool;
	const std::unordered_map<Label::ab, std::string> &data_ab_name;
};

}
