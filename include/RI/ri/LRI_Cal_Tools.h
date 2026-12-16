// ===================
//  Author: Peize Lin
//  date: 2022.08.12
// ===================

#pragma once

#include "Label.h"
#include "Label_Tools.h"
#include "LRI_Cal_Aux.h"
#include "RI/global/Tensor.h"
#include "RI/global/Global_Func-1.h"
#include "RI/global/Array_Operator.h"

#include <map>
#include <unordered_map>

namespace RI
{

	template<typename TA, typename TAC, typename Tdata, template<class...> class Map>
	struct Data_Pack;

template<typename TA, typename TAC, typename Tdata, template<class...> class Map>
class LRI_Cal_Tools_Gamma
{
public:
	LRI_Cal_Tools_Gamma(
		const std::map<std::string, Data_Pack<TA,TAC,Tdata,Map>> &data_pool,
		const std::unordered_map<Label::ab, std::string> &data_ab_name)
	{
		this->Ds_ab_ptr.reserve(Label::array_ab.size());
		for(const auto &name : data_ab_name)
		{
			if(!name.second.empty())
				this->Ds_ab_ptr[name.first] = &data_pool.at(name.second).Ds_ab;
		}
	}

	// A Gamma pair is keyed directly by its two atoms.
	static const TA &atom(const TA &a) { return a; }
	static const TAC &relative(const TA &, const TAC &b) { return b; }

	const Tensor<Tdata> &get_Ds_ab(
		const Label::ab &label,
		const TA &Aa, const TAC &Ab) const
	{
		return Global_Func::find(
			*this->Ds_ab_ptr.at(label),
			Aa, Ab);
	}

	std::tuple<Map<TA,Map<TAC,Tensor<Tdata>>>, Map<TA,Map<TAC,Tensor<Tdata>>>>
	cal_Ds_transpose(const std::vector<Label::ab_ab> &labels) const
	{
		const bool flag_D_a_transpose = [&labels]() -> bool
		{
			for(const Label::ab_ab &label : labels)
				switch(label)
				{
					case Label::ab_ab::a0b1_a1b0:
					case Label::ab_ab::a0b0_a1b2:
					case Label::ab_ab::a0b2_a1b1:
					case Label::ab_ab::a0b0_a2b1:
					case Label::ab_ab::a1b1_a2b0:
					case Label::ab_ab::a0b0_a2b2:
					case Label::ab_ab::a0b1_a2b2:
					case Label::ab_ab::a1b2_a2b1:
					case Label::ab_ab::a0b2_a2b0:
					case Label::ab_ab::a1b1_a2b2:
						return true;
					default: ;
				}
			return false;
		}();
		const bool flag_D_b_transpose = [&labels]() -> bool
		{
			for(const Label::ab_ab &label : labels)
				switch(label)
				{
					case Label::ab_ab::a0b0_a2b2:
					case Label::ab_ab::a1b0_a2b2:
					case Label::ab_ab::a1b1_a2b2:
						return true;
					default: ;
				}
			return false;
		}();

		if(flag_D_a_transpose && flag_D_b_transpose && (this->Ds_ab_ptr.at(Label::ab::a)==this->Ds_ab_ptr.at(Label::ab::b)) )
		{
			const Map<TA,Map<TAC,Tensor<Tdata>>> Ds_a_transpose
				= LRI_Cal_Aux::cal_Ds_transpose( *this->Ds_ab_ptr.at(Label::ab::a) );
			return std::make_tuple(Ds_a_transpose, Ds_a_transpose);
		}
		else
		{
			const Map<TA,Map<TAC,Tensor<Tdata>>> Ds_a_transpose
				= flag_D_a_transpose
				? LRI_Cal_Aux::cal_Ds_transpose( *this->Ds_ab_ptr.at(Label::ab::a) )
				: Map<TA,Map<TAC,Tensor<Tdata>>>{};
			const Map<TA,Map<TAC,Tensor<Tdata>>> Ds_b_transpose
				= flag_D_b_transpose
				? LRI_Cal_Aux::cal_Ds_transpose( *this->Ds_ab_ptr.at(Label::ab::b) )
				: Map<TA,Map<TAC,Tensor<Tdata>>>{};
			return std::make_tuple(Ds_a_transpose, Ds_b_transpose);
		}
	}

public:		// private:
	std::unordered_map<Label::ab, const Map<TA,Map<TAC,Tensor<Tdata>>>*> Ds_ab_ptr;
};

template<typename TA, typename TC, typename Tdata, template<class...> class Map>
class LRI_Cal_Tools : public LRI_Cal_Tools_Gamma<TA, std::pair<TA,TC>, Tdata, Map>
{
public:
	using TAC = std::pair<TA,TC>;
	using LRI_Cal_Tools_Gamma<TA,TAC,Tdata,Map>::get_Ds_ab;

	LRI_Cal_Tools(
		const TC &period_in,
		const std::map<std::string, Data_Pack<TA,TAC,Tdata,Map>> &data_pool,
		const std::unordered_map<Label::ab, std::string> &data_ab_name)
			:LRI_Cal_Tools_Gamma<TA,TAC,Tdata,Map>(data_pool, data_ab_name),
			 period(period_in) {}

	// Translate the column into the row atom's cell for lookup and GPU packing.
	static const TA &atom(const TAC &a) { return a.first; }
	TAC relative(const TAC &a, const TAC &b) const
	{
		using namespace Array_Operator;
		return {b.first, (b.second - a.second) % this->period};
	}

	const Tensor<Tdata> &get_Ds_ab(
		const Label::ab &label,
		const TAC &Aa, const TAC &Ab) const
	{
		return Global_Func::find(*this->Ds_ab_ptr.at(label), atom(Aa), relative(Aa, Ab));
	}

public:		// private:
	const TC &period;
};

}
