// ===================
//  Author: Peize Lin
//  date: 2022.08.12
// ===================

#pragma once

#include "../global/Tensor.h"
#include "Label.h"
#include "Label_Tools.h"
#include "../global/Map_Operator.h"
#include "../global/Array_Operator.h"
#include "../global/Global_Func-2-Tensor.h"
#include "../parallel/Parallel_LRI.h"

#include <map>
#include <memory.h>
#include <cassert>
#include <stdexcept>
#include <omp.h>

namespace RI
{

namespace LRI_Cal_Aux
{
	template<typename Tdata>
	inline Tensor<Tdata> tensor3_merge(const Tensor<Tdata> &D, const bool flag_01_2)
	{
		assert(D.shape.size()==3);
		if(flag_01_2)
		{
			const std::size_t rows = D.shape[0] * D.shape[1];
			const Shape_Vector shape = {rows, D.shape[2]};
			return D.reshape(shape);
		}
		else
		{
			const std::size_t columns = D.shape[1] * D.shape[2];
			const Shape_Vector shape = {D.shape[0], columns};
			return D.reshape(shape);
		}
	}

	template<typename Tdata>
	Tensor<Tdata> tensor3_transpose(const Tensor<Tdata> &D)
	{
		assert(D.shape.size()==3);
		Tensor<Tdata> D_new({D.shape[1], D.shape[0], D.shape[2]});
		for(std::size_t i0=0; i0<D.shape[0]; ++i0)
			for(std::size_t i1=0; i1<D.shape[1]; ++i1)
			{
				memcpy(
					D_new.ptr()+(i1*D.shape[0]+i0)*D.shape[2],
					D.ptr()+(i0*D.shape[1]+i1)*D.shape[2],
					D.shape[2]*sizeof(Tdata));
			}
		return D_new;
	}

	template<typename Tdata>
	inline void add_D(const Tensor<Tdata> &D_add, Tensor<Tdata> &D_result)
	{
		if(D_result.empty())
			D_result = D_add;
		else
			D_result = D_result + D_add;
	}

	template<typename Tdata>
	inline void add_Ds(
		Tensor<Tdata> &&D_add,
		Tensor<Tdata> &D_result,
		const Tdata fac = Tdata(1.0))
	{
		if(D_result.empty())
		{
			if(Tdata(1.0)==fac)
				D_result = std::move(D_add);
			else if(Tdata(-1.0)==fac)
				D_result = -D_add;
			else
				D_result = fac * D_add;
		}
		else
		{
			if(Tdata(1.0)==fac)
				D_result += D_add;
			else if(Tdata(-1.0)==fac)
				D_result -= D_add;
			else
				Blas_Interface::axpy(fac, D_add, D_result);
		}
	}

	// D_result = D_add * fac  (init)
	// or D_result += D_add * fac (accumulate via BLAS axpy)
	template<typename Tdata>
	inline void add_Ds(
		const Tensor<Tdata> &D_add,
		Tensor<Tdata> &D_result,
		const Tdata fac = Tdata(1.0))
	{
		if (D_result.empty())
		{
			if(Tdata(1.0)==fac)
				D_result = D_add.copy();
			else if(Tdata(-1.0)==fac)
				D_result = -D_add;
			else
				D_result = fac * D_add;
		}
		else
		{
			if(Tdata(1.0)==fac)
				D_result += D_add;
			else if(Tdata(-1.0)==fac)
				D_result -= D_add;
			else
				Blas_Interface::axpy(fac, D_add, D_result);
		}
	}

	template<typename Tkey, typename Tvalue, template<class...> class Map, typename... Options>
	void add_Ds(
		Map<Tkey, Tvalue, Options...> &&Ds_add,
		Map<Tkey, Tvalue, Options...> &Ds_result,
		const Global_Func::Tensor_Tdata_t<Tvalue> fac = Global_Func::Tensor_Tdata_t<Tvalue>(1.0))
	{
		if(Ds_add.empty())
			return;
		if(Ds_result.empty() && Global_Func::Tensor_Tdata_t<Tvalue>(1.0)==fac)
			Ds_result = std::move(Ds_add);
		else
		{
			for(auto &&Ds_add_A : Ds_add)
				add_Ds(std::move(Ds_add_A.second), Ds_result[Ds_add_A.first], fac);
			Ds_add.clear();
		}
	}

	/*
	template<typename Tvalue>
	void add_Ds(
		std::vector<Tvalue> &&Ds_add,
		std::vector<Tvalue> &Ds_result,
		const double fac = 1.0)
	{
		if(Ds_add.empty())
			return;
		if(Ds_result.empty() && 1.0==fac)
		{
			Ds_result = std::move(Ds_add);
			Ds_add.resize(Ds_result.size());
		}
		else
		{
			if(Ds_result.empty())
				Ds_result.resize(Ds_add.size());
			else
				assert(Ds_add.size()==Ds_result.size());
			for(std::size_t i=0; i<Ds_result.size(); ++i)
				add_Ds(std::move(Ds_add[i]), Ds_result[i], fac);
			Ds_add.clear();
			Ds_add.resize(Ds_result.size());
		}
	}
	*/

	template<typename TA, typename TAC, typename Tdata>
	void add_Ds_omp_try(
		std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_result_thread,
		std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_result,
		omp_lock_t &lock_Ds_result_add,
		const Tdata fac = Tdata(1.0))
	{
		if( !Ds_result_thread.empty() && omp_test_lock(&lock_Ds_result_add) )
		{
			LRI_Cal_Aux::add_Ds(std::move(Ds_result_thread), Ds_result, fac);
			omp_unset_lock(&lock_Ds_result_add);
			Ds_result_thread.clear();
		}
	}

	template<typename TA, typename TAC, typename Tdata>
	void add_Ds_omp_wait(
		std::map<TA, std::map<TAC, Tensor<Tdata>>> &&Ds_result_thread,
		std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_result,
		omp_lock_t &lock_Ds_result_add,
		const Tdata fac = Tdata(1.0))
	{
		if(!Ds_result_thread.empty())
		{
			omp_set_lock(&lock_Ds_result_add);
			LRI_Cal_Aux::add_Ds(std::move(Ds_result_thread), Ds_result, fac);
			omp_unset_lock(&lock_Ds_result_add);
			Ds_result_thread.clear();
		}
	}

	// Tkey labels thread lock, in actual use, Tkey can be TA, TC, Tk, etc.
	// Tvalue can be Tensor or another map<key..., Tensor>, both of them can be input of add_Ds
	template<typename Tkey, typename Tvalue, template<class...> class Map, typename... Options>
	void add_Ds_omp_try_map(
		Map<Tkey, Tvalue, Options...>& Ds_result_thread,
		Map<Tkey, Tvalue, Options...>& Ds_result,
		std::map<Tkey, omp_lock_t> &lock_Ds_result_add_map,
		const Global_Func::Tensor_Tdata_t<Tvalue> fac = Global_Func::Tensor_Tdata_t<Tvalue>(1.0))
	{
		for(auto ptr=Ds_result_thread.begin(); ptr!=Ds_result_thread.end(); )
		{
			const Tkey key = ptr->first;
			if(omp_test_lock(&lock_Ds_result_add_map.at(key)))
			{
				LRI_Cal_Aux::add_Ds(std::move(ptr->second), Ds_result.at(key), fac);
				omp_unset_lock(&lock_Ds_result_add_map.at(key));
				ptr = Ds_result_thread.erase(ptr);
			}
			else
			{
				++ptr;
			}
		}
	}

	template<typename Tkey0, typename Tkey1, typename Tvalue,
		template<class...> class Map0, template<class...> class Map1,
		typename... Options0, typename... Options1>
	void add_Ds_omp_try_map(
		Map0<Tkey0, Map1<Tkey1, Tvalue, Options1...>, Options0...> &Ds_result_thread,
		Map0<Tkey0, Map1<Tkey1, Tvalue, Options1...>, Options0...> &Ds_result,
		std::map<Tkey0, std::map<Tkey1, omp_lock_t>> &lock_Ds_result_add_map,
		const Global_Func::Tensor_Tdata_t<Tvalue> fac = Global_Func::Tensor_Tdata_t<Tvalue>(1.0))
	{
		for(auto ptr=Ds_result_thread.begin(); ptr!=Ds_result_thread.end(); )
		{
			const Tkey0 key = ptr->first;
			add_Ds_omp_try_map(ptr->second, Ds_result.at(key), lock_Ds_result_add_map.at(key), fac);
			if(ptr->second.empty())
				ptr = Ds_result_thread.erase(ptr);
			else
				++ptr;
		}
	}

	// Tkey labels thread lock, in actual use, Tkey can be TA, TC, Tk, etc.
	// Tvalue can be Tensor or another map<key..., Tensor>, both of them can be input of add_Ds
	template<typename Tkey, typename Tvalue, typename Tlock, template<class...> class Map, typename... Options>
	void add_Ds_omp_wait_map(
		Map<Tkey, Tvalue, Options...>& Ds_result_thread,
		Map<Tkey, Tvalue, Options...>& Ds_result,
		std::map<Tkey, Tlock> &lock_Ds_result_add_map,
		const Global_Func::Tensor_Tdata_t<Tvalue> fac = Global_Func::Tensor_Tdata_t<Tvalue>(1.0))
	{
		if(Ds_result_thread.empty())
			return;
		while(true)
		{
			add_Ds_omp_try_map(Ds_result_thread, Ds_result, lock_Ds_result_add_map, fac);
			if(Ds_result_thread.empty())
				return;
			#pragma omp taskyield
		}
	}

	/*
	template<typename T>
	inline bool judge_Ds_empty(const std::vector<T> &Ds)
	{
		for(const T &D : Ds)
			if(!D.empty())
				return false;
		return true;
	}
	*/

	inline int judge_x(const Label::ab_ab &label)
	{
		switch(label)
		{
			case Label::ab_ab::a1b0_a2b2:	case Label::ab_ab::a1b2_a2b0:
			case Label::ab_ab::a0b0_a2b2:	case Label::ab_ab::a0b2_a2b0:
			case Label::ab_ab::a0b0_a1b2:	case Label::ab_ab::a0b2_a1b0:
				return 0;
			case Label::ab_ab::a1b1_a2b2:	case Label::ab_ab::a1b2_a2b1:
			case Label::ab_ab::a0b1_a2b2:	case Label::ab_ab::a0b2_a2b1:
			case Label::ab_ab::a0b1_a1b2:	case Label::ab_ab::a0b2_a1b1:
				return 1;
			default:
				return -1;
		}
	}

	inline Label::ab get_abx(const Label::ab_ab &label)
	{
		switch(label)
		{
			case Label::ab_ab::a0b0_a1b2:	case Label::ab_ab::a0b0_a2b2:	return Label::ab::a0b0;
			case Label::ab_ab::a0b1_a1b2:	case Label::ab_ab::a0b1_a2b2:	return Label::ab::a0b1;
			case Label::ab_ab::a0b2_a1b0:	case Label::ab_ab::a1b0_a2b2:	return Label::ab::a1b0;
			case Label::ab_ab::a0b2_a1b1:	case Label::ab_ab::a1b1_a2b2:	return Label::ab::a1b1;
			case Label::ab_ab::a0b2_a2b0:	case Label::ab_ab::a1b2_a2b0:	return Label::ab::a2b0;
			case Label::ab_ab::a0b2_a2b1:	case Label::ab_ab::a1b2_a2b1:	return Label::ab::a2b1;
			default:	throw std::invalid_argument("get_abx");
		}
	}

	template<typename Tkey0, typename Tkey1, typename Tdata,
		template<class...> class Map0, template<class...> class Map1,
		typename... Options1, typename... Options0>
	auto cal_Ds_transpose(const Map0<Tkey0, Map1<Tkey1, Tensor<Tdata>, Options1...>, Options0...> &Ds)
	-> Map0<Tkey0, Map1<Tkey1, Tensor<Tdata>, Options1...>, Options0...>
	{
		Map0<Tkey0, Map1<Tkey1, Tensor<Tdata>, Options1...>, Options0...> Ds_transpose;
		for(const auto &Ds0 : Ds)
			for(const auto &Ds1 : Ds0.second)
				Ds_transpose[Ds0.first][Ds1.first] = tensor3_transpose(Ds1.second);
		return Ds_transpose;
	}

	// D[{A1,C1}] + C0 -> D[{A1,C1-C0}]
	template<typename TA, typename TC, typename Tdata>
	auto Ds_translate(
		std::map<std::pair<TA,TC>,Tensor<Tdata>> &&Ds_in,
		const TC &translation, const TC &period)
	-> std::map<std::pair<TA,TC>,Tensor<Tdata>>
	{
		using TAC = std::pair<TA,TC>;
		using namespace Array_Operator;
		std::map<TAC,Tensor<Tdata>> Ds_out;
		for(auto &&D_in : Ds_in)
		{
			const TAC key = {D_in.first.first, (D_in.first.second-translation)%period};
			Ds_out[key] = std::move(D_in.second);
		}
		return Ds_out;
	}
	// D[{A0,C0}] + {A1,C1} -> D[A0][{A1,C1-C0}]
	template<typename TA, typename TC, typename Tdata>
	auto Ds_exchange(
		std::map<std::pair<TA,TC>,Tensor<Tdata>> &&Ds_in,
		const std::pair<TA,TC> &key1_origin, const TC &period)
	-> std::map<TA, std::map<std::pair<TA,TC>,Tensor<Tdata>>>
	{
		using TAC = std::pair<TA,TC>;
		using namespace Array_Operator;
		std::map<TA, std::map<std::pair<TA,TC>,Tensor<Tdata>>> Ds_out;
		for(auto &&D_in : Ds_in)
		{
			const TA key0 = D_in.first.first;
			const TAC key1 = {key1_origin.first, (key1_origin.second-D_in.first.second)%period};
			Ds_out[key0][key1] = std::move(D_in.second);
		}
		return Ds_out;
	}
	// D[A0] + A1 -> D[A0][A1]
	template<template<class...> class Map, typename TA, typename Tdata, typename... Options>
	auto Ds_exchange(
		Map<TA,Tensor<Tdata>,Options...> &&Ds_in,
		const TA &key1)
	-> Map<TA, Map<TA,Tensor<Tdata>>>
	{
		Map<TA,Map<TA,Tensor<Tdata>>> Ds_out;
		for(auto &D_in : Ds_in)
			Ds_out[D_in.first][key1] = std::move(D_in.second);
		return Ds_out;
	}

	template<typename TA, typename Tvalue, template<class...> class Map, typename... Options>
	std::vector<TA> filter_list_map(
		const std::vector<TA> &list_in,
		const Map<TA, Tvalue, Options...> &Ds)
	{
		std::vector<TA> list_filter;
		for(const TA &item : list_in)
			if(Ds.find(item) != Ds.end())
				list_filter.push_back(item);
		return list_filter;
	}

	template<typename TA, typename TC, typename Tvalue>
	std::vector<std::pair<TA,TC>> filter_list_map(
		const std::vector<std::pair<TA,TC>> &list_in,
		const std::map<TA, Tvalue> &Ds)
	{
		std::vector<std::pair<TA,TC>> list_filter;
		for(const std::pair<TA,TC> &item : list_in)
			if(Ds.find(item.first) != Ds.end())
				list_filter.push_back(item);
		return list_filter;
	}

	template<typename TA>
	std::vector<TA> filter_list_set(
		const std::vector<TA> &list_in,
		const std::set<TA> &index)
	{
		std::vector<TA> list_filter;
		for(const TA &item : list_in)
			if(index.find(item) != index.end())
				list_filter.push_back(item);
		return list_filter;
	}

	template<typename TA, typename TC>
	std::vector<std::pair<TA,TC>> filter_list_set(
		const std::vector<std::pair<TA,TC>> &list_in,
		const std::set<TA> &index)
	{
		std::vector<std::pair<TA,TC>> list_filter;
		for(const std::pair<TA,TC> &item : list_in)
			if(index.find(item.first) != index.end())
				list_filter.push_back(item);
		return list_filter;
	}

	namespace detail
	{
		template<typename TA>
		const TA &get_atom(const TA &a) { return a; }

		template<typename TA, typename TC>
		const TA &get_atom(const std::pair<TA,TC> &a) { return a.first; }
	}

	template<typename TA, typename TAC, typename Tvalue,
		template<class...> class Map0, template<class...> class Map1,
		typename... Options1, typename... Options0>
	std::map<TA, omp_lock_t> init_lock_result(
		const std::vector<Label::ab_ab> &labels,
		const std::unordered_map<Label::Aab_Aab, List_A<TA,TAC>> &list_A,
		Map0<TA, Map1<TAC,Tvalue,Options1...>, Options0...> &Ds_result)
	{
		std::map<TA, omp_lock_t> locks;
		for(const Label::ab_ab label : labels)
		{
			const List_A<TA,TAC> &atoms = list_A.at(Label_Tools::to_Aab_Aab(label));
			if(Label_Tools::get_unused_a(label) == 2)
				for(const TAC &a : atoms.a2)
				{
					Ds_result[detail::get_atom<TA>(a)];
					locks[detail::get_atom<TA>(a)];
				}
			else
				for(const TA &a : atoms.a01)
				{
					Ds_result[a];
					locks[a];
				}
		}
		for(std::pair<const TA,omp_lock_t> &lock : locks)
			omp_init_lock(&lock.second);
		return locks;
	}

	template<typename Tkey, typename Tvalue, typename TComparator>
	std::map<Tkey, omp_lock_t> init_lock_result(
		std::map<Tkey, Tvalue, TComparator>& Ds_result,
		std::vector<Tkey> key_list)
	{
		std::map<Tkey, omp_lock_t> lock_Ds_result_add_map;

		for(const Tkey &ikey : key_list)
		{
			Ds_result[ikey];
			lock_Ds_result_add_map[ikey];
		}

		for(std::pair<const Tkey,omp_lock_t> &lock : lock_Ds_result_add_map)
			omp_init_lock(&lock.second);
		return lock_Ds_result_add_map;
	}


	namespace detail
	{
		template<typename TA, typename TAC, typename Result, typename RelativeKey>
		std::map<TA,std::map<TAC,omp_lock_t>> init_block_locks(
			const std::vector<Label::ab_ab> &labels,
			const std::unordered_map<Label::Aab_Aab,List_A<TA,TAC>> &list_A,
			Result &Ds_result,
			RelativeKey relative_key)
		{
			std::map<TA,std::map<TAC,omp_lock_t>> locks;
			for(const Label::ab_ab label : labels)
			{
				const List_A<TA,TAC> &atoms = list_A.at(Label_Tools::to_Aab_Aab(label));
				const std::vector<TAC> &bs =
					Label_Tools::get_unused_b(label) == 2
					? atoms.b2
					: atoms.b01;
				if(Label_Tools::get_unused_a(label) == 2)
					for(const TAC &a : atoms.a2)
						for(const TAC &b : bs)
						{
							const TA &atom = get_atom<TA>(a);
							const TAC &key = relative_key(a, b);
							Ds_result[atom][key];
							locks[atom][key];
						}
				else
					for(const TA &a : atoms.a01)
						for(const TAC &b : bs)
						{
							Ds_result[a][b];
							locks[a][b];
						}
			}
			for(std::pair<const TA,std::map<TAC,omp_lock_t>> &row : locks)
				for(std::pair<const TAC,omp_lock_t> &lock : row.second)
					omp_init_lock(&lock.second);
			return locks;
		}
	}

	template<typename TA, typename TC, typename Tvalue,
		template<class...> class Map0, template<class...> class Map1,
		typename... Options1, typename... Options0>
	std::map<TA,std::map<std::pair<TA,TC>,omp_lock_t>> init_lock_result_fine_grained(
		const std::vector<Label::ab_ab> &labels,
		const std::unordered_map<Label::Aab_Aab,List_A<TA,std::pair<TA,TC>>> &list_A,
		const TC period,
		Map0<TA,Map1<std::pair<TA,TC>,Tvalue,Options1...>,Options0...> &Ds_result)
	{
		using TAC = std::pair<TA,TC>;
		using namespace Array_Operator;
		return detail::init_block_locks(labels, list_A, Ds_result,
			[&period](const TAC &a, const TAC &b) { return TAC{b.first, (b.second-a.second)%period}; });
	}

	template<typename TA, typename Tvalue,
		template<class...> class Map0, template<class...> class Map1,
		typename... Options1, typename... Options0>
	std::map<TA,std::map<TA,omp_lock_t>> init_lock_result_fine_grained(
		const std::vector<Label::ab_ab> &labels,
		const std::unordered_map<Label::Aab_Aab,List_A<TA,TA>> &list_A,
		Map0<TA,Map1<TA,Tvalue,Options1...>,Options0...> &Ds_result)
	{
		return detail::init_block_locks(labels, list_A, Ds_result,
			[](const TA &, const TA &b) -> const TA& { return b; });
	}

	inline void destroy_lock(omp_lock_t &lock)
	{
		omp_destroy_lock(&lock);
	}
	template<typename Tkey, typename Tvalue, typename TComparator>
	void destroy_lock(
		std::map<Tkey, Tvalue, TComparator> &locks)
	{
		for(auto &lock : locks)
			destroy_lock(lock.second);
	}

	template<typename T>
	void destroy_Ds_result(T &Ds_result){}

	template<typename Tkey, typename Tvalue, typename TComparator, template<class...> class Map, typename... Options>
	void destroy_Ds_result(
		Map<Tkey, Tvalue, TComparator, Options...> &Ds_result)
	{
		for(auto ptr=Ds_result.begin(); ptr!=Ds_result.end(); )
		{
			destroy_Ds_result(ptr->second);
			if(ptr->second.empty())
				ptr = Ds_result.erase(ptr);
			else
				++ptr;
		}
	}
}

}
