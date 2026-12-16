// ===================
//  Author: GPT
//  date: 2026.11.28
// ===================

#pragma once

#include "Parallel_LRI_Equally.h"
#include "../ri/Label_Tools.h"

namespace RI
{

template<typename TA>
struct Gamma_Require_Pairs
{
	// Each request is a Cartesian product. A key is needed if any product contains it.
	std::set<std::pair<std::set<TA>, std::set<TA>>> requests;

	bool judge(const std::tuple<TA,TA> &key) const
	{
		for(const auto &request : requests)
			if(request.first.count(std::get<0>(key)) && request.second.count(std::get<1>(key)))
				return true;
		return false;
	}

	template<class Archive> void serialize(Archive &ar) { ar(requests); }
};

template<typename TA, typename Tdata, template<class...> class Map>
class Parallel_LRI_Gamma
{
public:
	using TensorMap = Map<TA, Map<TA, Tensor<Tdata>>>;
	using Lists = List_A<TA,TA>;
	std::unordered_map<Label::Aab_Aab, Lists> list_A;
	MPI_Comm mpi_comm = MPI_COMM_NULL;

	virtual ~Parallel_LRI_Gamma() = default;

	virtual void set_parallel(const MPI_Comm &comm, const std::vector<TA> &atoms,
	                          const std::set<Label::Aab_Aab> &labels)
	{
		// Project the existing zero-dimensional partition once, before any contractions.
		Parallel_LRI_Equally<TA,int,0,Tdata> partition;
		std::map<TA,std::array<double,0>> positions;
		for(const auto &atom : atoms)
			positions.emplace(atom, std::array<double,0>{});
		partition.set_parallel(comm, positions, {}, {}, labels);
		using AtomCell = typename decltype(partition)::TAC;
		const auto project = [](const std::vector<AtomCell> &items)
		{
			std::vector<TA> result;
			result.reserve(items.size());
			for(const auto &item : items)
				result.push_back(item.first);
			return result;
		};
		mpi_comm = comm;
		list_A.clear();
		for(const auto &entry : partition.list_A)
		{
			const auto &p = entry.second;
			list_A[entry.first] = {p.a01, project(p.a2), project(p.b01), project(p.b2)};
		}
	}

	virtual TensorMap comm_tensors_map2(const std::vector<Label::ab> &labels,
	                                    const TensorMap &input) const
	{
		Gamma_Require_Pairs<TA> judge;
		const auto request = [&](const Lists &p)
		{
			for(const auto label : labels)
			{
				const bool a = label == Label::ab::a;
				const bool b = label == Label::ab::b;
				const auto &left = a ? p.a01 : b ? p.b01 :
				                   Label_Tools::get_a(label) == 2 ? p.a2 : p.a01;
				const auto &right = a ? p.a2 : b ? p.b2 :
				                    Label_Tools::get_b(label) == 2 ? p.b2 : p.b01;
				judge.requests.emplace(Global_Func::to_set(left), Global_Func::to_set(right));
			}
		};
		for(const auto &entry : list_A)
			request(entry.second);
		return communicate(input, judge);
	}

private:
	using Ordered = std::map<TA,std::map<TA,Tensor<Tdata>>>;
	using Hashed = std::unordered_map<TA,std::unordered_map<TA,Tensor<Tdata>>>;

	Ordered communicate(const Ordered &input, const Gamma_Require_Pairs<TA> &judge) const
	{
		return Communicate_Tensors_Map::comm_map2(mpi_comm, input, judge);
	}

	Hashed communicate(const Hashed &input, const Gamma_Require_Pairs<TA> &judge) const
	{
		using Key = std::tuple<TA,TA>;
		using Block = Tensor<Tdata>;
		Comm::Comm_Assemble<Key, Block, Hashed, Gamma_Require_Pairs<TA>, Hashed> com(mpi_comm);
		com.traverse_keys_provide = [](const Hashed &data, std::function<void(const Key&)> &visit)
		{
			for(const auto &row : data)
				for(const auto &entry : row.second)
					visit(std::make_tuple(row.first, entry.first));
		};
		com.get_value_provide = [](const Key &key, const Hashed &data) -> const Block&
		{ return data.at(std::get<0>(key)).at(std::get<1>(key)); };
		com.set_value_require = [](Key &&key, Block &&value, Hashed &data)
		{ merge_block(data[std::get<0>(key)], std::get<1>(key), std::move(value)); };
		com.init_datas_local = [](int) { return Hashed{}; };
		com.add_datas = [](Hashed &&local, Hashed &data)
		{
			for(auto &row : local)
			{
				auto &dest = data[row.first];
				if(dest.empty())
					dest = std::move(row.second);
				else
					for(auto &entry : row.second)
						merge_block(dest, entry.first, std::move(entry.second));
			}
		};
		com.flag_lock_set_value = Comm::Comm_Tools::Lock_Type::Copy_merge;
		Hashed output;
		com.communicate(input, judge, output);
		return output;
	}

	static void merge_block(typename Hashed::mapped_type &row, const TA &key, Tensor<Tdata> &&value)
	{
		auto it = row.find(key);
		if(it == row.end())
			row.emplace(key, std::move(value));
		else
			it->second = it->second + value;
	}
};

}
