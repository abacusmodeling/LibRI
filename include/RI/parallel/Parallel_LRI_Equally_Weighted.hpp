// ===================
//  Author: maki49
//  date: 2026.07.10
// ===================

#pragma once

#include "Parallel_LRI_Equally_Weighted.h"
#include "../distribute/Distribute_Equally_Weighted.h"

namespace RI
{

template<typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void Parallel_LRI_Equally_Weighted<TA,Tcell,Ndim,Tdata>::set_parallel_loop4(
	const std::vector<TA> &atoms_vec)
{
	constexpr std::size_t num_index = 4;
	const std::pair<std::vector<TA>, std::vector<std::vector<std::pair<TA,TC>>>>
		atoms_split_list = Distribute_Equally_Weighted::distribute_atoms_periods(
			this->mpi_comm, atoms_vec, this->period, num_index, false, this->atoms_weight);

	this->list_Aa01 = atoms_split_list.first;
	this->list_Aa2  = atoms_split_list.second[0];
	this->list_Ab01 = atoms_split_list.second[1];
	this->list_Ab2  = atoms_split_list.second[2];
}

template<typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
void Parallel_LRI_Equally_Weighted<TA,Tcell,Ndim,Tdata>::set_parallel_loop3(
	const std::vector<TA> &atoms_vec,
	const std::set<Label::Aab_Aab> &labels)
{
	if (own_output_atoms)
	{
		// Whole atom pairs avoid splitting intermediate contractions. When this
		// cannot fill the communicator, partition the final relative cell too.
		const std::size_t size = MPI_Wrapper::mpi_get_size(this->mpi_comm);
		const std::size_t rank = MPI_Wrapper::mpi_get_rank(this->mpi_comm);
		const auto all = Divide_Atoms::traversal_atom_period(atoms_vec, this->period);
		const std::size_t count = atoms_vec.size();
		const bool split_cell = count && all.size()>count &&
			(size>count*count || (size>count && size%count) || (split_columns && size>1));
		std::vector<TA> own_a;
		std::vector<TAC> right, full_right;
		if (split_cell)
		{
			// Symmetry can remove entire left-atom rows. Share the surviving
			// rows across ranks by distributing the output columns instead.
			const auto gcd = [](std::size_t a, std::size_t b) {
				while(b)
				{
					const auto next = a % b;
					a = b;
					b = next;
				}
				return a;
			};
			const auto rows = split_columns ? 1 : gcd(count, size);
			const auto cols = size / rows;
			own_a = Divide_Atoms_Weighted::divide_atoms(rank/cols, rows, atoms_vec, this->atoms_weight);
			// Prefer all cells of one B before moving to the next physical pair.
			const auto cols_per_atom = gcd(count, cols);
			const auto shards = cols / cols_per_atom;
			const auto own_b = Divide_Atoms_Weighted::divide_atoms((rank%cols)/shards, cols_per_atom, atoms_vec, this->atoms_weight);
			full_right = Divide_Atoms::traversal_atom_period(own_b, this->period);
			for (std::size_t i=rank%shards; i<full_right.size(); i+=shards)
				right.push_back(full_right[i]);
			if (right.empty()) full_right.clear();
		}
		else
		{
			auto owners = Distribute_Equally_Weighted::distribute_atoms(
				this->mpi_comm, atoms_vec, this->period, 2, false, this->atoms_weight);
			own_a = std::move(owners.first);
			right = std::move(owners.second.at(0));
		}
		const auto left = Divide_Atoms::traversal_atom_period(own_a, this->period);
		for (const auto label : labels)
		{
			auto &axes = this->list_A[label];
			axes.relative_b.clear();
			axes.whole_outputs = true;
			axes.a01 = atoms_vec;
			axes.a2 = all;
			axes.b01 = all;
			axes.b2 = all;
			switch (label)
			{
			case Label::Aab_Aab::a01b01_a01b01:
				axes.a2 = left;
				axes.b2 = split_cell ? full_right : right;
				if (split_cell) axes.relative_b.insert(right.begin(),right.end());
				break;
			case Label::Aab_Aab::a01b01_a01b2:
				axes.a2 = left;
				axes.b01 = split_cell ? full_right : right;
				if (split_cell) axes.relative_b.insert(right.begin(),right.end());
				break;
			case Label::Aab_Aab::a01b01_a2b01:
				axes.a01 = own_a;
				axes.b2 = right;
				break;
			case Label::Aab_Aab::a01b01_a2b2:
			case Label::Aab_Aab::a01b2_a2b01:
				axes.a01 = own_a;
				axes.b01 = right;
				break;
			default:
				throw std::invalid_argument("unknown loop3 label family");
			}
		}
		return;
	}
	constexpr std::size_t num_index = 2;
	const std::pair<std::vector<TA>, std::vector<std::vector<std::pair<TA,TC>>>>
		atoms_split_list1 = Distribute_Equally_Weighted::distribute_atoms_periods(
			this->mpi_comm, atoms_vec, this->period, num_index, false, this->atoms_weight);
	const std::vector<std::vector<std::pair<TA,TC>>>
		atoms_split_list2 = Distribute_Equally_Weighted::distribute_periods(
			this->mpi_comm, atoms_vec, this->period, num_index, false, this->atoms_weight);
	
	this->set_atoms_loop3(atoms_vec, atoms_split_list1, atoms_split_list2, labels);
}

}