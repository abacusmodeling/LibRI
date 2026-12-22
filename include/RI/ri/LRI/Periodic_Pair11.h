#pragma once

#include "../Filter_Atom.h"
#include "../../physics/symmetry/Filter_Atom_Symmetry.h"
#include "../LRI_Cal_Tools.h"
#include "../../global/Tensor_Multiply.h"
#include <set>
#include <typeinfo>

namespace RI
{
namespace LRI_Cal_Aux
{
	// Called by every worker. Group only products owned by this rank, so the
	// partial results have exactly the same MPI ownership as the direct loop.
	template<typename TA, typename TC, typename Tdata, typename Locks>
	bool try_periodic_pair11(
		const LRI_Cal_Tools<TA,TC,Tdata,std::map> &tools,
		const Filter_Atom<TA,std::pair<TA,TC>> &filter,
		const std::vector<TA> &a01,
		const std::vector<std::pair<TA,TC>> &a2,
		const std::vector<std::pair<TA,TC>> &b01,
		const std::vector<std::pair<TA,TC>> &b2,
		std::map<TA,std::map<std::pair<TA,TC>,Tensor<Tdata>>> &local,
		std::map<TA,std::map<std::pair<TA,TC>,Tensor<Tdata>>> &result,
		Locks &locks, const Tdata factor)
	{
		using namespace Array_Operator;
		using TAC = std::pair<TA,TC>;
		using SymFilter = Filter_Atom_Symmetry<TA,TC,Tdata>;
		const SymFilter *sym = nullptr;
		// Allow the default filter and exact Filter_Atom_Symmetry; custom
		// filters may depend on absolute positions before the sum.
#if defined(__cpp_rtti) || defined(__GXX_RTTI) || defined(_CPPRTTI)
		if(typeid(filter) == typeid(SymFilter))
			sym = static_cast<const SymFilter*>(&filter);
		else if(typeid(filter) != typeid(Filter_Atom<TA,TAC>))
			return false;
#else
		return false;
#endif
		if(!std::is_integral<typename TC::value_type>::value || a2.empty() || b01.empty() || b2.empty())
			return false;
		const TC &period = tools.period;
		if(sym && sym->symmetry.period != period) return false;
		std::size_t cells = 1;
		for(const auto n : period)
		{
			if(n <= 0 || cells > b2.size()/n) return false;
			cells *= n;
		}
		if(cells == 1) return false;

		// Only a full orbit of output cells is invariant under a shift of B.
		// The right coefficients themselves may be sparse.
		std::map<TA,std::set<TC>> outputs, centers;
		for(const TAC &j : b2)
			if(j.second%period != j.second || !outputs[j.first].insert(j.second).second)
				return false;
		for(const auto &row : outputs)
			if(row.second.size() != cells) return false;
		for(const TAC &b : b01)
			if(b.second%period != b.second || !centers[b.first].insert(b.second).second)
				return false;
		const auto &orbit = outputs.begin()->second;
		const std::vector<TC> shifts(orbit.begin(), orbit.end());
		std::map<TA,std::vector<TAC>> partners;
		for(const TAC &i : a2)
		{
			if(sym && !sym->symmetry.is_Aa_in_irreducible_sector(i.first)) continue;
			for(const TA &a : a01)
				if(!tools.get_Ds_ab(Label::ab::a, a, i).empty())
				{
					partners[i.first].push_back(i);
					break;
				}
		}

		for(const auto &row : partners)
		{
			for(const auto &center : centers)
			{
				const TA &b = center.first;
				// H(I,B,d) = sum over r,A of C(A,I,r) V(A,B,r+d) D(A,B,r+d).
				// Keep just one H tensor per worker, then close at d+t with C(B,J,t).
				#pragma omp for schedule(dynamic) nowait
				for(std::size_t k=0; k<shifts.size(); ++k)
				{
					const TC &d = shifts[k];
					Tensor<Tdata> h;
					for(const TAC &i : row.second)
					{
						const TAC s{b, (i.second+d)%period};
						if(!center.second.count(s.second)) continue;
						for(const TA &a : a01)
						{
							const auto &c = tools.get_Ds_ab(Label::ab::a, a, i);
							const auto &v = tools.get_Ds_ab(Label::ab::a0b0, a, s);
							const auto &g = tools.get_Ds_ab(Label::ab::a1b1, a, s);
							if(c.empty() || v.empty() || g.empty()) continue;
							const auto cv = Tensor_Multiply::x1x2y1_ax1x2_ay1(c, v);
							add_Ds(Tensor_Multiply::x1x2y1_ax1x2_ay1(cv, g), h);
						}
					}
					if(h.empty()) continue;
					for(const TAC &j : b2)
					{
						const TAC out{j.first, (d+j.second)%period};
						if(sym && !sym->symmetry.in_irreducible_sector(row.first, out))
							continue;
						const auto &right = tools.get_Ds_ab(Label::ab::b, b, j);
						if(right.empty()) continue;
						add_Ds(Tensor_Multiply::x0y2_x0ab_aby2(h, right), local[row.first][out]);
					}
				}
			}
			add_Ds_omp_try_map(local, result, locks, factor);
		}
		return true;
	}
}
}
