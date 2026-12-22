#include "RI/ri/LRI/LRI.h"
#include "RI/physics/symmetry/Filter_Atom_Symmetry.h"
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace
{
using namespace RI;
using Cell = std::array<int,3>;
using Key = std::pair<int,Cell>;
using Label3 = Label::ab_ab;
using Link = Label::ab;
const std::vector<Label3> exchange = {Label3::a0b0_a1b1, Label3::a0b0_a1b2,
                                     Label3::a0b0_a2b1, Label3::a0b0_a2b2};

// The direct implementation must be retained for arbitrary absolute-cell filters.
struct Direct : Filter_Atom<int,Key> {};
struct SkipCenters : Direct
{
	using Direct::filter_for2;
	bool filter_for2(const Label3 &, const Key &, const Key &center) const override
	{
		return center.second[0] == 0;
	}
};
template<class T>
struct DirectSym : Filter_Atom_Symmetry<int,Cell,T>
{
	using Filter_Atom_Symmetry<int,Cell,T>::Filter_Atom_Symmetry;
};
template<class T>
struct CustomSym : DirectSym<T>
{
	using DirectSym<T>::DirectSym;
	bool filter_for2(const Label3 &, const Key &, const Key &center) const override
	{
		return center.second[0] == 0;
	}
};

template<class T>
void run(int rank, int size, bool benchmark)
{
	using Blocks = std::map<int,std::map<Key,Tensor<T>>>;
	LRI<int,int,3,T> solver;
	const Cell mesh = benchmark ? Cell{4,4,4} : Cell{3,2,1};
	const std::vector<Label3> all(Label::array_ab_ab.begin(), Label::array_ab_ab.end());
	solver.set_parallel(MPI_COMM_WORLD, {{0,{}},{1,{}}}, {}, mesh, benchmark ? exchange : all);
	std::mt19937 rng(549);
	std::uniform_real_distribution<double> random(-0.5, 0.5);
	const std::size_t p = benchmark ? 8 : 2;
	const std::size_t u = benchmark ? 24 : 4;
	std::vector<std::vector<Link>> fields = {{Link::a}, {Link::b}, {Link::a0b0},
		{Link::a1b1,Link::a1b2,Link::a2b1,Link::a2b2}};
	if(!benchmark)
	{
		fields.push_back({Link::a0b1, Link::a0b2});
		fields.push_back({Link::a1b0, Link::a2b0});
	}
	for(std::size_t field=0; field<fields.size(); ++field)
	{
		Blocks data;
		int index = 0;
		for(int a : {0,1})
			for(int b : {0,1})
				for(const Cell &r : Divide_Atoms::traversal_period(mesh))
				{
					const int id = index++;
					if(!benchmark && (id+field)%5 == 0) continue;
					const Shape_Vector shape = field < 2 ? Shape_Vector{u+a,p+a,p+b}
					                         : Shape_Vector{(Label_Tools::get_a(fields[field][0]) == 0 ? u : p)+a,
					                                        (Label_Tools::get_b(fields[field][0]) == 0 ? u : p)+b};
					Tensor<T> block(shape);
					for(std::size_t k=0; k<shape.get_shape_all(); ++k)
					{
						const double re = random(rng), im = random(rng);
						block.ptr()[k] = Global_Func::convert<T>(std::complex<double>(re, im));
					}
					if(id%size == rank) data[a][{b,r}] = std::move(block);
				}
		solver.set_tensors_map2(data, fields[field]);
	}

	auto compute = [&](const std::vector<Label3> &labels, Blocks &out)
	{
		MPI_Barrier(MPI_COMM_WORLD);
		const double begin = MPI_Wtime();
		solver.cal_loop3(labels, out, T(-0.75));
		const double elapsed = MPI_Wtime()-begin;
		double slowest;
		MPI_Allreduce(&elapsed, &slowest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		return slowest;
	};
	auto compare = [&](const Blocks &ref, const Blocks &out, const std::string &name)
	{
		if(ref.size() != out.size()) throw std::runtime_error(name+" row count");
		double error = 0;
		for(const auto &row : ref)
		{
			const auto &actual = out.at(row.first);
			if(actual.size() != row.second.size()) throw std::runtime_error(name+" block count");
			for(const auto &entry : row.second)
			{
				const auto &x = entry.second, &y = actual.at(entry.first);
				if(x.shape.size() != y.shape.size() || !std::equal(x.shape.begin(), x.shape.end(), y.shape.begin()))
					throw std::runtime_error(name+" shape");
				if(x.empty()) continue;
				for(std::size_t i=0; i<x.shape.get_shape_all(); ++i)
				{
					const double e = std::abs(x.ptr()[i]-y.ptr()[i]);
					if(!(e <= 1e-10*(1+std::abs(x.ptr()[i])))) throw std::runtime_error(name+" value");
					error = std::max(error, e);
				}
			}
		}
		double max_error;
		MPI_Allreduce(&error, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		if(rank == 0) std::cout << "mode=" << int(solver.cal_mode) << " labels=" << name
		                        << " max_abs=" << max_error << std::endl;
	};
	std::vector<std::vector<Label3>> cases;
	if(benchmark)
		cases.push_back({exchange.front()});
	else
		for(const auto label : all) cases.push_back({label});
	cases.push_back(exchange);
	for(auto mode : {LRI_Cal_Mode::CPU, LRI_Cal_Mode::CPU_fine_grained_lock})
	{
		solver.cal_mode = mode;
		for(const auto &labels : cases)
		{
			const auto original = solver.filter_atom;
			solver.filter_atom = std::make_shared<Direct>();
			Blocks ref, out;
			if(benchmark)
				compute(labels, ref);
			else
			{
				// Slice the final partner of each changed family so the reference
				// cannot reuse intermediates across different partners.
				for(const auto label : labels)
				{
					const auto family = Label_Tools::to_Aab_Aab(label);
					auto &lists = solver.parallel->list_A.at(family);
					auto &last = family == Label::Aab_Aab::a01b01_a01b2 ? lists.a2 : lists.b2;
					const auto saved = last;
					for(const Key &key : saved)
					{
						last = {key};
						solver.cal_loop3({label}, ref, T(-0.75));
					}
					last = saved;
				}
			}
			solver.filter_atom = original;
			compute(labels, out);
			compare(ref, out, Label_Tools::get_name(labels));
			if(benchmark)
			{
				std::vector<double> times;
				for(int trial=0; trial<5; ++trial)
				{
					out.clear();
					times.push_back(compute(labels, out));
				}
				std::sort(times.begin(), times.end());
				if(rank == 0) std::cout << "median_s=" << times[2] << std::endl;
			}
		}
		if(benchmark) continue;

		// A filter on an absolute center cannot be applied after grouping by displacement.
		const std::vector<Label3> pair11{exchange.front()};
		auto &lists = solver.parallel->list_A.at(Label_Tools::to_Aab_Aab(pair11.front()));
		const auto saved = lists;
		const auto original = solver.filter_atom;
		Blocks ref, out;
		solver.filter_atom = std::make_shared<SkipCenters>();
		compute(pair11, out);
		solver.filter_atom = std::make_shared<Direct>();
		lists.b01.erase(std::remove_if(lists.b01.begin(), lists.b01.end(),
			[](const Key &center) { return center.second[0] == 0; }), lists.b01.end());
		compute(pair11, ref);
		compare(ref, out, "filtered centers");

		// Removing just one cell breaks translation invariance of the output list.
		lists = saved;
		if(!lists.b2.empty()) lists.b2.pop_back();
		ref.clear();
		out.clear();
		compute(pair11, ref);
		solver.filter_atom = original;
		compute(pair11, out);
		compare(ref, out, "partial orbit");
		lists = saved;

		// Exact Filter_Atom_Symmetry uses the grouped path while checking the
		// output atom pair and relative shift R = d + t (mod period).
		using Sector = std::map<std::pair<int,int>,std::set<Cell>>;
		const std::vector<std::pair<std::string,Sector>> sectors = {
			{"symmetry empty", {}},
			{"symmetry atom0", {{{0,0}, {{0,0,0}, {2,1,0}}}}},
			{"symmetry cross", {{{0,1}, {{1,0,0}}}, {{1,0}, {{-1,-1,0}}}}},
			{"symmetry disjoint", {{{99,99}, {{0,0,0}}}}},
		};
		for(const auto &entry : sectors)
		{
			ref.clear();
			out.clear();
			solver.filter_atom = std::make_shared<DirectSym<T>>(mesh, entry.second);
			compute(pair11, ref);
			solver.filter_atom = std::make_shared<Filter_Atom_Symmetry<int,Cell,T>>(mesh, entry.second);
			compute(pair11, out);
			compare(ref, out, entry.first);
		}
		// Subclasses of Filter_Atom_Symmetry and mismatched periods fall back.
		const Sector custom_sector = {{{0,0}, {{0,0,0}, {1,1,0}}}, {{1,0}, {{2,0,0}}}};
		ref.clear();
		out.clear();
		solver.filter_atom = std::make_shared<CustomSym<T>>(mesh, custom_sector);
		compute(pair11, out);
		solver.filter_atom = std::make_shared<DirectSym<T>>(mesh, custom_sector);
		lists.b01.erase(std::remove_if(lists.b01.begin(), lists.b01.end(),
			[](const Key &center) { return center.second[0] == 0; }), lists.b01.end());
		compute(pair11, ref);
		compare(ref, out, "symmetry subclass");
		lists = saved;
		const Cell wrong_period = {2,2,1};
		ref.clear();
		out.clear();
		solver.filter_atom = std::make_shared<DirectSym<T>>(wrong_period, custom_sector);
		compute(pair11, ref);
		solver.filter_atom = std::make_shared<Filter_Atom_Symmetry<int,Cell,T>>(wrong_period, custom_sector);
		compute(pair11, out);
		compare(ref, out, "symmetry wrong period");
		solver.filter_atom = original;
	}
}
}

int main(int argc, char **argv)
{
	int provided, rank, size;
	MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	try
	{
		const bool benchmark = argc == 2 && std::string(argv[1]) == "--benchmark";
		run<double>(rank, size, benchmark);
		if(!benchmark) run<std::complex<double>>(rank, size, false);
		if(rank == 0) std::cout << "PASS periodic CPU contractions\n";
	}
	catch(const std::exception &e)
	{
		std::cerr << "rank " << rank << " failed " << e.what() << std::endl;
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
	MPI_Finalize();
}
