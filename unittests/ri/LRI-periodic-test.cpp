#include "RI/ri/LRI/LRI.h"
#include <algorithm>
#include <iostream>
#include <random>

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

template<class T>
void run(int rank, int size, bool benchmark)
{
	using Blocks = std::map<int,std::map<Key,Tensor<T>>>;
	LRI<int,int,3,T> solver;
	const Cell mesh = benchmark ? Cell{4,4,4} : Cell{3,2,1};
	solver.set_parallel(MPI_COMM_WORLD, {{0,{}},{1,{}}}, {}, mesh, exchange);
	std::mt19937 rng(549);
	std::uniform_real_distribution<double> random(-0.5, 0.5);
	const std::size_t p = benchmark ? 8 : 2;
	const std::size_t u = benchmark ? 24 : 4;
	const std::vector<std::vector<Link>> fields = {{Link::a}, {Link::b}, {Link::a0b0},
		{Link::a1b1,Link::a1b2,Link::a2b1,Link::a2b2}};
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
					                         : field == 2 ? Shape_Vector{u+a,u+b} : Shape_Vector{p+a,p+b};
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
	for(auto mode : {LRI_Cal_Mode::CPU, LRI_Cal_Mode::CPU_fine_grained_lock})
	{
		solver.cal_mode = mode;
		for(const auto &labels : std::vector<std::vector<Label3>>{{exchange.front()}, exchange})
		{
			const auto original = solver.filter_atom;
			solver.filter_atom = std::make_shared<Direct>();
			Blocks ref, out;
			if(benchmark)
				compute(labels, ref);
			else
			{
				// Isolate the last partner so even the reference for 12 and 21
				// recomputes its weighted intermediate independently for each block.
				for(const auto label : labels)
				{
					auto &lists = solver.parallel->list_A.at(Label_Tools::to_Aab_Aab(label));
					auto &last = label == Label3::a0b0_a1b2 ? lists.a2 : lists.b2;
					if(label == Label3::a0b0_a2b2)
					{
						solver.cal_loop3({label}, ref, T(-0.75));
						continue;
					}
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
			if(ref.size() != out.size()) throw std::runtime_error("row count");
			double error = 0;
			for(const auto &row : ref)
			{
				const auto &actual = out.at(row.first);
				if(actual.size() != row.second.size()) throw std::runtime_error("block count");
				for(const auto &entry : row.second)
				{
					const auto &x = entry.second, &y = actual.at(entry.first);
					if(x.shape.size() != y.shape.size() || !std::equal(x.shape.begin(), x.shape.end(), y.shape.begin()))
						throw std::runtime_error("shape");
					for(std::size_t i=0; i<x.shape.get_shape_all(); ++i)
					{
						const double e = std::abs(x.ptr()[i]-y.ptr()[i]);
						if(!(e <= 1e-10*(1+std::abs(x.ptr()[i])))) throw std::runtime_error("value");
						error = std::max(error, e);
					}
				}
			}
			double max_error;
			MPI_Allreduce(&error, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
			if(rank == 0) std::cout << "mode=" << int(mode) << " labels=" << labels.size()
			                        << " max_abs=" << max_error << std::endl;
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
