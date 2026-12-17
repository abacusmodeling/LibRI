#include "RI/ri/LRI_Gamma/LRI_Gamma.h"
#include "RI/ri/LRI/LRI.h"
#include <iostream>

namespace
{
using namespace RI;

void check_periodic_lock_keys()
{
	using Cell = std::array<int,1>;
	using AtomCell = std::pair<int,Cell>;
	const auto label = Label::ab_ab::a0b0_a1b1;  // output Aa2, Ab2
	std::unordered_map<Label::Aab_Aab,List_A<int,AtomCell>> lists;
	auto &atoms = lists[Label_Tools::to_Aab_Aab(label)];
	atoms.a2 = {{3,{1}}};
	atoms.b01 = {{5,{0}}};
	atoms.b2 = {{7,{2}}};
	std::map<int,std::map<AtomCell,int>> result;
	auto locks = LRI_Cal_Aux::init_lock_result_fine_grained({label,label}, lists, Cell{5}, result);
	const AtomCell column{7,{1}};
	const bool correct = locks.size() == 1 && locks.at(3).size() == 1 && locks.at(3).count(column)
	                  && result.size() == 1 && result.at(3).size() == 1 && result.at(3).count(column);
	LRI_Cal_Aux::destroy_lock(locks);
	if(!correct)
		throw std::runtime_error("Unexpected periodic result lock keys");
}

void check_nested_find()
{
	using HashRow = std::unordered_map<int,double>;
	using Tree = std::unordered_map<int,std::map<int,HashRow,std::greater<int>>>;
	Tree blocks;
	blocks[1][2][3] = 4.5;
	const Tree &table = blocks;
	using Global_Func::find;
	static_assert(std::is_same<decltype(find(table, 1, 2, 3)), const double&>::value, "leaf type");
	if(&find(table, 1, 2, 3) != &table.at(1).at(2).at(3) || &find(table, 1, 2) != &table.at(1).at(2))
		throw std::runtime_error("Nested find must return the stored object");
	const auto &missing = Global_Func::zero<double>();
	if(&find(table, 0, 2, 3) != &missing || &find(table, 1, 0, 3) != &missing ||
	   &find(table, 1, 2, 0) != &missing || !find(table, 0, 2).empty())
		throw std::runtime_error("Nested find must return an empty result for missing keys");
}

// For a0b0_a1b1 the CPU and GPU visit Aa2 at different loop depths.
struct OffDiagonalPair : Filter_Atom<int,int>
{
	bool filter_for32(const Label::ab_ab &, const int &aa2, const int &, const int &ab2) const override
	{ return aa2 != 2 || ab2 != 7; }
  #ifdef __GPU_RI
	bool filter_GPU_for32(const Label::ab_ab &, const int &, const int &aa2, const int &ab2) const override
	{ return aa2 != 2 || ab2 != 7; }
  #endif
};

template<class Periodic, class Gamma>
void compare(const Periodic &expected, const Gamma &actual)
{
	if(expected.size() != actual.size())
		throw std::runtime_error("Gamma outer keys differ");
	for(const auto &row : expected)
	{
		const auto &blocks = actual.at(row.first);
		if(row.second.size() != blocks.size())
			throw std::runtime_error("Gamma inner keys differ");
		for(const auto &entry : row.second)
		{
			const auto &x = entry.second;
			const auto &y = blocks.at(entry.first.first);
			if(x.shape.size() != y.shape.size() || !std::equal(x.shape.begin(), x.shape.end(), y.shape.begin()))
				throw std::runtime_error("Gamma tensor shapes differ");
			for(std::size_t i = 0; i < x.shape.get_shape_all(); ++i)
				if(!(std::abs(x.ptr()[i] - y.ptr()[i]) <= 1e-10 * (1 + std::abs(x.ptr()[i]))))
					throw std::runtime_error("Gamma tensor values differ");
		}
	}
}

#ifdef __GPU_RI
// Exercise successive LR densities on the same geometry, including an order
// change for hash tables. Replacing C or V must refresh resident values.
template<typename T, template<class...> class Map>
void check_gpu_exx()
{
	using Gamma = LRI_Gamma<int,T,Map>;
	using Reference = LRI<int,int,1,T>;
	using Periodic = std::map<int,std::map<typename Reference::TAC,Tensor<T>>>;
	using Blocks = Map<int,Map<int,Tensor<T>>>;
	using Input = Label::ab;
	using Pair = Label::ab_ab;
	const std::vector<Pair> labels = {Pair::a0b0_a1b1, Pair::a0b0_a1b2, Pair::a0b0_a2b1, Pair::a0b0_a2b2};
	const std::vector<Input> c = {Input::a, Input::b}, v = {Input::a0b0};
	const std::vector<Input> d = {Input::a1b1, Input::a1b2, Input::a2b1, Input::a2b2};
	Reference reference;
	Gamma gamma;
	reference.set_parallel(MPI_COMM_SELF, {{0,{}}, {1,{}}}, {}, {1}, labels);
	gamma.set_parallel(MPI_COMM_SELF, {0,1}, labels);
	gamma.cal_mode = LRI_Cal_Mode::GPU;
	gamma.set_gpu_resident_options({true, {"Cs_", "Vs_"}, 1.0});

	const auto install = [&](const std::vector<Input> &roles, const std::string &name, int version,
	                         bool sparse = false)
	{
		Periodic periodic;
		Blocks blocks;
		for(int i : {0,1})
			for(int j : {0,1})
			{
				const int a = i ^ (version % 2), b = j ^ (version % 2);
				if(sparse && a == 0 && b == 1) continue;
				const std::size_t na = 2+a, nb = 2+b;
				Tensor<T> block(roles == c ? Shape_Vector{na+1,na,nb} :
				                roles == v ? Shape_Vector{na+1,nb+1} : Shape_Vector{na,nb});
				for(std::size_t k=0; k<block.shape.get_shape_all(); ++k)
					block.ptr()[k] = T(0.01*(1+a+3*b+k+version));
				periodic[a][{b,{}}] = block;
				blocks[a][b] = block;
			}
		reference.set_tensors_map2(periodic, roles, {}, name);
		gamma.set_tensors_map2(blocks, roles, {}, name);
	};
	const auto verify = [&]()
	{
		Periodic expected;
		Blocks actual;
		reference.cal_loop3(labels, expected);
		gamma.cal_loop3(labels, actual);
		compare(expected, actual);
	};
	install(c, "Cs_", 0);
	install(v, "Vs_", 0);
	install(d, "Ds_", 0);
	verify();
	install(d, "Ds_", 1);
	verify();
	install(d, "Ds_", 2, true);
	verify();
	auto saved = gamma;
	auto saved_reference = reference;
	install(c, "Cs_", 1);
	verify();
	gamma.free_tensors_map2("Vs_");
	install(v, "Vs_", 1);
	verify();
	gamma = saved;
	reference = saved_reference;
	verify();
	// A one-byte budget forces the normal nonresident path.
	gamma.set_gpu_resident_options({true, {"Cs_", "Vs_"}, 1.0/(1024*1024*1024)});
	verify();
}
#endif

template<typename T, template<class...> class Map>
void check(int rank, int nproc)
{
	using Gamma = LRI_Gamma<int,T,Map>;
	// A period of one has only Gamma. Some cereal versions serialize
	// sizeof(array) bytes from a null data() for std::array<int,0>.
	using Reference = LRI<int,int,1,T>;
	using Periodic = std::map<int,std::map<typename Reference::TAC,Tensor<T>>>;
	using Blocks = Map<int,Map<int,Tensor<T>>>;
	const auto labels = Global_Func::to_vector(Label::array_ab_ab);
	const std::vector<int> atoms = {7, 2, 13};
	Reference reference;
	Gamma gamma;
	reference.set_parallel(MPI_COMM_WORLD, {{2,{}}, {7,{}}, {13,{}}}, {}, {1}, labels);
	gamma.set_parallel(MPI_COMM_WORLD, atoms, labels);

	for(const auto label : Label::array_ab)
	{
		if(label == Label::ab::b) continue; // a and b share a single data pack
		const bool coefficients = label == Label::ab::a;
		const std::vector<Label::ab> names = coefficients ? std::vector<Label::ab>{label, Label::ab::b}
		                                                : std::vector<Label::ab>{label};
		Periodic periodic;
		Blocks blocks;
		for(const int a : atoms)
			for(const int b : atoms)
			{
				// (2,7) has contributions on every rank. Other blocks have one owner.
				if((a != 2 || b != 7) && (a+b)%nproc != rank) continue;
				if(a == 13 && b == 7) continue;
				Tensor<T> block(coefficients ? Shape_Vector{2,2,2} : Shape_Vector{2,2});
				for(std::size_t i = 0; i < block.shape.get_shape_all(); ++i)
					block.ptr()[i] = (a == 7 && b == 13) ? T(0) : Global_Func::convert<T>(
						std::complex<double>(0.01*(a+2*b+i+rank), 0.003*(b+i)));
				periodic[a][{b,{}}] = block;
				blocks[a][b] = block;
			}
		const auto name = Label_Tools::get_name(names);
		const std::map<std::string,double> options = {{"threshold_filter", 0.01}};
		reference.set_tensors_map2(periodic, names, options, name);
		gamma.set_tensors_map2(blocks, names, options, name);
		compare(reference.data_pool.at(name).Ds_ab, gamma.data_pool.at(name).Ds_ab);
	}

	std::vector<std::vector<Label::ab_ab>> groups;
	const std::vector<LRI_Cal_Mode> modes = {LRI_Cal_Mode::CPU, LRI_Cal_Mode::CPU_fine_grained_lock
	                                        #ifdef __GPU_RI
	                                        , LRI_Cal_Mode::GPU
	                                        #endif
	                                       };
	for(const auto label : labels)
		groups.push_back({label});
	groups.push_back(labels);
	for(const auto &group : groups)
	{
		Periodic expected;
		Tensor<T> seed({2,2});
		seed.ptr()[0] = T(3);
		expected[2][{7,{}}] = seed.copy();
		const T factor = Global_Func::convert<T>(std::complex<double>(-0.5, 0.25));
		reference.cal_loop3(group, expected, factor);
		for(auto mode : modes)
		{
			gamma.cal_mode = mode;
			Blocks actual;
			actual[2][7] = seed.copy();
			gamma.cal_loop3(group, actual, T(0));
			gamma.cal_loop3(group, actual, factor);
			compare(expected, actual);
		}
	}
	const std::vector<Label::ab_ab> filtered_label = {Label::ab_ab::a0b0_a1b1};
	Periodic unfiltered, restricted;
	reference.cal_loop3(filtered_label, unfiltered);
	const auto row = unfiltered.find(2);
	if(row != unfiltered.end() && row->second.count({7,{}}))
		restricted[2][{7,{}}] = row->second.at({7,{}});
	gamma.filter_atom = std::make_shared<OffDiagonalPair>();
	for(auto mode : modes)
	{
		Blocks actual;
		gamma.cal_mode = mode;
		gamma.cal_loop3(filtered_label, actual);
		compare(restricted, actual);
	}
	for(const bool fold : {false,true})
	{
		Blocks rows;
		rows[7];
		gamma.set_tensors_map2(rows, {Label::ab::a}, {{"flag_period",fold},{"flag_filter",0},{"flag_comm",0}}, "empty");
		if(gamma.data_pool.at("empty").Ds_ab.count(7) != (fold ? 0u : 1u))
			throw std::runtime_error("Gamma empty row handling differs");
	}
	gamma.free_tensors_map2("empty");
	if(gamma.data_pool.count("empty"))
		throw std::runtime_error("Gamma data pack was not freed");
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
		check_nested_find();
		check_periodic_lock_keys();
		check<double,std::map>(rank, size);
		check<double,std::unordered_map>(rank, size);
		check<std::complex<double>,std::map>(rank, size);
		check<std::complex<double>,std::unordered_map>(rank, size);
		#ifdef __GPU_RI
		check_gpu_exx<double,std::map>();
		check_gpu_exx<double,std::unordered_map>();
		check_gpu_exx<std::complex<double>,std::map>();
		check_gpu_exx<std::complex<double>,std::unordered_map>();
		#endif
		if(rank == 0) std::cout << "PASS Gamma contractions and data distribution\n";
	}
	catch(const std::exception &error)
	{
		std::cerr << "rank " << rank << ": " << error.what() << '\n';
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
	MPI_Finalize();
}
