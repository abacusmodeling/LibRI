// Compare complete physical keys with an independent MPI_COMM_SELF reference.
// Run with, for example, three ranks and four OpenMP threads, single-threaded BLAS.
#include "RI/parallel/Parallel_LRI_Equally_Weighted.h"
#include "RI/physics/Exx.h"

#include <omp.h>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace
{
using Pair = std::pair<int,std::array<int,1>>;
using Layout = RI::Parallel_LRI_Equally_Weighted<int,int,1,double>;
using Tensor = RI::Tensor<double>;
using Blocks = std::map<int,std::map<Pair,Tensor>>;
const std::map<int,std::size_t> widths{{0,2},{1,3}};
const std::map<int,std::array<double,1>> atoms{{0,{0.}},{1,{0.45}}};

// A scratch tensor may have been moved into a result map, or another
// tensor may still own a view of it. Test both before reusing its storage.
bool scratch_products()
{
	using namespace RI::Tensor_Multiply;
	Tensor a({2,3}), b({2,4,3}), tmp;
	for(std::size_t i=0; i<a.data->size(); ++i) (*a.data)[i]=double(i+1);
	for(std::size_t i=0; i<b.data->size(); ++i) (*b.data)[i]=double(i+2);
	x0y0y1_x0a_y0y1a_into(a,b,tmp);
	for(int i=0; i<2; ++i)
		for(int j=0; j<2; ++j)
			for(int k=0; k<4; ++k)
			{
				double sum=0;
				for(int m=0; m<3; ++m) sum+=a(i,m)*b(j,k,m);
				if(tmp(i,j,k)!=sum) return false;
			}
	const double *first=tmp.ptr();
	x0x1y0_x0x1a_y0a_into(b,a,tmp);
	if(tmp.ptr()!=first || tmp.shape[0]!=2 || tmp.shape[1]!=4 || tmp.shape[2]!=2) return false;
	const Tensor kept=tmp;
	x0y0y1_x0a_y0y1a_into(a,b,tmp);
	if(tmp.ptr()==kept.ptr()) return false;
	for(int i=0; i<2; ++i)
		for(int j=0; j<2; ++j)
			for(int k=0; k<4; ++k)
				if(tmp(i,j,k)!=kept(j,k,i)) return false;
	const Tensor moved=std::move(tmp);
	x0y0y1_x0a_y0y1a_into(a,b,tmp);
	if(std::memcmp(moved.ptr(), tmp.ptr(), moved.data->size()*sizeof(double))) return false;
	Tensor c({1,3});
	*c.data=2.;
	x0y0y1_x0a_y0y1a_into(c,b,tmp);
	return tmp.data->size()==8 && tmp(0,0,0)==18.;
}

Blocks input(int kind, int rank, int size, int radius)
{
	Blocks result;
	for(const auto &left : widths)
		for(const auto &right : widths)
			for(int r=-radius; r<=radius; ++r)
			{
				const auto i = left.first, j = right.first;
				const auto ni = left.second, nj = right.second;
				const int seed = 41*kind + 18*i + 9*j + r+4;
				if(seed%size!=rank || seed%13==8) continue;
				Tensor t(kind==0 ? RI::Shape_Vector{ni+2,ni,nj}
				                 : kind==1 ? RI::Shape_Vector{ni+2,nj+2}
				                           : RI::Shape_Vector{ni,nj});
				for(std::size_t a=0; a<t.data->size(); ++a)
					(*t.data)[a] = std::cos(seed*0.13 + a*0.31);
				result[i][{j,{r}}] = std::move(t);
			}
	return result;
}

Blocks exchange(MPI_Comm comm, int groups, int radius=4)
{
	int rank, size;
	MPI_Comm_rank(comm, &rank);
	MPI_Comm_size(comm, &size);
	RI::Exx<int,int,1,double> solver;
	solver.lri.cal_mode = RI::LRI_Cal_Mode::CPU_fine_grained_lock;
	solver.lri.parallel = std::make_shared<Layout>(widths, true);
	solver.set_parallel(comm, atoms, {{{1.}}}, {2*radius+1});
	if(groups) solver.set_fixed_Hs_blocks(groups);
	solver.set_Cs(input(0,rank,size,radius), 0);
	solver.set_Vs(input(1,rank,size,radius), 0);
	solver.set_Ds(input(2,rank,size,radius), 0);
	solver.cal_Hs();
	return std::move(solver.Hs);
}

bool equal_distributed(const Blocks &reference, const Blocks &part)
{
	bool ok = true;
	std::map<std::pair<int,Pair>,int> counts;
	for(const auto &row : reference)
		for(const auto &cell : row.second)
			counts[{row.first,cell.first}] = 0;
	for(const auto &row : part)
		for(const auto &cell : row.second)
		{
			const auto i = row.first;
			const auto &key = cell.first;
			const auto &t = cell.second;
			auto iter = counts.find({i,key});
			if(iter==counts.end()) { ok=false; continue; }
			++iter->second;
			const auto &ref = reference.at(i).at(key);
			ok = ok && !t.empty() && !ref.empty() && std::isfinite(t.norm(2))
				&& t.data->size()==ref.data->size()
				&& std::memcmp(t.ptr(),ref.ptr(),sizeof(double)*t.data->size())==0;
		}
	std::vector<int> owners;
	for(const auto &entry : counts) owners.push_back(entry.second);
	MPI_Allreduce(MPI_IN_PLACE, owners.data(), static_cast<int>(owners.size()),
	              MPI_INT, MPI_SUM, MPI_COMM_WORLD);
	for(int n : owners) ok = ok && n==1;
	return ok && !owners.empty();
}
}

int main(int argc, char **argv)
{
	int provided, rank;
	MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	if(provided<MPI_THREAD_MULTIPLE)
	{
		MPI_Finalize();
		return 77;
	}
	const int threads = omp_get_max_threads();
	bool ok = scratch_products();
	omp_set_num_threads(1);
	const auto gamma = exchange(MPI_COMM_SELF, 0, 0);
	omp_set_num_threads(threads);
	ok = equal_distributed(gamma, exchange(MPI_COMM_WORLD, 0, 0)) && ok;
	for(int groups : {0, 7, 16})
	{
		omp_set_num_threads(1);
		const auto serial = exchange(MPI_COMM_SELF, groups);
		omp_set_num_threads(threads);
		const auto part = exchange(MPI_COMM_WORLD, groups);
		ok = equal_distributed(serial, part) && ok;
	}
	int bad = !ok;
	MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if(rank==0) std::printf("ordered Hs (%d threads) %s\n", threads, bad ? "failed" : "passed");
	MPI_Finalize();
	return bad;
}
