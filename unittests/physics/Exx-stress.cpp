#include "RI/physics/Exx.h"
#include <complex>
#include <iostream>
#include <stdexcept>

namespace
{
void check(bool ok, int line)
{
	if(!ok)
	{
		std::cerr << "EXX stress check failed at line " << line << std::endl;
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
}
#define CHECK(expr) check((expr), __LINE__)

template<class Error, class F>
void expect_error(F f)
{
	try { f(); }
	catch(const Error &) { return; }
	CHECK(false);
}

template<class T>
void test(T scale)
{
	RI::Exx<int,int,3,T> exx;
	exx.set_parallel(MPI_COMM_WORLD, {{0,{0,0,0}}, {1,{1,0,0}}}, {}, {1,1,1});
	exx.set_symmetry(false, {});
	auto blocks = [](bool three, T value)
	{
		decltype(exx.Hs) result;
		for(int a=0; a<2; ++a)
			for(int b=0; b<2; ++b)
			{
				auto &block = result[a][{b,{0,0,0}}];
				block = three ? RI::Tensor<T>({1,1,1}) : RI::Tensor<T>({1,1});
				block.ptr()[0] = value * double(1+a+b);
			}
		return result;
	};
	exx.set_Cs(blocks(true, 1), 0);
	exx.set_Vs(blocks(false, 2), 0);
	exx.set_Ds(blocks(false, scale), 0);
	exx.set_Ds(blocks(false, 2.*scale), 0, "down");
	decltype(exx.dHRs) dc, dv;
	for(int i=0; i<3; ++i)
		for(int j=0; j<3; ++j)
		{
			dc[i][j] = blocks(true, 1+3*i+j);
			dv[i][j] = blocks(false, 2+i+3*j);
		}

	exx.set_dCRs(dc, 0);
	exx.set_dVRs(dv, 0);
	exx.cal_stress();
	const auto up = exx.stress;
	exx.cal_stress({"","","down","",""});
	const auto down = exx.stress;
	CHECK(up(0,0)!=T{} && down(0,0)!=up(0,0));
	exx.free_dCRs();
	exx.free_dVRs();
	const auto &pool = exx.lri.data_pool;
	const auto base = pool.size();
	for(int i=0; i<3; ++i)
		for(int j=0; j<3; ++j)
		{
			exx.set_dCR(i,j,dc[i][j],0);
			exx.set_dVR(i,j,dv[i][j],0);
			CHECK(exx.flag_finish.dCRs==(i==2 && j==2));
			CHECK(exx.flag_finish.dVRs==(i==2 && j==2));
		}
	exx.cal_stress();
	for(int i=0; i<3; ++i)
		for(int j=0; j<3; ++j)
			CHECK(exx.stress(i,j)==up(i,j));

	exx.set_dCRs(dc, 0, "other");
	exx.free_dCRs();
	CHECK(exx.flag_finish.dCRs);
	exx.free_dCRs("other");
	exx.free_dVRs();
	CHECK(!exx.flag_finish.dCRs && !exx.flag_finish.dVRs);
	exx.stress = RI::Tensor<T>();
	const std::array<std::string,5> names{"","","","c","v"};
	for(int i=0; i<3; ++i)
		for(int j=0; j<3; ++j)
		{
			exx.set_dCR(i,j,dc[0][0],0,"c");
			exx.set_dCR(i,j,dc[i][j],0,"c");
			expect_error<std::logic_error>([&]{ exx.cal_stress_component(i,j,names); });
			exx.set_dVR(i,j,dv[i][j],0,"v");
			CHECK(pool.size()==base+2);
			expect_error<std::logic_error>([&]{ exx.cal_stress_component(i,j); });
			exx.flag_save_result.dHRs = true;
			CHECK(exx.cal_stress_component(i,j,names)==up(i,j));
			CHECK(exx.stress(i,j)==up(i,j));
			int saved = !exx.dHRs[i][j].empty();
			MPI_Allreduce(MPI_IN_PLACE, &saved, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
			CHECK(saved);
			exx.flag_save_result.dHRs = false;
			if(i==0 && j==0)
				exx.stress = RI::Tensor<T>({1,2});
			CHECK(exx.cal_stress_component(i,j,{"","","down","c","v"})==down(i,j));
			CHECK(exx.stress(i,j)==down(i,j) && exx.dHRs[i][j].empty());
			exx.free_dCR(i,j,"c");
			exx.free_dCR(i,j,"c");
			CHECK(pool.size()==base+1);
			exx.free_dVR(i,j,"v");
			CHECK(pool.size()==base);
		}
	expect_error<std::out_of_range>([&]{ exx.set_dCR(3,0,{},0); });
	expect_error<std::out_of_range>([&]{ exx.set_dVR(0,3,{},0); });
	expect_error<std::out_of_range>([&]{ exx.free_dCR(0,3); });
	expect_error<std::out_of_range>([&]{ exx.free_dVR(3,0); });
	expect_error<std::out_of_range>([&]{ exx.cal_stress_component(3,0); });
	expect_error<std::out_of_range>([&]{ exx.cal_stress_component(0,3); });
}
}

int main(int argc, char **argv)
{
	int provided, rank, size;
	MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	test(1.);
	test(std::complex<double>(1.,0.5));
	if(!rank)
		std::cout << "EXX stress passed on " << size << " ranks" << std::endl;
	MPI_Finalize();
}
