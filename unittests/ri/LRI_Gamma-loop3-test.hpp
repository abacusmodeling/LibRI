// ===================
//  Author: Peize Lin
//  date: 2022.06.02
// ===================

#pragma once

#include"RI/ri/Label.h"
#include"RI/ri/Label_Tools.h"
#include"RI/ri/LRI_Gamma/LRI_Gamma.h"
#include"RI/global/MPI_Wrapper.h"

#include"unittests/print_stl.h"
#include"unittests/global/Tensor-test.h"

#include<cmath>
#include<complex>
#include<limits>
#include<stdexcept>
#include<vector>
#include<map>
#include<unordered_map>
#include<iostream>
#include<mpi.h>

#define FOR_ia012_ib012                                		\
	for(std::size_t ia0=0; ia0<Na0; ++ia0)                     	\
		for(std::size_t ia1=0; ia1<Na1; ++ia1)                 	\
			for(std::size_t ia2=0; ia2<Na2; ++ia2)             	\
				for(std::size_t ib0=0; ib0<Nb0; ++ib0)         	\
					for(std::size_t ib1=0; ib1<Nb1; ++ib1)     	\
						for(std::size_t ib2=0; ib2<Nb2; ++ib2)


namespace LRI_Gamma_Loop3_Test
{
	template<typename TA, typename Tdata, template<class...> class Map>
	class Parallel_LRI_test: public RI::Parallel_LRI_Gamma<TA,Tdata,Map>
	{
		void set_parallel(
			const MPI_Comm &mpi_comm_in,
			const std::vector<TA> &atoms,
			const std::set<RI::Label::Aab_Aab> &labels) override
		{
			this->mpi_comm = mpi_comm_in;
			const int Aa01=1, Ab01=2, Aa2=5, Ab2=6;

			for(const RI::Label::Aab_Aab &label : labels)
			{
				this->list_A[label].a01 = {Aa01};
				this->list_A[label].a2  = {Aa2};
				this->list_A[label].b01 = {Ab01};
				this->list_A[label].b2  = {Ab2};
			}
		}
	};

	template<typename Tdata>
	RI::Tensor<Tdata> init_tensor(const RI::Shape_Vector &shape)
	{
		RI::Tensor<Tdata> D(shape);
		for(std::size_t i=0; i<D.data->size(); ++i)
			(*D.data)[i] = i;
		return D;
	}


	template<typename Tdata, template<class...> class Map>
	void test_loop3(const RI::LRI_Cal_Mode cal_mode)
	{

		auto print_result = [](const std::string &label, const RI::Tensor<Tdata> &D1, const RI::Tensor<Tdata> &D2)
		{
			std::cout<<label<<"\t"<<(D1 - D2).norm(2)<<std::endl;
			//std::cout<<"@ "<<label<<std::endl;
			//std::cout<<D1<<std::endl;
			//std::cout<<D2<<std::endl<<std::endl;
		};

		const std::size_t Na0=2, Nb0=3, Na1=4, Nb1=5, Na2=6, Nb2=7;
		const int Aa01=1, Ab01=2, Aa2=5, Ab2=6;
		using T_Ds = Map<int, Map<int, RI::Tensor<Tdata>>>;
		std::unordered_map<RI::Label::ab, T_Ds> Ds_ab;
		Ds_ab.reserve(11);
		Ds_ab[RI::Label::ab::a][Aa01][Aa2] = init_tensor<Tdata>({Na0,Na1,Na2});
		Ds_ab[RI::Label::ab::b][Ab01][Ab2] = init_tensor<Tdata>({Nb0,Nb1,Nb2});
		Ds_ab[RI::Label::ab::a0b0][Aa01][Ab01] = init_tensor<Tdata>({Na0,Nb0});
		Ds_ab[RI::Label::ab::a0b1][Aa01][Ab01] = init_tensor<Tdata>({Na0,Nb1});
		Ds_ab[RI::Label::ab::a0b2][Aa01][Ab2] = init_tensor<Tdata>({Na0,Nb2});
		Ds_ab[RI::Label::ab::a1b0][Aa01][Ab01] = init_tensor<Tdata>({Na1,Nb0});
		Ds_ab[RI::Label::ab::a1b1][Aa01][Ab01] = init_tensor<Tdata>({Na1,Nb1});
		Ds_ab[RI::Label::ab::a1b2][Aa01][Ab2] = init_tensor<Tdata>({Na1,Nb2});
		Ds_ab[RI::Label::ab::a2b0][Aa2][Ab01] = init_tensor<Tdata>({Na2,Nb0});
		Ds_ab[RI::Label::ab::a2b1][Aa2][Ab01] = init_tensor<Tdata>({Na2,Nb1});
		Ds_ab[RI::Label::ab::a2b2][Aa2][Ab2] = init_tensor<Tdata>({Na2,Nb2});

		RI::LRI_Gamma<int,Tdata,Map> lri;
		lri.cal_mode = cal_mode;
		lri.parallel = std::make_shared<Parallel_LRI_test<int,Tdata,Map>>();
		lri.set_parallel( MPI_COMM_WORLD, {Aa01, Aa2, Ab01, Ab2}, RI::Global_Func::to_vector(RI::Label::array_ab_ab) );

		//for(const RI::Label::ab &label : RI::Label::array_ab)
		//	lri.set_tensors_map2(Ds_ab[label], {label});

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b0, RI::Label::ab::a1b1})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b0_a1b1}, Ds_result);
			RI::Tensor<Tdata> D_test({Na2,Nb2});
			FOR_ia012_ib012
				D_test(ia2,ib2) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b0][Aa01][Ab01](ia0,ib0)
					* Ds_ab[RI::Label::ab::a1b1][Aa01][Ab01](ia1,ib1)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b0_a1b1", Ds_result[Aa2][Ab2], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b1, RI::Label::ab::a1b0})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b1_a1b0}, Ds_result);
			RI::Tensor<Tdata> D_test({Na2,Nb2});
			FOR_ia012_ib012
				D_test(ia2,ib2) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b1][Aa01][Ab01](ia0,ib1)
					* Ds_ab[RI::Label::ab::a1b0][Aa01][Ab01](ia1,ib0)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b1_a1b0", Ds_result[Aa2][Ab2], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b0, RI::Label::ab::a2b1})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b0_a2b1}, Ds_result);
			RI::Tensor<Tdata> D_test({Na1,Nb2});
			FOR_ia012_ib012
				D_test(ia1,ib2) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b0][Aa01][Ab01](ia0,ib0)
					* Ds_ab[RI::Label::ab::a2b1][Aa2][Ab01](ia2,ib1)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b0_a2b1", Ds_result[Aa01][Ab2], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b1, RI::Label::ab::a2b0})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b1_a2b0}, Ds_result);
			RI::Tensor<Tdata> D_test({Na1,Nb2});
			FOR_ia012_ib012
				D_test(ia1,ib2) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b1][Aa01][Ab01](ia0,ib1)
					* Ds_ab[RI::Label::ab::a2b0][Aa2][Ab01](ia2,ib0)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b1_a2b0", Ds_result[Aa01][Ab2], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a1b0, RI::Label::ab::a2b1})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a1b0_a2b1}, Ds_result);
			RI::Tensor<Tdata> D_test({Na0,Nb2});
			FOR_ia012_ib012
				D_test(ia0,ib2) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a1b0][Aa01][Ab01](ia1,ib0)
					* Ds_ab[RI::Label::ab::a2b1][Aa2][Ab01](ia2,ib1)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a1b0_a2b1", Ds_result[Aa01][Ab2], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a1b1, RI::Label::ab::a2b0})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a1b1_a2b0}, Ds_result);
			RI::Tensor<Tdata> D_test({Na0,Nb2});
			FOR_ia012_ib012
				D_test(ia0,ib2) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a1b1][Aa01][Ab01](ia1,ib1)
					* Ds_ab[RI::Label::ab::a2b0][Aa2][Ab01](ia2,ib0)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a1b1_a2b0", Ds_result[Aa01][Ab2], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b0, RI::Label::ab::a1b2})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b0_a1b2}, Ds_result);
			RI::Tensor<Tdata> D_test({Na2,Nb1});
			FOR_ia012_ib012
				D_test(ia2,ib1) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b0][Aa01][Ab01](ia0,ib0)
					* Ds_ab[RI::Label::ab::a1b2][Aa01][Ab2](ia1,ib2)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b0_a1b2", Ds_result[Aa2][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b1, RI::Label::ab::a1b2})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b1_a1b2}, Ds_result);
			RI::Tensor<Tdata> D_test({Na2,Nb0});
			FOR_ia012_ib012
				D_test(ia2,ib0) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b1][Aa01][Ab01](ia0,ib1)
					* Ds_ab[RI::Label::ab::a1b2][Aa01][Ab2](ia1,ib2)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b1_a1b2", Ds_result[Aa2][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b2, RI::Label::ab::a1b0})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b2_a1b0}, Ds_result);
			RI::Tensor<Tdata> D_test({Na2,Nb1});
			FOR_ia012_ib012
				D_test(ia2,ib1) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b2][Aa01][Ab2](ia0,ib2)
					* Ds_ab[RI::Label::ab::a1b0][Aa01][Ab01](ia1,ib0)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b2_a1b0", Ds_result[Aa2][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b2, RI::Label::ab::a1b1})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b2_a1b1}, Ds_result);
			RI::Tensor<Tdata> D_test({Na2,Nb0});
			FOR_ia012_ib012
				D_test(ia2,ib0) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b2][Aa01][Ab2](ia0,ib2)
					* Ds_ab[RI::Label::ab::a1b1][Aa01][Ab01](ia1,ib1)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b2_a1b1", Ds_result[Aa2][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b0, RI::Label::ab::a2b2})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b0_a2b2}, Ds_result);
			RI::Tensor<Tdata> D_test({Na1,Nb1});
			FOR_ia012_ib012
				D_test(ia1,ib1) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b0][Aa01][Ab01](ia0,ib0)
					* Ds_ab[RI::Label::ab::a2b2][Aa2][Ab2](ia2,ib2)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b0_a2b2", Ds_result[Aa01][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b1, RI::Label::ab::a2b2})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b1_a2b2}, Ds_result);
			RI::Tensor<Tdata> D_test({Na1,Nb0});
			FOR_ia012_ib012
				D_test(ia1,ib0) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b1][Aa01][Ab01](ia0,ib1)
					* Ds_ab[RI::Label::ab::a2b2][Aa2][Ab2](ia2,ib2)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b1_a2b2", Ds_result[Aa01][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b2, RI::Label::ab::a2b0})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b2_a2b0}, Ds_result);
			RI::Tensor<Tdata> D_test({Na1,Nb1});
			FOR_ia012_ib012
				D_test(ia1,ib1) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b2][Aa01][Ab2](ia0,ib2)
					* Ds_ab[RI::Label::ab::a2b0][Aa2][Ab01](ia2,ib0)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b2_a2b0", Ds_result[Aa01][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a0b2, RI::Label::ab::a2b1})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a0b2_a2b1}, Ds_result);
			RI::Tensor<Tdata> D_test({Na1,Nb0});
			FOR_ia012_ib012
				D_test(ia1,ib0) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a0b2][Aa01][Ab2](ia0,ib2)
					* Ds_ab[RI::Label::ab::a2b1][Aa2][Ab01](ia2,ib1)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a0b2_a2b1", Ds_result[Aa01][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a1b0, RI::Label::ab::a2b2})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a1b0_a2b2}, Ds_result);
			RI::Tensor<Tdata> D_test({Na0,Nb1});
			FOR_ia012_ib012
				D_test(ia0,ib1) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a1b0][Aa01][Ab01](ia1,ib0)
					* Ds_ab[RI::Label::ab::a2b2][Aa2][Ab2](ia2,ib2)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a1b0_a2b2", Ds_result[Aa01][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a1b1, RI::Label::ab::a2b2})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a1b1_a2b2}, Ds_result);
			RI::Tensor<Tdata> D_test({Na0,Nb0});
			FOR_ia012_ib012
				D_test(ia0,ib0) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a1b1][Aa01][Ab01](ia1,ib1)
					* Ds_ab[RI::Label::ab::a2b2][Aa2][Ab2](ia2,ib2)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a1b1_a2b2", Ds_result[Aa01][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a1b2, RI::Label::ab::a2b0})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a1b2_a2b0}, Ds_result);
			RI::Tensor<Tdata> D_test({Na0,Nb1});
			FOR_ia012_ib012
				D_test(ia0,ib1) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a1b2][Aa01][Ab2](ia1,ib2)
					* Ds_ab[RI::Label::ab::a2b0][Aa2][Ab01](ia2,ib0)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a1b2_a2b0", Ds_result[Aa01][Ab01], D_test);
		}

		{
			lri.data_ab_name.clear();	lri.data_pool.clear();
			for(const RI::Label::ab &label : {RI::Label::ab::a, RI::Label::ab::b, RI::Label::ab::a1b2, RI::Label::ab::a2b1})
				lri.set_tensors_map2(Ds_ab[label], {label});
			T_Ds Ds_result;
			lri.cal_loop3({RI::Label::ab_ab::a1b2_a2b1}, Ds_result);
			RI::Tensor<Tdata> D_test({Na0,Nb0});
			FOR_ia012_ib012
				D_test(ia0,ib0) +=
					Ds_ab[RI::Label::ab::a][Aa01][Aa2](ia0,ia1,ia2)
					* Ds_ab[RI::Label::ab::a1b2][Aa01][Ab2](ia1,ib2)
					* Ds_ab[RI::Label::ab::a2b1][Aa2][Ab01](ia2,ib1)
					* Ds_ab[RI::Label::ab::b][Ab01][Ab2](ib0,ib1,ib2);
			print_result("a1b2_a2b1", Ds_result[Aa01][Ab01], D_test);
		}
	}


	template<typename Tdata>
	void run()
	{
		const std::vector<RI::LRI_Cal_Mode> cal_modes = {
			RI::LRI_Cal_Mode::CPU,
			RI::LRI_Cal_Mode::CPU_fine_grained_lock,
		  #ifdef __GPU_RI
			RI::LRI_Cal_Mode::GPU,
		  #endif
		};
		for(const RI::LRI_Cal_Mode cal_mode: cal_modes)
		{
			test_loop3<Tdata,std::map>(cal_mode);
			test_loop3<Tdata,std::unordered_map>(cal_mode);
		}
	}

	template<typename Tdata>
	void main(int argc, char *argv[])
	{
		int mpi_init_provide;
		MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &mpi_init_provide);
		run<Tdata>();
		MPI_Finalize();
	}

}

#undef FOR_ia012_ib012
