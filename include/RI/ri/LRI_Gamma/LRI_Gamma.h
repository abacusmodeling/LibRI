// ===================
//  Author: Peize Lin
//  date: 2022.06.02
// ===================

#pragma once

#include "../LRI_Cal_Tools.h"
#include "../LRI_Cal_Mode.h"
#include "../Label.h"
#include "../../global/Tensor.h"
#include "../Data_Pack.h"
#include "../../parallel/Parallel_LRI_Gamma.h"
#include "../RI_Tools.h"
#include "../../global/Global_Func-2.h"
#include "../Filter_Atom.h"
#ifdef __GPU_RI
#include "../gpu/GPU_Loop3.h"
#endif

#include <mpi.h>
#include <array>
#include <vector>
#include <map>
#include <unordered_map>
#include <memory>

namespace RI
{

// Map selects the storage of every tensor table, including contraction temporaries.
template<typename TA, typename Tdata, template<class...> class Map>
class LRI_Gamma
{
public:
	using TAC = TA;
	using Tdata_real = Global_Func::To_Real_t<Tdata>;

	LRI_Gamma();

	void set_parallel(
		const MPI_Comm &mpi_comm_in,
		const std::vector<TA> &atoms,
		const std::vector<Label::ab_ab> &labels_all_in);

	void set_tensors_map2(
		const Map<TA, Map<TAC, Tensor<Tdata>>> &Ds_local,
		const std::vector<Label::ab> &label_list,
		const std::map<std::string, double> &para_in = {},
		const std::string &save_name_in = "default");
			// para:
			//     "flag_comm",        mpi_comm size > 1
			//     "flag_filter",      true
			//     "threshold_filter", 0.0
			// save_name:              Label_Tools::get_name(label)
	void free_tensors_map2(
		const std::string &save_name);

	LRI_Cal_Mode cal_mode = LRI_Cal_Mode::CPU;

	void cal_loop3(
		const std::vector<Label::ab_ab> &labels,
		Map<TA, Map<TAC, Tensor<Tdata>>> &Ds_result,
		const Tdata fac_add_Ds = Tdata(1.0));

	void cal_loop3_CPU(
		const std::vector<Label::ab_ab> &labels,
		Map<TA, Map<TAC, Tensor<Tdata>>> &Ds_result,
		const Tdata fac_add_Ds = Tdata(1.0));

	void cal_loop3_CPU_fine_grained_lock(
		const std::vector<Label::ab_ab> &labels,
		Map<TA, Map<TAC, Tensor<Tdata>>> &Ds_result,
		const Tdata fac_add_Ds = Tdata(1.0));

	#ifdef __GPU_RI
  private:
	// The empty period is a cache tag only. Tensor keys contain no cell.
	GPU_Loop3<TA, std::array<int,0>, Tdata, TAC, Map> gpu_loop3;
  public:
	// Configure geometry-fixed tensor packs. Batch layouts are reused automatically.
	void set_gpu_resident_options(const GPU_Resident_Options &options)
	{
		gpu_loop3.set_options(options);
	}
	void cal_loop3_GPU(
		const std::vector<Label::ab_ab> &labels,
		Map<TA, Map<TAC, Tensor<Tdata>>> &Ds_result,
		const Tdata fac_add_Ds = Tdata(1.0));
	#endif

public:		// private:
	std::shared_ptr<Parallel_LRI_Gamma<TA,Tdata,Map>>
		parallel = std::make_shared<Parallel_LRI_Gamma<TA,Tdata,Map>>();
	std::unordered_map< Label::ab, RI_Tools::T_filter_func<Tdata> >
		filter_funcs;
	std::shared_ptr<Filter_Atom<TA,TAC>> filter_atom = std::make_shared<Filter_Atom<TA,TAC>>();

public:		// private:
	MPI_Comm mpi_comm = MPI_COMM_NULL;
	std::map<std::string, Data_Pack<TA,TAC,Tdata,Map>> data_pool;
	std::unordered_map<Label::ab, std::string> data_ab_name;
};

}

#include "LRI_Gamma.hpp"
#include "LRI_Gamma-set.hpp"
#include "LRI_Gamma-cal_loop3_CPU.hpp"
#include "LRI_Gamma-cal_loop3_CPU_fine_grained_lock.hpp"

#ifdef __GPU_RI
#include "LRI_Gamma-cal_loop3_GPU.hpp"
#endif
