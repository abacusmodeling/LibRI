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
#include "../../parallel/Parallel_LRI_Equally.h"
#include "../RI_Tools.h"
#include "../../global/Global_Func-2.h"
#include "../Filter_Atom.h"
#ifdef __GPU_RI
#include "../gpu/GPU_Resident_Options.h"
#endif

#include <mpi.h>
#include <array>
#include <vector>
#include <map>
#include <unordered_map>
#include <memory>
#include <functional>

namespace RI
{

#ifdef __GPU_RI
template<typename TA, typename TC, typename Tdata>
struct Gpu_LR_Plan_Cache;
namespace GPU_Data { template<typename TA, typename TAC, typename Tdata> class Resident_Blocks; }
#endif

template<typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
class LRI
{
public:
	using TC = std::array<Tcell,Ndim>;
	using TAC = std::pair<TA,TC>;
	using Tdata_real = Global_Func::To_Real_t<Tdata>;
	using Tatom_pos = std::array<double,Ndim>;		// tmp

	LRI();

	//template<typename Tatom_pos>
	void set_parallel(
		const MPI_Comm &mpi_comm_in,
		const std::map<TA,Tatom_pos> &atoms_pos,
		const std::array<Tatom_pos,Ndim> &latvec,
		const std::array<Tcell,Ndim> &period_in,
		const std::vector<Label::ab_ab> &labels_all_in);

	void set_tensors_map2(
		const std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_local,
		const std::vector<Label::ab> &label_list,
		const std::map<std::string, double> &para_in = {},
		const std::string &save_name_in = "default");
			// para:
			//     "flag_period",      true
			//     "flag_comm",        mpi_comm size > 1
			//     "flag_filter",      true
			//     "threshold_filter", 0.0
			// save_name:              Label_Tools::get_name(label)
	void free_tensors_map2(
		const std::string &save_name);

	LRI_Cal_Mode cal_mode = LRI_Cal_Mode::CPU;

	void cal_loop3(
		const std::vector<Label::ab_ab> &labels,
		std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_result,
		const Tdata fac_add_Ds = Tdata(1.0));

	void cal_loop3_CPU(
		const std::vector<Label::ab_ab> &labels,
		std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_result,
		const Tdata fac_add_Ds = Tdata(1.0));

	void cal_loop3_CPU_fine_grained_lock(
		const std::vector<Label::ab_ab> &labels,
		std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_result,
		const Tdata fac_add_Ds = Tdata(1.0));

	#ifdef __GPU_RI
  private:
	// Caches symbolic GEMM batch layouts; tensor values are recopied every call.
	std::shared_ptr<Gpu_LR_Plan_Cache<TA, TC, Tdata>> gpu_lr_plan_cache;
	// Owns device copies only for explicitly named geometry-fixed input packs.
	std::shared_ptr<GPU_Data::Resident_Blocks<TA, TAC, Tdata>> gpu_resident_blocks;
	GPU_Resident_Options gpu_resident_options;
	// Detach shared resident values before replacing/freeing an input, without MPI collectives.
	void invalidate_gpu_resident_data(const std::string &save_name);
  public:
	// Configure named geometry-tensor residency; changes invalidate dependent GPU layouts.
	void set_gpu_resident_options(const GPU_Resident_Options &options);
	void cal_loop3_GPU(
		const std::vector<Label::ab_ab> &labels,
		std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_result,
		const Tdata fac_add_Ds = Tdata(1.0));
	#endif

public:		// private:
	std::shared_ptr<Parallel_LRI<TA,Tcell,Ndim,Tdata>>
		parallel = std::make_shared<Parallel_LRI_Equally<TA,Tcell,Ndim,Tdata>>();
	std::unordered_map< Label::ab, RI_Tools::T_filter_func<Tdata> >
		filter_funcs;
	std::shared_ptr<Filter_Atom<TA,TAC>> filter_atom = std::make_shared<Filter_Atom<TA,TAC>>();

public:		// private:
	TC period;
	MPI_Comm mpi_comm = MPI_COMM_NULL;
	std::map<std::string, Data_Pack<TA,TAC,Tdata,std::map>> data_pool;
	std::unordered_map<Label::ab, std::string> data_ab_name;
};

}

#include "LRI.hpp"
#include "LRI-set.hpp"
#include "LRI-cal_loop3_CPU.hpp"
#include "LRI-cal_loop3_CPU_fine_grained_lock.hpp"

#ifdef __GPU_RI
#include "LRI-cal_loop3_GPU.hpp"
#endif
