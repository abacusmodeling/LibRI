#pragma once

#ifdef __GPU_RI

#include "GPU_LR_Batch_Plan.h"
#include "GPU_Resident_Blocks.h"
#include "GPU_Resident_Options.h"
#include "../Filter_Atom.h"
#include "../LRI_Cal_Tools.h"
#include <algorithm>
#include <omp.h>
#include <typeinfo>

namespace RI
{

// Periodic and Gamma contractions have the same GEMMs. Tools maps each atom
// pair to its tensor key; the cache keeps keys in that native representation.
template<typename TA, typename TC, typename Tdata, typename TAC, template<class...> class Map>
class GPU_Loop3
{
	using Plan = Gpu_LR_Plan_Cache<TA, TC, Tdata, TAC, Map>;
	using Case_Plan = Gpu_LR_Case_Plan<TA, TAC, Tdata, Map>;
	using Matrix_Map = typename Case_Plan::Matrix_Map;
	using Resident = GPU_Data::Resident_Blocks<TA, TAC, Tdata>;
	using Resident_Map = typename Resident::Block_Map;

	std::shared_ptr<Plan> plan;
	std::shared_ptr<Resident> resident;
	GPU_Resident_Options options;

  public:
	void reset()
	{
		plan.reset();
		resident.reset();
	}

	void set_options(const GPU_Resident_Options &next)
	{
		gpu_resident_budget_bytes(next.budget_gib);
		if(options.enabled == next.enabled && options.data_names == next.data_names
		   && options.budget_gib == next.budget_gib) return;
		options = next;
		reset();
	}

	// Copies may share unchanged C/V. Detach numerical data on replacement,
	// keeping the context shared since owner counts may differ between ranks.
	void invalidate(const std::string &name)
	{
		if(!resident || !options.data_names.count(name)) return;
		if(resident.use_count() > 1)
			resident = std::make_shared<Resident>(*resident);
		else
			resident->invalidate(name);
	}

	// Accumulate fac * loop3(Ca, Cb, V, D) into the caller's atom blocks.
	template<class Engine, class Tools>
	void run(const Engine &lri, const TC &period, const Tools &tools,
	         const std::vector<Label::ab_ab> &labels, Matrix_Map &Ds_result, Tdata fac_add_Ds);

  private:
	// Rebuild symbolic layouts only if the distribution or block structure
	// changed. Custom filters may change independently, so bypass them here.
	template<class Engine>
	bool prepare_layouts(const Engine &lri, const TC &period)
	{
		if(!plan) plan = std::make_shared<Plan>();
		if(typeid(*lri.filter_atom) != typeid(Filter_Atom<TA, TAC>)) return false;
		const int threads = omp_get_max_threads();
		if(plan->communicator != lri.mpi_comm ||
		   !plan->matches(period, threads, lri.data_ab_name, lri.parallel->list_A, lri.data_pool, !options.enabled))
		{
			plan->capture(period, threads, lri.data_ab_name, lri.parallel->list_A, lri.data_pool);
			plan->communicator = lri.mpi_comm;
		}
		return true;
	}

	// Creating a GPU context is collective. Keep the allocation context of
	// cached GEMM dimensions alive regardless of each rank's layout hits.
	std::shared_ptr<GPU_Backend::Context> execution_context(const MPI_Comm &comm)
	{
		std::shared_ptr<GPU_Backend::Context> context;
		if(options.enabled && !options.data_names.empty())
		{
			if(!resident)
				resident = std::make_shared<Resident>(comm, gpu_resident_budget_bytes(options.budget_gib));
			context = resident->context_owner();
		}
		else
			context = std::make_shared<GPU_Backend::Context>(comm);

		if(!plan->dimension_context || plan->dimension_communicator != comm)
		{
			plan->dimension_context = context;
			plan->dimension_communicator = comm;
		}
		return context;
	}

	const Resident_Map *resident_for(const std::string &name, int variant, const Matrix_Map &source)
	{
		if(!resident || !options.data_names.count(name)) return nullptr;
		return resident->ensure(name, variant, source);
	}
};

}

#include "GPU_Loop3.hpp"
#endif
