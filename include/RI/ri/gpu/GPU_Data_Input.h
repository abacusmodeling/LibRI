// =================================
//  Author: Laiyuan Yang, Peize Lin
//  date: 2026.01.01
// =================================

#pragma once

#ifdef __GPU_RI

#include "../../global/gpu/GPU_Backend.h"
#include "GPU_Data_Pack.h"
#include "../../global/Tensor.h"

#include <omp.h>
#include <type_traits>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <vector>

namespace RI
{

namespace GPU_Data
{

template<typename TA, typename TAC, typename Tdata_CPU>
class Input
{
  public:
	GPU_Backend::Queue queue_ = nullptr;
	using Tdata_GPU = GPU_Backend::Type_to_GPU<Tdata_CPU>;
	using Same_data_layout = std::integral_constant<
		bool,
		sizeof(Tdata_CPU)==sizeof(Tdata_GPU) && alignof(Tdata_CPU)==alignof(Tdata_GPU)>;

	Input()
	{
		const int threads = omp_get_max_threads();
		this->h_data.resize(threads);
		this->tensor_insert.resize(threads, false);
		this->planned_size.resize(threads, 0);
		this->pending.resize(threads);
	}

	const Pack & insert(const TA &Aa, const TAC &Ab, const Tensor<Tdata_CPU> &tensor)
	{
		Pack &pack = this->ptrList[Aa][Ab];
		if(!pack.exist)
		{
			const int thread = omp_get_thread_num();
			const std::size_t count = tensor.shape.get_shape_all();
			const std::size_t available = this->h_data[thread].max_size() - this->planned_size[thread];
			if (count > available)
				throw std::length_error("GPU input packing exceeds vector maximum size");
			pack.pos = this->planned_size[thread];
			this->planned_size[thread] += count;
			pack.exist = true;
			this->tensor_insert[thread] = true;
			pack.shape = tensor.shape;
			pack.thread_num = thread;
		}
		else
		{
			this->tensor_insert[omp_get_thread_num()] = false;
		}
		this->h_array.push_back(pack);
		return pack;
	}

	void insert_data(const Tensor<Tdata_CPU> &tensor)
	{
		const int thread_num = omp_get_thread_num();
		if(this->tensor_insert[thread_num])
			this->pending[thread_num].push_back(tensor);
	}

	// Registration retains shared payload ownership instead of copying values.
	// Keep payloads unchanged until this call, after registration threads join.
	// upload() calls it automatically; repeated calls without new input are safe.
	void prepare_host_data()
	{
		const int threads = static_cast<int>(this->h_data.size());
		// Allocate outside the parallel region so allocation failures propagate.
		for (int thread = 0; thread < threads; ++thread)
			this->h_data[thread].reserve(this->planned_size[thread]);

		#pragma omp parallel for schedule(static)
		for (int thread = 0; thread < threads; ++thread)
		{
			const Same_data_layout layout;
			for (const Tensor<Tdata_CPU>& tensor : this->pending[thread])
				insert_data_impl(this->h_data[thread], tensor, layout);
			this->pending[thread].clear();
		}
	}

	// 将对应的 C, V, D 放在 d_Cs, d_Vs, d_Ds 上
	void upload(GPU_Backend::Queue queue)
	{
		this->prepare_host_data();
		this->queue_ = queue;
		std::vector<std::size_t> h_data_begin(this->h_data.size()+1, 0);
		for(std::size_t i=1; i<h_data_begin.size(); ++i)
			h_data_begin[i] = h_data_begin[i-1] + this->h_data[i-1].size();

		GPU_Backend::allocate(&this->d_data, h_data_begin.back(), queue);
		for(std::size_t i=0; i<this->h_data.size(); ++i)
			GPU_Backend::upload(
				this->h_data[i].size(), this->h_data[i].data(),
				this->d_data+h_data_begin[i], queue);

		const std::size_t batchCount = this->h_array.size();
		std::vector<Tdata_GPU*> d_array_(batchCount);							// 记录每个batch的 d_data 指针（CPU）
		for(std::size_t i=0; i<batchCount; ++i)
			d_array_[i] = this->d_data + this->h_array[i].pos + h_data_begin[this->h_array[i].thread_num];
		GPU_Backend::allocate(&this->d_array, batchCount, queue);
		GPU_Backend::upload(batchCount, d_array_.data(), this->d_array, queue);
	}

	~Input()
	{
		GPU_Backend::free(this->d_data, this->queue_);
		GPU_Backend::free(this->d_array, this->queue_);
	}

  private:
	std::vector<std::size_t> planned_size;
	std::vector<std::vector<Tensor<Tdata_CPU>>> pending;

	static void insert_data_impl(
		std::vector<Tdata_GPU> &h_data,
		const Tensor<Tdata_CPU> &tensor,
		std::true_type)
	{
		const std::size_t size = tensor.shape.get_shape_all();
		if (size == 0)
			return;
		const Tdata_CPU* begin = tensor.ptr();
		const Tdata_CPU* end = begin + size;
		h_data.insert(h_data.end(), begin, end);
	}

	static void insert_data_impl(
		std::vector<Tdata_GPU> &h_data,
		const Tensor<Tdata_CPU> &tensor,
		std::false_type)
	{
		const std::size_t size = tensor.shape.get_shape_all();
		if (size == 0)
			return;
		h_data.resize(h_data.size() + size);
		const auto ptr_dest = h_data.end() - size;
		const auto ptr_src = tensor.ptr();
		for(std::size_t i=0; i<size; ++i)
			ptr_dest[i] = GPU_Backend::data_to_GPU(ptr_src[i]);
	}

  public:
	std::vector<std::vector<Tdata_GPU>> h_data;		// 存储数据（CPU）
	Tdata_GPU *d_data = nullptr;					// 存储数据（GPU）
	Tdata_GPU **d_array = nullptr;					// 记录每个batch的 d_data 指针（GPU）
	std::vector<Pack> h_array;					// 记录每个batch的Pack
	std::map<TA, std::map<TAC, Pack>> ptrList;	// 记录每个原子对的Pack
	std::vector<unsigned char> tensor_insert;			// 记录是否当前张量需要insert_data
};

}

}

#endif
