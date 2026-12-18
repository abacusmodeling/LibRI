// ===================
//  Author: Peize Lin
//  date: 2021.10.31
// ===================

#pragma once

#include <vector>
#include <functional>
#include "Cereal_Types.h"

#include "Shape_Vector.h"
#include "Global_Func-2.h"
#include <memory>
#include <vector>
#include <valarray>
#include <initializer_list>
#include <cassert>
#include <stdexcept>

// Attention: Unless using t2=t1.copy() explicitly, t2 and t1 share the same memory for all t2=t1, t2(t1), ...

namespace RI
{

template<typename T>
class Tensor
{
public:
	Shape_Vector shape;
	std::shared_ptr<std::valarray<T>> data=nullptr;

	explicit inline Tensor (const Shape_Vector &shape_in);
	explicit inline Tensor (const Shape_Vector &shape_in, std::shared_ptr<std::valarray<T>> data_in);

	// An external view. owner must keep all count elements alive and stationary.
	// data remains null; use ptr(), size(), or operator() to read either storage kind.
	static Tensor from_external(const Shape_Vector &shape_in,
		const std::shared_ptr<const void> &owner, T *values, std::size_t count);

	Tensor()=default;
	Tensor(const Tensor<T> &t_in)=default;
	Tensor(Tensor<T> &&t_in)=default;
	Tensor<T> &operator=(const Tensor<T> &t_in)=default;
	Tensor<T> &operator=(Tensor<T> &&t_in)=default;

	inline Tensor reshape (const Shape_Vector &shape_in) const;

	Tensor copy() const;

	inline T& operator() (const std::size_t i0) const;
	inline T& operator() (const std::size_t i0, const std::size_t i1) const;
	inline T& operator() (const std::size_t i0, const std::size_t i1, const std::size_t i2) const;
	inline T& operator() (const std::size_t i0, const std::size_t i1, const std::size_t i2, const std::size_t i3) const;

	Tensor transpose() const;
	Tensor dagger() const;
	Tensor conjugate() const;

	// ||d||_p = (|d_1|^p+|d_2|^p+...)^{1/p}
	// if(p==std::numeric_limits<double>::max())    ||d||_max = max_i |d_i|
	Global_Func::To_Real_t<T> norm(const double p) const;

	T* ptr() const;
	std::size_t size() const { return shape.empty() ? 0 : shape.get_shape_all(); }
	bool uses_external_storage() const
	{
		return external_data_.get() != nullptr || external_data_.use_count() != 0;
	}

	bool empty() const { return shape.empty(); }

	Tensor & operator += (const Tensor &t);
	Tensor & operator -= (const Tensor &t);
	Tensor operator-() const;

	template <class Archive> void serialize(Archive &ar)
	{
		// Keep the existing private-storage wire format. Never silently omit a view's values.
		if (uses_external_storage())
			throw std::logic_error("External Tensor storage cannot be serialized; call copy() explicitly.");
		ar(shape, data);
	}

	// Deprecated. Using shape.get_shape_all() instead
	std::size_t get_shape_all() const { return this->shape.get_shape_all(); }

private:
	// An aliasing shared_ptr retains the caller's owner without owning/deleting values itself.
	std::shared_ptr<T> external_data_;
};


template<typename T>
extern Tensor<T> operator+ (const Tensor<T> &t1, const Tensor<T> &t2);
template<typename T>
extern Tensor<T> operator- (const Tensor<T> &t1, const Tensor<T> &t2);

template<typename T>
extern Tensor<T> operator* (const Tensor<T> &t1, const Tensor<T> &t2);
template<typename T>
extern Tensor<T> operator* (const T &t1, const Tensor<T> &t2);
template<typename T>
extern Tensor<T> operator* (const Tensor<T> &t1, const T &t2);


namespace Global_Func
{
	template< typename Tout, typename Tin >
	Tensor<Tout> convert(const Tensor<Tin> &t);
}


template<typename T, std::size_t N0>
extern Tensor<T> to_Tensor(const std::array<T,N0> &a);
template<typename T, std::size_t N0, std::size_t N1>
extern Tensor<T> to_Tensor(const std::array<std::array<T,N1>,N0> &a);
template<typename T, std::size_t N0, std::size_t N1, std::size_t N2>
extern Tensor<T> to_Tensor(const std::array<std::array<std::array<T,N2>,N1>,N0> &a);
template<typename T, std::size_t N0, std::size_t N1, std::size_t N2, std::size_t N3>
extern Tensor<T> to_Tensor(const std::array<std::array<std::array<std::array<T,N3>,N2>,N1>,N0> &a);

template<typename Tout, typename Tin, std::size_t N0>
extern Tensor<Tout> to_Tensor(const std::array<Tin,N0> &a);
template<typename Tout, typename Tin, std::size_t N0, std::size_t N1>
extern Tensor<Tout> to_Tensor(const std::array<std::array<Tin,N1>,N0> &a);
template<typename Tout, typename Tin, std::size_t N0, std::size_t N1, std::size_t N2>
extern Tensor<Tout> to_Tensor(const std::array<std::array<std::array<Tin,N2>,N1>,N0> &a);
template<typename Tout, typename Tin, std::size_t N0, std::size_t N1, std::size_t N2, std::size_t N3>
extern Tensor<Tout> to_Tensor(const std::array<std::array<std::array<std::array<Tin,N3>,N2>,N1>,N0> &a);

template<typename T, std::size_t N0>
extern std::array<T,N0> to_array(const Tensor<T> &t);
template<typename T, std::size_t N0, std::size_t N1>
extern std::array<std::array<T,N1>,N0> to_array(const Tensor<T> &t);
template<typename T, std::size_t N0, std::size_t N1, std::size_t N2>
extern std::array<std::array<std::array<T,N2>,N1>,N0> to_array(const Tensor<T> &t);
template<typename T, std::size_t N0, std::size_t N1, std::size_t N2, std::size_t N3>
extern std::array<std::array<std::array<std::array<T,N3>,N2>,N1>,N0> to_array(const Tensor<T> &t);
}

#include "Blas_Interface-Tensor.h"
