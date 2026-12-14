# ===================
#  Author: Peize Lin
#  date: 2023.08.17
# ===================

import textwrap
import numpy as np

class judge_fix_Error(Exception):
	def __init__(self, error):
		Exception.__init__(self, error)

def generate_cal(Txy, Tx, Ty, file):
	def judge_fix(T, sub):
		size = len(sub)
		if T[:size] == sub:
			return "prefix",T[size:]
		elif T[-size:] == sub:
			return "suffix", T[:-size]
		else:
			raise judge_fix_Error(f"T={T}, sub={sub}")

	contraction = sorted(list(set(Tx + Ty) - set(Txy)))
	fix_x, remain_x = judge_fix(Tx, contraction)
	fix_y, remain_y = judge_fix(Ty, contraction)
	fix_xy, remain_xy = judge_fix(Txy, remain_x)
	assert(fix_xy=="prefix")
	assert(remain_xy == remain_y)

	def get_index(T, fix, remain):
		if fix=="prefix":
			return np.arange(0,len(T),1)[-len(remain):]
		elif fix=="suffix":
			return np.arange(0,len(T),1)[:len(remain)]
	xr = get_index(Tx, fix_x, remain_x)
	yr = get_index(Ty, fix_y, remain_y)
	if fix_x=="prefix":
		con_x = np.arange(0,len(Tx),1)[:len(contraction)]
	elif fix_x=="suffix":
		con_x = np.arange(0,len(Tx),1)[-len(contraction):]

	name = "_".join("".join(t) for t in (Txy, Tx, Ty))
	dims = ", ".join(f"T{s[0]}.shape[{s[1]}]" for s in Txy)
	args = "const Tensor<Tdata> &Tx, const Tensor<Tdata> &Ty"
	# Only the three-index intermediates are repeatedly overwritten in
	# the contraction loops. Keep the existing value-returning interface.
	reuse = len(Txy)==3
	if reuse:
		signature = f"void {name}_into({args}, Tensor<Tdata> &Txy)"
		allocate = f"""assert(&Txy!=&Tx && &Txy!=&Ty);
		const Shape_Vector shape{{{dims}}};
		if(Txy.data.use_count()!=1 || Txy.data->size()!=shape.get_shape_all())
			Txy = Tensor<Tdata>(shape);
		else
			Txy.shape = shape;"""
	else:
		signature = f"Tensor<Tdata> {name}({args})"
		allocate = f"Tensor<Tdata> Txy({{{dims}}});"
	indentation = 1
	content = textwrap.indent(textwrap.dedent(f"""\
		// Txy({",".join(Txy)}) = Tx({",".join(Tx)}) * Ty({",".join(Ty)})
		template<typename Tdata>
		{signature}
		{{
			assert(Tx.shape.size()=={len(Tx)});
			assert(Ty.shape.size()=={len(Ty)});
		"""),"\t"*indentation)
	content += "\t\t" + allocate + "\n"
	content += textwrap.indent(textwrap.dedent(f"""\
			Blas_Interface::gemm(
				{"'T'" if fix_x=="prefix" else "'N'"}, {"'N'" if fix_y=="prefix" else "'T'"},
				{" * ".join([f"Tx.shape[{i}]" for i in xr])},
				{" * ".join([f"Ty.shape[{i}]" for i in yr])},
				{" * ".join([f"Tx.shape[{i}]" for i in con_x])},
				Tdata(1.0), Tx.ptr(), Ty.ptr(),
				Tdata(0.0), Txy.ptr());
		"""),"\t"*(indentation+1))
	if reuse:
		content += textwrap.indent(textwrap.dedent(f"""\
			}}

			template<typename Tdata>
			Tensor<Tdata> {name}({args})
			{{
				Tensor<Tdata> Txy;
				{name}_into(Tx, Ty, Txy);
			"""),"\t"*indentation)
	content += "\t\treturn Txy;\n\t}\n"
	file.write(content)
