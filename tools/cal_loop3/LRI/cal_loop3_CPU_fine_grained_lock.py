# ===================
#  Author: Peize Lin
#  date: 2026.08.22
# ===================

import textwrap

get_D_a = lambda a : "tools.get_Ds_ab(Label::ab::a, Aa01, Aa2)" \
					if a=="a0a1a2" else "Global_Func::find(Ds_a_transpose, Aa01, Aa2)"
get_D_b = lambda b : "tools.get_Ds_ab(Label::ab::b, Ab01, Ab2)" \
					if b=="b0b1b2" else "Global_Func::find(Ds_b_transpose, Ab01.first, TAC{Ab2.first, (Ab2.second-Ab01.second)%this->period})"

split_tensor = lambda lst: [lst[i:i+2] for i in range(0, len(lst), 2)]

def tensor_multiply(foruma):
	prod, mulx, muly = foruma.split()[::2]
	spl = lambda lst: [lst[i:i+2] for i in range(0, len(lst), 2)]

def get_ab(formulas):
	for formula in formulas:
		prod_name, mulx_name, muly_name = formula.split()[::2]
		for D in (mulx_name, muly_name):
			if D in ["a0a1a2", "a1a0a2"]:
				a = D
			elif D in ["b0b1b2", "b1b0b2"]:
				b = D
	return a,b

def get_func(formula):
	prod_name, mulx_name, muly_name = formula.split()[::2]
	prod_split = split_tensor(prod_name)
	mulx_split = split_tensor(mulx_name)
	muly_split = split_tensor(muly_name)
	alphabet = "abcdefg"
	prod_func = [None]*len(prod_split)
	mulx_func = [None]*len(mulx_split)
	muly_func = [None]*len(muly_split)

	# 2, 1, 4 = get_equal([x0,x1,a,b,c,d,x6,...], [y0,a,b,c,d,y5,...])
	def get_equal(mulx_split, muly_split):
		for ix,ux in enumerate(mulx_split):
			for iy,uy in enumerate(muly_split):
				if ux==uy:
					for i in range(1,100):
						if ix+i==len(mulx_split) or iy+i==len(muly_split) or mulx_split[ix+i]!=muly_split[iy+i]:
							return ix,iy,i
	index_x, index_y, index_len = get_equal(mulx_split, muly_split)

	for iz1,ix in enumerate(list(range(0, index_x)) + list(range(index_x+index_len, len(mulx_split)))):
		mulx_func[ix] = prod_func[iz1] = f"x{ix}"
	for iz2,iy in enumerate(list(range(0, index_y)) + list(range(index_y+index_len, len(muly_split)))):
		muly_func[iy] = prod_func[iz1+iz2+1] = f"y{iy}"
	for i in range(0, index_len):
		mulx_func[index_x+i] = muly_func[index_y+i] = alphabet[i]
	return "_".join([
		"".join(prod_func),
		"".join(mulx_func),
		"".join(muly_func)])


def get_call(formula, other, scratch=None):
	prod_name, mulx_name, muly_name = formula.split()[::2]
	func = get_func(formula)
	def get_D(name):
		if len(split_tensor(name)) == 2:
			return name
		elif name in ["a0a1a2", "a1a0a2"]:
			return "a"
		elif name in ["b0b1b2", "b1b0b2"]:
			return "b"
		else:
			return other
	args = f"D_{get_D(mulx_name)}, D_{get_D(muly_name)}"
	return f"{func}_into({args}, {scratch})" if scratch else f"{func}({args})"



def content_a01b01_a01b01(ab_ab, formulas):
	a01b01 = ab_ab.split("_")
	a, b = get_ab(formulas)
	content = textwrap.indent(textwrap.dedent(f"""\
		case Label::ab_ab::{ab_ab}:
		{{
			Tensor<Tdata> D_tmp1, D_tmp2;
			const std::vector<TA >  list_Aa01 = LRI_Cal_Aux::filter_list_map( LRI_Cal_Aux::filter_list_map(
				list_Aa01_Da,
				data_wrapper(Label::ab::{a01b01[0]}).Ds_ab ),
				data_wrapper(Label::ab::{a01b01[1]}).Ds_ab );
			const std::vector<TAC> &list_Aa2 =
				list_Aa2_Da;
			const std::vector<TAC>  list_Ab01 = LRI_Cal_Aux::filter_list_set( LRI_Cal_Aux::filter_list_set(
				list_Ab01_Db,
				data_wrapper(Label::ab::{a01b01[0]}).index_Ds_ab[0]),
				data_wrapper(Label::ab::{a01b01[1]}).index_Ds_ab[0]);
			const std::vector<TAC> &list_Ab2 =
				list_Ab2_Db;

			const auto compute_pair = [&](const TAC &Aa2, const TAC &Ab01, Row &Ds_result_fixed) {{
				if(this->filter_atom->filter_for2(label,Aa2,Ab01)) return;
				// D_mul = D_a * D_{a01b01[0]} * D_{a01b01[1]}
				// Build only if a retained output uses this intermediate.
				Tensor<Tdata> D_mul;

				// D_result = D_mul * D_b
				for(const TAC &Ab2 : list_Ab2)
				{{
					if(!relative_b.empty() && !relative_b.count({{Ab2.first,(Ab2.second-Aa2.second)%this->period}}))	continue;
					if(this->filter_atom->filter_for32(label,Aa2,Ab01,Ab2))	continue;
					const Tensor<Tdata> &D_b = {get_D_b(b)};
					if(D_b.empty())	continue;
					if(D_mul.empty())
					{{
						for(const TA &Aa01 : list_Aa01)
						{{
							if(this->filter_atom->filter_for31(label,Aa2,Ab01,Aa01))	continue;
							const Tensor<Tdata> &D_a = {get_D_a(a)};
							if(D_a.empty())	continue;
							const Tensor<Tdata> &D_{a01b01[0]} = tools.get_Ds_ab(Label::ab::{a01b01[0]}, Aa01, Ab01);
							if(D_{a01b01[0]}.empty())	continue;
							const Tensor<Tdata> &D_{a01b01[1]} = tools.get_Ds_ab(Label::ab::{a01b01[1]}, Aa01, Ab01);
							if(D_{a01b01[1]}.empty())	continue;

							// {formulas[0]}
							Tensor_Multiply::{get_call(formulas[0],None,"D_tmp1")};
							// {formulas[1]}
							Tensor_Multiply::{get_call(formulas[1],"tmp1","D_tmp2")};
							LRI_Cal_Aux::add_Ds(std::move(D_tmp2), D_mul);
						}}
						if(D_mul.empty())	break;
					}}
					// {formulas[2]}
					Tensor<Tdata> D_tmp3 = Tensor_Multiply::{get_call(formulas[2],"mul")};
					LRI_Cal_Aux::add_Ds(std::move(D_tmp3), Ds_result_fixed[Ab2]);
				}}
			}};
			if(queued)
			{{
				#pragma omp for collapse(2) schedule(dynamic,1) nowait
				for(std::size_t i=0; i<list_Aa2.size(); ++i)
					for(std::size_t j=0; j<list_Ab01.size(); ++j)
					{{
						const auto &Aa2 = list_Aa2[i];
						if(this->filter_atom->filter_for1(label,Aa2)) continue;
						auto &entry = slots[(k*width+i)*width+j];
						entry.origin = Aa2;
						compute_pair(Aa2, list_Ab01[j], entry.values);
					}}
				break;
			}}
			#pragma omp for ordered schedule(static,1)
			for(std::size_t ia2=0; ia2<list_Aa2.size(); ++ia2)
			{{
				const TAC &Aa2 = list_Aa2[ia2];
				if(this->filter_atom->filter_for1(label,Aa2))	continue;
				std::map<TAC,Tensor<Tdata>> Ds_result_fixed;

				for(std::size_t ib01=0; ib01<list_Ab01.size(); ++ib01)
				{{
					const TAC &Ab01 = list_Ab01[ib01];
					compute_pair(Aa2, Ab01, Ds_result_fixed);
				}} // end for Ab01

				auto translated = LRI_Cal_Aux::Ds_translate(std::move(Ds_result_fixed), Aa2.second, this->period);
				#pragma omp ordered
				{{
					if(!translated.empty())
						LRI_Cal_Aux::add_Ds(std::move(translated), (blocks ? blocks->at(Aa2) : Ds_result)[Aa2.first], fac_add_Ds);
				}}
			}} // end for Ab2
		}} break; // end case {ab_ab}
		"""),
		"\t"*4)
	return content



def content_a01b01_a01b2(ab_ab, formulas):
	ab_ab_tmp = ab_ab.split("_")
	a01b01 = [i for i in ab_ab_tmp if not "2" in i][0]
	a01b2 = [i for i in ab_ab_tmp if "2" in i][0]
	a, b = get_ab(formulas)
	content = textwrap.indent(textwrap.dedent(f"""\
		case Label::ab_ab::{ab_ab}:
		{{
			Tensor<Tdata> D_tmp1;
			const std::vector<TA >  list_Aa01 = LRI_Cal_Aux::filter_list_map( LRI_Cal_Aux::filter_list_map(
				list_Aa01_Da,
				data_wrapper(Label::ab::{a01b01}).Ds_ab ),
				data_wrapper(Label::ab::{a01b2}).Ds_ab );
			const std::vector<TAC> &list_Aa2 =
				list_Aa2_Da;
			const std::vector<TAC>  list_Ab01 = LRI_Cal_Aux::filter_list_set(
				list_Ab01_Db,
				data_wrapper(Label::ab::{a01b01}).index_Ds_ab[0]);
			const std::vector<TAC>  list_Ab2 = LRI_Cal_Aux::filter_list_set(
				list_Ab2_Db,
				data_wrapper(Label::ab::{a01b2}).index_Ds_ab[0]);

			const auto compute_pair = [&](const TAC &Ab01, const TA &Aa01, Row &Ds_result_fixed) {{
				if(this->filter_atom->filter_for2(label,Ab01,Aa01)) return;
				const Tensor<Tdata> &D_{a01b01} = tools.get_Ds_ab(Label::ab::{a01b01}, Aa01, Ab01);
				if(D_{a01b01}.empty()) return;
				// D_mul = D_b * D_{a01b2}
				// Build only if a retained output uses this intermediate.
				Tensor<Tdata> D_mul;

				// D_result = D_mul * D_a * D_{a01b01}
				Tensor<Tdata> D_tmp2;
				for(const TAC &Aa2 : list_Aa2)
				{{
					if(!relative_b.empty() && !relative_b.count({{Ab01.first,(Ab01.second-Aa2.second)%this->period}}))	continue;
					if(this->filter_atom->filter_for32(label,Ab01,Aa01,Aa2))	continue;
					const Tensor<Tdata> &D_a = {get_D_a(a)};
					if(D_a.empty())	continue;
					if(D_mul.empty())
					{{
						for(const TAC &Ab2 : list_Ab2)
						{{
							if(this->filter_atom->filter_for31(label,Ab01,Aa01,Ab2))	continue;
							const Tensor<Tdata> &D_b = {get_D_b(b)};
							if(D_b.empty())	continue;
							const Tensor<Tdata> &D_{a01b2} = tools.get_Ds_ab(Label::ab::{a01b2}, Aa01, Ab2);
							if(D_{a01b2}.empty())	continue;

							// {formulas[0]}
							Tensor_Multiply::{get_call(formulas[0],None,"D_tmp1")};
							LRI_Cal_Aux::add_Ds(std::move(D_tmp1), D_mul);
						}}
						if(D_mul.empty())	break;
					}}
					// {formulas[1]}
					if(D_tmp2.empty())
						D_tmp2 = Tensor_Multiply::{get_call(formulas[1],"mul")};
					// {formulas[2]}
					Tensor<Tdata> D_tmp3 = Tensor_Multiply::{get_call(formulas[2],"tmp2")};
					LRI_Cal_Aux::add_Ds(std::move(D_tmp3), Ds_result_fixed[Aa2]);
				}}
			}};
			if(queued)
			{{
				#pragma omp for collapse(2) schedule(dynamic,1) nowait
				for(std::size_t i=0; i<list_Ab01.size(); ++i)
					for(std::size_t j=0; j<list_Aa01.size(); ++j)
					{{
						const auto &Ab01 = list_Ab01[i];
						if(this->filter_atom->filter_for1(label,Ab01)) continue;
						auto &entry = slots[(k*width+i)*width+j];
						entry.origin = Ab01;
						compute_pair(Ab01, list_Aa01[j], entry.values);
					}}
				break;
			}}
			#pragma omp for ordered schedule(static,1)
			for(std::size_t ib01=0; ib01<list_Ab01.size(); ++ib01)
			{{
				const TAC &Ab01 = list_Ab01[ib01];
				if(this->filter_atom->filter_for1(label,Ab01))	continue;
				std::map<TAC,Tensor<Tdata>> Ds_result_fixed;

				for(std::size_t ia01=0; ia01<list_Aa01.size(); ++ia01)
				{{
					const TA &Aa01 = list_Aa01[ia01];
					compute_pair(Ab01, Aa01, Ds_result_fixed);
				}} // end for Aa01

				auto exchanged = LRI_Cal_Aux::Ds_exchange(std::move(Ds_result_fixed), Ab01, this->period);
				#pragma omp ordered
				LRI_Cal_Aux::add_Ds(std::move(exchanged), blocks ? blocks->at(Ab01) : Ds_result, fac_add_Ds);
			}} // end for Ab01
		}} break; // end case {ab_ab}
		"""),
		"\t"*4)
	return content



def content_a01b01_a2b01(ab_ab, formulas):
	ab_ab_tmp = ab_ab.split("_")
	a01b01 = [i for i in ab_ab_tmp if not "2" in i][0]
	a2b01 = [i for i in ab_ab_tmp if "2" in i][0]
	a, b = get_ab(formulas)
	content = textwrap.indent(textwrap.dedent(f"""\
		case Label::ab_ab::{ab_ab}:
		{{
			Tensor<Tdata> D_tmp1;
			const std::vector<TA >  list_Aa01 = LRI_Cal_Aux::filter_list_map(
				list_Aa01_Da,
				data_wrapper(Label::ab::{a01b01}).Ds_ab );
			const std::vector<TAC>  list_Aa2 = LRI_Cal_Aux::filter_list_map(
				list_Aa2_Da,
				data_wrapper(Label::ab::{a2b01}).Ds_ab );
			const std::vector<TAC>  list_Ab01 = LRI_Cal_Aux::filter_list_set( LRI_Cal_Aux::filter_list_set(
				list_Ab01_Db,
				data_wrapper(Label::ab::{a01b01}).index_Ds_ab[0]),
				data_wrapper(Label::ab::{a2b01}).index_Ds_ab[0]);
			const std::vector<TAC> &list_Ab2 =
				list_Ab2_Db;

			const auto compute_pair = [&](const TA &Aa01, const TAC &Ab01, Row &Ds_result_fixed) {{
				if(this->filter_atom->filter_for2(label,Aa01,Ab01)) return;
				const Tensor<Tdata> &D_{a01b01} = tools.get_Ds_ab(Label::ab::{a01b01}, Aa01, Ab01);
				if(D_{a01b01}.empty()) return;
				// D_mul = D_a * D_{a2b01}
				// Build only if a retained output uses this intermediate.
				Tensor<Tdata> D_mul;

				// D_result = D_mul * D_{a01b01} * D_b
				Tensor<Tdata> D_tmp2;
				for(const TAC &Ab2 : list_Ab2)
				{{
					if(this->filter_atom->filter_for32(label,Aa01,Ab01,Ab2))	continue;
					const Tensor<Tdata> &D_b = {get_D_b(b)};
					if(D_b.empty())	continue;
					if(D_mul.empty())
					{{
						for(const TAC &Aa2 : list_Aa2)
						{{
							if(this->filter_atom->filter_for31(label,Aa01,Ab01,Aa2))	continue;
							const Tensor<Tdata> &D_a = {get_D_a(a)};
							if(D_a.empty())	continue;
							const Tensor<Tdata> &D_{a2b01} = tools.get_Ds_ab(Label::ab::{a2b01}, Aa2, Ab01);
							if(D_{a2b01}.empty())	continue;

							// {formulas[0]}
							Tensor_Multiply::{get_call(formulas[0],None,"D_tmp1")};
							LRI_Cal_Aux::add_Ds(std::move(D_tmp1), D_mul);
						}}
						if(D_mul.empty())	break;
					}}

					// {formulas[1]}
					if(D_tmp2.empty())
						D_tmp2 = Tensor_Multiply::{get_call(formulas[1],"mul")};
					// {formulas[2]}
					Tensor<Tdata> D_tmp3 = Tensor_Multiply::{get_call(formulas[2],"tmp2")};
					LRI_Cal_Aux::add_Ds(std::move(D_tmp3), Ds_result_fixed[Ab2]);
				}}
			}};
			if(queued)
			{{
				#pragma omp for collapse(2) schedule(dynamic,1) nowait
				for(std::size_t i=0; i<list_Aa01.size(); ++i)
					for(std::size_t j=0; j<list_Ab01.size(); ++j)
					{{
						const auto &Aa01 = list_Aa01[i];
						if(this->filter_atom->filter_for1(label,Aa01)) continue;
						auto &entry = slots[(k*width+i)*width+j];
						entry.origin = TAC{{Aa01,{{}}}};
						compute_pair(Aa01, list_Ab01[j], entry.values);
					}}
				break;
			}}
			const std::size_t n_b = list_Ab01.size();
			const std::size_t n_pairs = list_Aa01.size() * n_b;
			#pragma omp for ordered schedule(static,1)
			for(std::size_t pair=0; pair<n_pairs; ++pair)
			{{
				const std::size_t ia01 = pair / n_b;
				const std::size_t ib01 = pair % n_b;
				const TA &Aa01 = list_Aa01[ia01];
				if(this->filter_atom->filter_for1(label,Aa01))	continue;
				const TAC &Ab01 = list_Ab01[ib01];
				Row Ds_result_fixed;
				compute_pair(Aa01, Ab01, Ds_result_fixed);
				if(Ds_result_fixed.empty()) continue;
				#pragma omp ordered
				{{
					if(!Ds_result_fixed.empty())
						LRI_Cal_Aux::add_Ds(std::move(Ds_result_fixed), (blocks ? blocks->at(Ab01) : Ds_result)[Aa01], fac_add_Ds);
				}}
			}} // end for physical pair
		}} break; // end case {ab_ab}
		"""),
		"\t"*4)
	return content



def content_a01b01_a2b2(ab_ab, formulas):
	ab_ab_tmp = ab_ab.split("_")
	a01b01 = [i for i in ab_ab_tmp if not "2" in i][0]
	a, b = get_ab(formulas)
	response = """\

			// The response has many independent output cells per left atom.
			// Compute a bounded batch of shared intermediates. Parallelize the
			// second pass over outputs, summing the batch in Ab2 order.
			const std::size_t threads = omp_get_num_threads();
			if(threads>=3 && list_Ab01.size()>=2*threads && list_Ab2.size()>=threads
				&& this->parallel->list_A.at(Label_Tools::to_Aab_Aab(label)).whole_outputs)
			{
				const std::size_t batch = threads;
				for(const TA &Aa01 : list_Aa01)
				{
					if(this->filter_atom->filter_for1(label,Aa01))	continue;
					#pragma omp single
					{
						response_terms.resize(batch);
						response_targets.resize(list_Ab01.size());
						auto row = Ds_result.find(Aa01);
						if(row!=Ds_result.end())
							for(std::size_t j=0; j<list_Ab01.size(); ++j)
							{
								auto it = row->second.find(list_Ab01[j]);
								if(it!=row->second.end()) response_targets[j] = std::move(it->second);
							}
					}
					for(std::size_t start=0; start<list_Ab2.size(); start+=batch)
					{
						const auto count = std::min(batch, list_Ab2.size()-start);
						#pragma omp for schedule(static,1)
						for(std::size_t pos=0; pos<count; ++pos)
						{
							auto &D_mul = response_terms[pos];
							D_mul = Tensor<Tdata>();
							const TAC &Ab2 = list_Ab2[start+pos];
							if(this->filter_atom->filter_for2(label,Aa01,Ab2))	continue;
							bool used = false;
							for(const TAC &Ab01 : list_Ab01)
							{
								if(this->filter_atom->filter_for32(label,Aa01,Ab2,Ab01))	continue;
								if(tools.get_Ds_ab(Label::ab::b, Ab01, Ab2).empty())	continue;
								if(tools.get_Ds_ab(Label::ab::a1b1, Aa01, Ab01).empty())	continue;
								used = true;
								break;
							}
							if(!used)	continue;
							for(const TAC &Aa2 : list_Aa2)
							{
								if(this->filter_atom->filter_for31(label,Aa01,Ab2,Aa2))	continue;
								const Tensor<Tdata> &D_a = tools.get_Ds_ab(Label::ab::a, Aa01, Aa2);
								if(D_a.empty())	continue;
								const Tensor<Tdata> &D_a2b2 = tools.get_Ds_ab(Label::ab::a2b2, Aa2, Ab2);
								if(D_a2b2.empty())	continue;
								Tensor_Multiply::x1y0y1_ax1_y0y1a_into(D_a2b2, D_a, D_tmp1);
								LRI_Cal_Aux::add_Ds(std::move(D_tmp1), D_mul);
							}
						}
						#pragma omp for schedule(static,1)
						for(std::size_t j=0; j<list_Ab01.size(); ++j)
						{
							const TAC &Ab01 = list_Ab01[j];
							const Tensor<Tdata> &D_a1b1 = tools.get_Ds_ab(Label::ab::a1b1, Aa01, Ab01);
							if(D_a1b1.empty())	continue;
							for(std::size_t pos=0; pos<count; ++pos)
							{
								const auto &D_mul = response_terms[pos];
								if(D_mul.empty())	continue;
								const TAC &Ab2 = list_Ab2[start+pos];
								if(this->filter_atom->filter_for32(label,Aa01,Ab2,Ab01))	continue;
								const Tensor<Tdata> &D_b = tools.get_Ds_ab(Label::ab::b, Ab01, Ab2);
								if(D_b.empty())	continue;
								Tensor_Multiply::x1y0y1_ax1_y0y1a_into(D_a1b1, D_mul, D_tmp2);
								Tensor<Tdata> D_tmp3 = Tensor_Multiply::x2y0_abx2_y0ab(D_tmp2, D_b);
								LRI_Cal_Aux::add_Ds(std::move(D_tmp3), response_targets[j], fac_add_Ds);
							}
						}
					}
					#pragma omp single
					{
						// Keep the map sparse when all contributions were screened out.
						for(std::size_t j=0; j<list_Ab01.size(); ++j)
							if(!response_targets[j].empty())
								Ds_result[Aa01][list_Ab01[j]] = std::move(response_targets[j]);
						response_targets.clear();
					}
				}
				#pragma omp single
				{ response_terms.clear(); }
				break;
			}
""" if ab_ab == "a1b1_a2b2" else ""
	content = textwrap.indent(textwrap.dedent(f"""\
		case Label::ab_ab::{ab_ab}:
		{{
			Tensor<Tdata> D_tmp1, D_tmp2;
			const std::vector<TA >  list_Aa01 = LRI_Cal_Aux::filter_list_map(
				list_Aa01_Da,
				data_wrapper(Label::ab::{a01b01}).Ds_ab );
			const std::vector<TAC>  list_Aa2 = LRI_Cal_Aux::filter_list_map(
				list_Aa2_Da,
				data_wrapper(Label::ab::a2b2).Ds_ab );
			const std::vector<TAC>  list_Ab01 = LRI_Cal_Aux::filter_list_set(
				list_Ab01_Db,
				data_wrapper(Label::ab::{a01b01}).index_Ds_ab[0]);
			const std::vector<TAC>  list_Ab2 = LRI_Cal_Aux::filter_list_set(
				list_Ab2_Db,
				data_wrapper(Label::ab::a2b2).index_Ds_ab[0]);

{response}			const auto compute_pair = [&](const TA &Aa01, const TAC &Ab2, Row &Ds_result_fixed) {{
				if(this->filter_atom->filter_for2(label,Aa01,Ab2)) return;
				// D_mul = D_a * D_a2b2
				// Build only if a retained output uses this intermediate.
				Tensor<Tdata> D_mul;

				// D_result = D_mul * D_{a01b01} * D_b
				for(const TAC &Ab01 : list_Ab01)
				{{
					if(this->filter_atom->filter_for32(label,Aa01,Ab2,Ab01))	continue;
					const Tensor<Tdata> &D_b = {get_D_b(b)};
					if(D_b.empty())	continue;
					const Tensor<Tdata> &D_{a01b01} = tools.get_Ds_ab(Label::ab::{a01b01}, Aa01, Ab01);
					if(D_{a01b01}.empty())	continue;
					if(D_mul.empty())
					{{
						for(const TAC &Aa2 : list_Aa2)
						{{
							if(this->filter_atom->filter_for31(label,Aa01,Ab2,Aa2))	continue;
							const Tensor<Tdata> &D_a = {get_D_a(a)};
							if(D_a.empty())	continue;
							const Tensor<Tdata> &D_a2b2 = tools.get_Ds_ab(Label::ab::a2b2, Aa2, Ab2);
							if(D_a2b2.empty())	continue;

							// {formulas[0]}
							Tensor_Multiply::{get_call(formulas[0],None,"D_tmp1")};
							LRI_Cal_Aux::add_Ds(std::move(D_tmp1), D_mul);
						}}
						if(D_mul.empty())	break;
					}}

					// {formulas[1]}
					Tensor_Multiply::{get_call(formulas[1],"mul","D_tmp2")};
					// {formulas[2]}
					Tensor<Tdata> D_tmp3 = Tensor_Multiply::{get_call(formulas[2],"tmp2")};
					LRI_Cal_Aux::add_Ds(std::move(D_tmp3), Ds_result_fixed[Ab01]);
				}}
			}};
			if(queued)
			{{
				#pragma omp for collapse(2) schedule(dynamic,1) nowait
				for(std::size_t i=0; i<list_Aa01.size(); ++i)
					for(std::size_t j=0; j<list_Ab2.size(); ++j)
					{{
						const auto &Aa01 = list_Aa01[i];
						if(this->filter_atom->filter_for1(label,Aa01)) continue;
						auto &entry = slots[(k*width+i)*width+j];
						entry.origin = TAC{{Aa01,{{}}}};
						compute_pair(Aa01, list_Ab2[j], entry.values);
					}}
				break;
			}}
			const std::size_t n_b = list_Ab2.size();
			const std::size_t n_pairs = list_Aa01.size() * n_b;
			#pragma omp for ordered schedule(static,1)
			for(std::size_t pair=0; pair<n_pairs; ++pair)
			{{
				const std::size_t ia01 = pair / n_b;
				const std::size_t ib2 = pair % n_b;
				const TA &Aa01 = list_Aa01[ia01];
				if(this->filter_atom->filter_for1(label,Aa01))	continue;
				const TAC &Ab2 = list_Ab2[ib2];
				Row Ds_result_fixed;
				compute_pair(Aa01, Ab2, Ds_result_fixed);
				if(Ds_result_fixed.empty()) continue;
				#pragma omp ordered
				{{
					if(!Ds_result_fixed.empty())
						LRI_Cal_Aux::add_Ds(std::move(Ds_result_fixed), (blocks ? blocks->at(Ab2) : Ds_result)[Aa01], fac_add_Ds);
				}}
			}} // end for physical pair
		}} break; // end case {ab_ab}
		"""),
		"\t"*4)
	return content



def content_a01b2_a2b01(ab_ab, formulas):
	ab_ab_tmp = ab_ab.split("_")
	a01b2 = [i for i in ab_ab_tmp if "b2" in i][0]
	a2b01 = [i for i in ab_ab_tmp if "a2" in i][0]
	a, b = get_ab(formulas)
	content = textwrap.indent(textwrap.dedent(f"""\
		case Label::ab_ab::{ab_ab}:
		{{
			Tensor<Tdata> D_tmp1, D_tmp2;
			const std::vector<TA >  list_Aa01 = LRI_Cal_Aux::filter_list_map(
				list_Aa01_Da,
				data_wrapper(Label::ab::{a01b2}).Ds_ab );
			const std::vector<TAC> &list_Aa2 = LRI_Cal_Aux::filter_list_map(
				list_Aa2_Da,
				data_wrapper(Label::ab::{a2b01}).Ds_ab );
			const std::vector<TAC>  list_Ab01 = LRI_Cal_Aux::filter_list_set(
				list_Ab01_Db,
				data_wrapper(Label::ab::{a2b01}).index_Ds_ab[0]);
			const std::vector<TAC>  list_Ab2 = LRI_Cal_Aux::filter_list_set(
				list_Ab2_Db,
				data_wrapper(Label::ab::{a01b2}).index_Ds_ab[0]);

			const std::size_t n_b = list_Ab01.size();
			const std::size_t n_pairs = list_Aa01.size() * n_b;
			#pragma omp for schedule(dynamic,1)
			for(std::size_t pair=0; pair<n_pairs; ++pair)
			{{
				const std::size_t ia01 = pair / n_b;
				const std::size_t ib01 = pair % n_b;
				const TA &Aa01 = list_Aa01[ia01];
				if(this->filter_atom->filter_for1(label,Aa01))	continue;
				const TAC &Ab01 = list_Ab01[ib01];
				if(this->filter_atom->filter_for2(label,Aa01,Ab01))	continue;
				// D_mul1 = D_b * D_{a01b2}
				Tensor<Tdata> D_mul1;
				for(const TAC &Ab2 : list_Ab2)
				{{
					if(this->filter_atom->filter_for31(label,Aa01,Ab01,Ab2))	continue;
					const Tensor<Tdata> &D_b = {get_D_b(b)};
					if(D_b.empty())	continue;
					const Tensor<Tdata> &D_{a01b2} = tools.get_Ds_ab(Label::ab::{a01b2}, Aa01, Ab2);
					if(D_{a01b2}.empty())	continue;

					// {formulas[0]}
					Tensor_Multiply::{get_call(formulas[0],None,"D_tmp1")};
					LRI_Cal_Aux::add_Ds(std::move(D_tmp1), D_mul1);
				}}
				if(D_mul1.empty())	continue;

				// D_mul2 = D_{a2b01} * D_a
				Tensor<Tdata> D_mul2;
				for(const TAC &Aa2 : list_Aa2)
				{{
					if(this->filter_atom->filter_for32(label,Aa01,Ab01,Aa2))	continue;
					const Tensor<Tdata> &D_a = {get_D_a(a)};
					if(D_a.empty())	continue;
					const Tensor<Tdata> &D_{a2b01} = tools.get_Ds_ab(Label::ab::{a2b01}, Aa2, Ab01);
					if(D_{a2b01}.empty())	continue;
					// {formulas[1]}
					Tensor_Multiply::{get_call(formulas[1],None,"D_tmp2")};
					LRI_Cal_Aux::add_Ds(std::move(D_tmp2), D_mul2);
				}}
				if(D_mul2.empty())	continue;

				// D_result = D_mul2 * D_mul1
				// {formulas[2]}
				Tensor<Tdata> D_mul3 = Tensor_Multiply::{get_func(formulas[2])}(D_mul2, D_mul1);
				if(queued)
				{{
					auto &entry = slots[(k*width+ia01)*width+ib01];
					entry.origin.first = Aa01;
					entry.values.emplace(Ab01, std::move(D_mul3));
				}}
				else
				{{
					#pragma omp critical(libri_unique_output_insert)
					LRI_Cal_Aux::add_Ds(std::move(D_mul3), Ds_result[Aa01][Ab01], fac_add_Ds);
				}}
			}} // end for physical pair
		}} break; // end case {ab_ab}
		"""),
		"\t"*4)
	return content



def content_prefix():
	content = textwrap.dedent("""\
		// ===================
		//  Author: Peize Lin
		//  date: 2026.08.22
		// ===================

		// This file is automatically generated from tools/cal_loop3/LRI/cal_loop3_CPU_fine_grained_lock.py

		#pragma once

		#include "LRI.h"
		#include "../LRI_Cal_Aux.h"
		#include "../../global/Array_Operator.h"
		#include "../../global/Tensor_Multiply.h"

		#include <limits>
		#include <stdexcept>
		#include <omp.h>
		#if defined(__MKL_RI) || defined(LIBRI_LOCAL_MKL)
		#include <mkl_service.h>
		#endif

		namespace RI
		{

		template<typename TA, typename Tcell, std::size_t Ndim, typename Tdata>
		void LRI<TA,Tcell,Ndim,Tdata>::cal_loop3_CPU_fine_grained_lock(
			const std::vector<Label::ab_ab> &labels,
			std::map<TA, std::map<TAC, Tensor<Tdata>>> &Ds_result,
			const Tdata fac_add_Ds,
			CellBlocks *blocks)
		{
			using namespace Array_Operator;

			const Data_Pack_Wrapper<TA,TAC,Tdata,std::map> data_wrapper(this->data_pool, this->data_ab_name);
			const LRI_Cal_Tools<TA,TC,Tdata,std::map> tools(this->period, this->data_pool, this->data_ab_name);

			std::map<TA, std::map<TAC, Tensor<Tdata>>> Ds_a_transpose, Ds_b_transpose;
			std::tie(Ds_a_transpose, Ds_b_transpose) = tools.cal_Ds_transpose(labels);

			const int requested = this->parallel->contraction_threads;
			const int workers = requested>0 ? requested : omp_get_max_threads();

			// icpx 2026.2 can crash when collapsing loops containing ordered or
			// critical regions. Flatten those pairs in row-major order instead.
			// Filtering only removes entries. Check the bounds before entering OpenMP.
			for(const auto label : labels)
			{
				const auto &axes = this->parallel->list_A.at(Label_Tools::to_Aab_Aab(label));
				if(!axes.a01.empty() && std::max(axes.b01.size(), axes.b2.size())
					> std::numeric_limits<std::size_t>::max() / axes.a01.size())
					throw std::overflow_error("LibRI contraction pair count overflow");
			}

			// Multiply independent physical tasks in parallel. Commit in iteration order so
			// their grouping and additions are independent of thread count and timing.

			// With only a few atoms an entire oxygen row, for example, can
			// dominate one thread. Schedule the two outer axes together without
			// a wait between labels. Keep only two-index results. A given slot
			// belongs to one (label, outer, inner) triplet, never to a thread.
			using Row = std::map<TAC,Tensor<Tdata>>;
			constexpr std::size_t width = 4;
			struct Contribution
			{
				TAC origin{};
				Row values;
			};
			const auto few_pairs = [&] {
				if(blocks || workers<2 || labels.size()>4) return false;
				for(const auto length : this->period)
					if(length!=1) return false;
				for(const auto label : labels)
				{
					const auto &axes = this->parallel->list_A.at(Label_Tools::to_Aab_Aab(label));
					if(!axes.whole_outputs || axes.a01.size()>width || axes.a2.size()>width ||
						axes.b01.size()>width || axes.b2.size()>width) return false;
				}
				// At most 32 MiB of queued values, excluding scratch. A slot has
				// one result per remaining atom at most. Bound its two free axes
				// independently of the size of the contracted (possibly auxiliary) one.
				std::size_t largest[2][3]{};
				for(int s=0; s<2; ++s)
					for(const auto &row : data_wrapper(s==0 ? Label::ab::a : Label::ab::b).Ds_ab)
						for(const auto &cell : row.second)
						{
							if(cell.second.shape.size()!=3) return false;
							for(std::size_t k=0; k<3; ++k)
							{
								const std::size_t n = cell.second.shape[k];
								if(n>1024) return false;
								largest[s][k] = std::max(largest[s][k], n);
							}
						}
				std::size_t bytes = 0;
				for(const auto label : labels)
				{
					const auto &axes = this->parallel->list_A.at(Label_Tools::to_Aab_Aab(label));
					const std::size_t n = std::max({axes.a01.size(), axes.a2.size(), axes.b01.size(), axes.b2.size()});
					bytes += n*n*n * largest[0][Label_Tools::get_unused_a(label)]
						* largest[1][Label_Tools::get_unused_b(label)] * sizeof(Tdata);
					if(bytes>32u*1024u*1024u) return false;
				}
				return true;
			};
			const bool queued = few_pairs();
			std::vector<Contribution> slots(queued ? width*width*labels.size() : 0);

			std::vector<Tensor<Tdata>> response_terms;
			std::vector<Tensor<Tdata>> response_targets;
			#pragma omp parallel num_threads(workers)
			{
				// Set and restore the local MKL preference on each worker, including
				// the primary. A process-wide change can perturb concurrent callers.
			  #ifdef __MKL_RI
				const int old_mkl = mkl_set_num_threads_local(1);
			  #elif defined(LIBRI_LOCAL_MKL)
				const int old_mkl = requested>0 ? mkl_set_num_threads_local(1) : -1;
			  #endif
				for(std::size_t k=0; k<labels.size(); ++k)
				{
					const auto label = labels[k];
					const std::vector<TA>  list_Aa01_Da = LRI_Cal_Aux::filter_list_map( this->parallel->list_A.at(Label_Tools::to_Aab_Aab(label)).a01, data_wrapper(Label::ab::a).Ds_ab );
					const std::vector<TAC> list_Ab01_Db = LRI_Cal_Aux::filter_list_map( this->parallel->list_A.at(Label_Tools::to_Aab_Aab(label)).b01, data_wrapper(Label::ab::b).Ds_ab );
					const std::vector<TAC> list_Aa2_Da  = LRI_Cal_Aux::filter_list_set( this->parallel->list_A.at(Label_Tools::to_Aab_Aab(label)).a2,  data_wrapper(Label::ab::a).index_Ds_ab[0] );
					const std::vector<TAC> list_Ab2_Db  = LRI_Cal_Aux::filter_list_set( this->parallel->list_A.at(Label_Tools::to_Aab_Aab(label)).b2,  data_wrapper(Label::ab::b).index_Ds_ab[0] );
					const auto &relative_b = this->parallel->list_A.at(Label_Tools::to_Aab_Aab(label)).relative_b;
					switch(label)
					{
		""")
	return content




def content_suffix():
	content = textwrap.dedent("""\
						default:
							throw std::invalid_argument(std::string(__FILE__)+std::to_string(__LINE__));
					} // end switch(label)
				} // end for label

			  #if defined(__MKL_RI) || defined(LIBRI_LOCAL_MKL)
				if(old_mkl>=0) mkl_set_num_threads_local(old_mkl);
			  #endif
			} // end #pragma omp parallel

			// Replay the same row boundaries and scale factors as the streaming
			// implementation. Only the first two families sum a whole row before
			// scaling. The other families add each product directly to the output.
			if(queued)
				for(std::size_t k=0; k<labels.size(); ++k)
				{
					const auto family = Label_Tools::to_Aab_Aab(labels[k]);
					const bool translate = family==Label::Aab_Aab::a01b01_a01b01;
					const bool exchange = family==Label::Aab_Aab::a01b01_a01b2;
					for(std::size_t i=0; i<width; ++i)
					{
						Row sum;
						TAC origin{};
						for(std::size_t j=0; j<width; ++j)
						{
							auto &entry = slots[(k*width+i)*width+j];
							if(entry.values.empty()) continue;
							origin = entry.origin;
							if(translate || exchange)
								LRI_Cal_Aux::add_Ds(std::move(entry.values), sum);
							else
								LRI_Cal_Aux::add_Ds(std::move(entry.values), Ds_result[origin.first], fac_add_Ds);
						}
						if(sum.empty()) continue;
						if(exchange)
							LRI_Cal_Aux::add_Ds(LRI_Cal_Aux::Ds_exchange(std::move(sum), origin, this->period),
								Ds_result, fac_add_Ds);
						else
							LRI_Cal_Aux::add_Ds(LRI_Cal_Aux::Ds_translate(std::move(sum), origin.second, this->period),
								Ds_result[origin.first], fac_add_Ds);
					}
				}

			LRI_Cal_Aux::destroy_Ds_result(Ds_result);

		}	// end LRI::cal_loop3()

		}	// end namespace RI
		""")
	return content




def print_all():

	a01b01_a01b01 = {
		"a0b0_a1b1":
			["a1a2b0 = a0a1a2 * a0b0",
			"a2b0b1 = a1a2b0 * a1b1",
			"a2b2 = a2b0b1 * b0b1b2"],
		"a0b1_a1b0":
			["a0a2b0 = a1a0a2 * a1b0",
			"a2b0b1 = a0a2b0 * a0b1",
			"a2b2 = a2b0b1 * b0b1b2"]}

	a01b01_a01b2 = {
		"a0b0_a1b2":
			["b0b1a1 = b0b1b2 * a1b2",
			"b1a1a0 = b0b1a1 * a0b0",
			"a2b1 = a1a0a2 * b1a1a0"],
		"a0b1_a1b2":
			["a1b0b1 = a1b2 * b0b1b2",
			"a0a1b0 = a0b1 * a1b0b1",
			"a2b0 = a0a1a2 * a0a1b0"],
		"a0b2_a1b0":
			["b0b1a0 = b0b1b2 * a0b2",
			"b1a0a1 = b0b1a0 * a1b0",
			"a2b1 = a0a1a2 * b1a0a1"],
		"a0b2_a1b1":
			["a0b0b1 = a0b2 * b0b1b2",
			"a1a0b0 = a1b1 * a0b0b1",
			"a2b0 = a1a0a2 * a1a0b0"]}

	a01b01_a2b01 = {
		"a0b0_a2b1":
			["b1a1a0 = a2b1 * a1a0a2",
			"b0b1a1 = a0b0 * b1a1a0",
			"a1b2 = b0b1a1 * b0b1b2"],
		"a0b1_a2b0":
			["a0a1b0 = a0a1a2 * a2b0",
			"a1b0b1 = a0a1b0 * a0b1",
			"a1b2 = a1b0b1 * b0b1b2"],
		"a1b0_a2b1":
			["b1a0a1 = a2b1 * a0a1a2",
			"b0b1a0 = a1b0 * b1a0a1",
			"a0b2 = b0b1a0 * b0b1b2"],
		"a1b1_a2b0":
			["a1a0b0 = a1a0a2 * a2b0",
			"a0b0b1 = a1a0b0 * a1b1",
			"a0b2 = a0b0b1 * b0b1b2"]}

	a01b01_a2b2 = {
		"a0b0_a2b2":
			["b2a1a0 = a2b2 * a1a0a2",
			"b0b2a1 = a0b0 * b2a1a0",
			"a1b1 = b0b2a1 * b1b0b2"],
		"a0b1_a2b2":
			["b2a1a0 = a2b2 * a1a0a2",
			"b1b2a1 = a0b1 * b2a1a0",
			"a1b0 = b1b2a1 * b0b1b2"],
		"a1b0_a2b2":
			["b2a0a1 = a2b2 * a0a1a2",
			"b0b2a0 = a1b0 * b2a0a1",
			"a0b1 = b0b2a0 * b1b0b2"],
		"a1b1_a2b2":
			["b2a0a1 = a2b2 * a0a1a2",
			"b1b2a0 = a1b1 * b2a0a1",
			"a0b0 = b1b2a0 * b0b1b2"]}

	a01b2_a2b01 = {
		"a1b2_a2b1":
			["b0b1a1 = b0b1b2 * a1b2",
			"b1a1a0 = a2b1 * a1a0a2",
			"a0b0 = b1a1a0 * b0b1a1"],
		"a0b2_a2b0":
			["a0b0b1 = a0b2 * b0b1b2",
			"a1a0b0 = a1a0a2 * a2b0",
			"b1a1 = a1a0b0 * a0b0b1"],
		"a0b2_a2b1":
			["b0b1a0 = b0b1b2 * a0b2",
			"b1a0a1 = a2b1 * a0a1a2",
			"a1b0 = b1a0a1 * b0b1a0"],
		"a1b2_a2b0":
			["a1b0b1 = a1b2 * b0b1b2",
			"a0a1b0 = a0a1a2 * a2b0",
			"a0b1 = a0a1b0 * a1b0b1"]}

	with open("../../../include/RI/ri/LRI/LRI-cal_loop3_CPU_fine_grained_lock.hpp","w",newline="\n") as file:
		print(content_prefix(), file=file)
		for Aab_Aab in ["a01b01_a01b01", "a01b01_a01b2", "a01b01_a2b01", "a01b01_a2b2", "a01b2_a2b01"]:
			print(f"			  // Aab_Aab::{Aab_Aab}\n", file=file)
			for ab_ab, formulas in eval(Aab_Aab).items():
				print(eval("content_"+Aab_Aab)(ab_ab,formulas), file=file)
		print(content_suffix(), file=file)


print_all()
