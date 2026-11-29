#pragma once

namespace RI
{
enum class LRI_Cal_Mode {
	CPU,
	CPU_fine_grained_lock,
	#ifdef __GPU_RI
	GPU,
	#endif
};
}
