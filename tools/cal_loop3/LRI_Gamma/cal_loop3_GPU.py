# Both engines share the GPU contraction kernel and layout cache.
from pathlib import Path
from runpy import run_path

run_path(str(Path(__file__).resolve().parents[1] / "LRI" / "cal_loop3_GPU.py"))
