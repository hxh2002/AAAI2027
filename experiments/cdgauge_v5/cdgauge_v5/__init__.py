import os
from pathlib import Path
os.environ.setdefault('CDGAUGE_OFFICIAL_ROOT',str(Path(__file__).resolve().parents[2]/'cdgauge_v6'))
os.environ.setdefault('TORCH_COMPILE_DISABLE','1')
from .core import Field, euler_map, jacobian, rk4_jacobian, rk4_map, strict_bound
