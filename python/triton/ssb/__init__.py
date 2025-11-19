"""SSB query implementations using Triton-backed Crystal primitives.

Each module implements one query (e.g. `q11`) and exposes a small
runner interface that mirrors the original CUDA harness semantics.
"""

from .q11 import run_q11
from .q12 import run_q12
from .q13 import run_q13
from .q21 import run_q21
from .q22 import run_q22
from .q23 import run_q23
from .q31 import run_q31
from .q32 import run_q32
from .q33 import run_q33
from .q34 import run_q34
from .q41 import run_q41
from .q42 import run_q42
from .q43 import run_q43

__all__ = [
    "run_q11", "run_q12", "run_q13",
    "run_q21", "run_q22", "run_q23",
    "run_q31", "run_q32", "run_q33", "run_q34",
    "run_q41", "run_q42", "run_q43",
]
