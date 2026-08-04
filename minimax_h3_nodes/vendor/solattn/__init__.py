"""Sol-Attn Triton forward kernels (vendored).

Source: https://github.com/kijai/ComfyUI-SolAttn_triton @ acfe1cfb4905
Method: Sol-Attn, arXiv 2607.24027.

NVIDIA's own release ships CuTe DSL kernels limited to SM90/SM100; this Triton
rewrite is what makes the method usable on SM120.  Triton is an optional
dependency — see :mod:`..runtime.solattn_experimental` for the dense fallback.
"""

from ._int8_fwd import sol_attn_int8
from ._tri_fwd import sol_attn

__all__ = ["sol_attn", "sol_attn_int8"]
