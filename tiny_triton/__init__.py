"""tiny-triton: a minimal, teaching-oriented AI compiler that demonstrates
the core working principles of Triton (block-level programming + JIT compiler).

Public API mirrors Triton's `@triton.jit` / `triton.language` briefly:
    from tiny_triton import jit, tl
"""

from .language import constexpr
from . import language as tl
from .runtime import jit, JITFunction
from .config import set_dump, dump_enabled
from .driver import compile_kernel

__all__ = [
    "jit",
    "JITFunction",
    "tl",
    "constexpr",
    "set_dump",
    "dump_enabled",
    "compile_kernel",
]

__version__ = "0.1.0"
