"""Compilation driver: the full tiny-triton pipeline.

    Python kernel (AST)
        -> Frontend      : AST -> Block IR  (Triton: TTIR)
        -> Passes        : const-fold, CSE, DCE  (Triton: canonicalize/optimize)
        -> Layout plan   : block -> threads mapping
        -> numpy backend : launch one program per grid point

The same pipeline is mirrored in the Triton compiler (Python AST -> TTIR ->
TTGIR -> LLVM -> PTX/cubin -> GPU launch), just with a NumPy "GPU".
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Any, Callable, Optional

import numpy as np

from .config import dump_enabled
from .errors import TinyTritonError
from .frontend import Frontend
from .ir import Function, format_function
from .numpy_interp import Memory, PtrBuffer, execute_program
from .passes import LayoutPlan, assign_layout, simplify

NP_TO_TINY_DTYPE = {
    np.dtype("bool"): "i1",
    np.dtype("int8"): "i8",
    np.dtype("int16"): "i16",
    np.dtype("int32"): "i32",
    np.dtype("int64"): "i64",
    np.dtype("float16"): "f16",
    np.dtype("float32"): "f32",
    np.dtype("float64"): "f64",
}


def tiny_dtype_of(array: np.ndarray) -> str:
    dtype = np.dtype(array.dtype)
    if dtype not in NP_TO_TINY_DTYPE:
        raise TinyTritonError(
            f"unsupported array dtype {dtype}; supported: "
            f"{', '.join(str(d) for d in NP_TO_TINY_DTYPE)}"
        )
    return NP_TO_TINY_DTYPE[dtype]


def _is_constexpr_annotation(annotation) -> bool:
    if annotation is None:
        return False
    if isinstance(annotation, str):
        return annotation in ("constexpr", "tl.constexpr")
    # `from tiny_triton import tl; def k(BLOCK: tl.constexpr)`
    if getattr(annotation, "__name__", None) == "constexpr":
        return True
    return False


class CompiledKernel:
    """Result of compiling a kernel for one specialization."""

    def __init__(
        self,
        func: Function,
        optimized: Function,
        layout: LayoutPlan,
        constexprs: dict[str, Any],
    ):
        self.func = func
        self.optimized = optimized
        self.layout = layout
        self.constexprs = constexprs

    @property
    def name(self) -> str:
        return self.func.name

    def __repr__(self) -> str:
        return f"CompiledKernel({self.name!r}, {self.layout.describe()})"


def compile_kernel(
    kernel: Callable,
    runtime_arg_specs: list[tuple[str, str, str]],
    constexpr_values: dict[str, Any],
    *,
    num_warps: int = 4,
    verbose: Optional[bool] = None,
) -> CompiledKernel:
    """Compile a Python kernel function all the way to a CompiledKernel."""
    do_dump = dump_enabled() if verbose is None else verbose
    source = textwrap.dedent(inspect.getsource(kernel))
    module_ast = ast.parse(source)
    if len(module_ast.body) != 1 or not isinstance(module_ast.body[0], ast.FunctionDef):
        raise TinyTritonError("kernel source must be a single function definition")
    func_def = module_ast.body[0]

    frontend = Frontend(func_def, runtime_arg_specs, constexpr_values, kernel_name=kernel.__name__)
    block_ir = frontend.compile()

    if do_dump:
        print("=" * 72)
        print(f"[1/4] Frontend  : AST -> Block IR  ({len(block_ir.instructions)} instructions)")
        print(format_function(block_ir, f"func @{block_ir.name}  (Block IR)"))

    optimized = simplify(block_ir)

    layout = assign_layout(optimized, num_warps=num_warps)

    if do_dump:
        print(f"\n[2/4] Passes    : {len(block_ir.instructions)} -> "
              f"{len(optimized.instructions)} instructions after const-fold / CSE / DCE")
        print(format_function(optimized, f"func @{optimized.name}  (optimized Block IR)"))
        print(f"\n[3/4] Layout    : {layout.describe()}")
        print("\n[4/4] Backend   : numpy interpreter (one program per grid point)")

    return CompiledKernel(block_ir, optimized, layout, dict(constexpr_values))


class JITFunction:
    """A kernel decorated with `@jit`.

    Calling `kernel[grid](*args, **kwargs)` specializes, compiles (cached) and
    launches the kernel.  Compilation is cached per (constexpr values, argument
    kinds and dtypes), mirroring Triton's specialization cache.
    """

    def __init__(self, fn: Callable):
        self.fn = fn
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__
        self._signature = inspect.signature(fn)
        self._constexpr_names = {
            name
            for name, p in self._signature.parameters.items()
            if _is_constexpr_annotation(p.annotation)
        }
        self._cache: dict[tuple, CompiledKernel] = {}

    # -- grid indexing sugar: kernel[grid](...) ---------------------------- #
    def __getitem__(self, grid):
        if isinstance(grid, int):
            grid = (grid,)
        if not isinstance(grid, (tuple, list)) or not all(
            isinstance(g, int) and g > 0 for g in grid
        ):
            raise TinyTritonError(f"grid must be a positive int or tuple of ints, got {grid!r}")
        return _GridLauncher(self, tuple(grid))

    def __call__(self, *args, **kwargs):
        # Allow calling the kernel directly with an implicit grid of (1,).
        return _GridLauncher(self, (1,))(*args, **kwargs)

    # -- specialize / compile / launch ------------------------------------- #
    def _bind(self, args, kwargs):
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        constexprs: dict[str, Any] = {}
        runtime_values: list[tuple[str, Any]] = []
        for name, value in bound.arguments.items():
            if name in self._constexpr_names:
                constexprs[name] = value
            else:
                runtime_values.append((name, value))
        return constexprs, runtime_values

    def _make_specs(self, runtime_values):
        specs = []
        for name, value in runtime_values:
            if isinstance(value, np.ndarray):
                specs.append((name, "ptr", tiny_dtype_of(value)))
            elif isinstance(value, (bool, int, float)):
                dtype = "i1" if isinstance(value, bool) else (
                    "i32" if isinstance(value, int) else "f32"
                )
                specs.append((name, "scalar", dtype))
            else:
                raise TinyTritonError(
                    f"argument {name!r}: unsupported type {type(value).__name__} "
                    "(pass numpy arrays for pointers and int/float for scalars)"
                )
        return specs

    def _get_compiled(self, constexprs, specs) -> CompiledKernel:
        key = (
            tuple(sorted(constexprs.items())),
            tuple(specs),
        )
        try:
            hash(key)
        except TypeError:
            raise TinyTritonError(
                f"constexpr values must be hashable, got {constexprs!r}"
            ) from None
        if key not in self._cache:
            self._cache[key] = compile_kernel(
                self.fn, specs, constexprs
            )
        return self._cache[key]

    def launch(self, grid, args, kwargs):
        constexprs, runtime_values = self._bind(args, kwargs)
        specs = self._make_specs(runtime_values)

        if dump_enabled():
            print(f"\n>>> Launch @{self.__name__}  grid={grid}  "
                  f"constexpr={constexprs}")

        compiled = self._get_compiled(constexprs, specs)
        func = compiled.optimized
        constexprs = compiled.constexprs

        # Build the memory for pointer arguments and the scalar argument dict.
        memory = Memory()
        buffers: dict[str, PtrBuffer] = {}
        scalars: dict[str, Any] = {}
        for (name, value), (_, kind, dtype) in zip(runtime_values, specs):
            if kind == "ptr":
                buf = PtrBuffer(name=name, array=value, dtype=dtype)
                memory.register(buf)
                buffers[name] = buf
            else:
                scalars[name] = value

        # Validate grid vs. the program_id axes actually used.
        used_axes = {
            inst.attrs.get("axis", 0)
            for inst in func.instructions
            if inst.op == "program_id"
        }
        if used_axes and max(used_axes) >= len(grid):
            raise TinyTritonError(
                f"kernel uses program_id(axis={max(used_axes)}) but grid has "
                f"only {len(grid)} dimension(s): {grid}"
            )

        import itertools

        ndim = len(grid)
        axes_ranges = [range(g) for g in grid]
        for coords in itertools.product(*axes_ranges):
            program_ids = {axis: coords[axis] for axis in range(ndim)}
            execute_program(func, constexprs, memory, scalars, program_ids)

        return None


class _GridLauncher:
    def __init__(self, jit_fn: JITFunction, grid: tuple[int, ...]):
        self.jit_fn = jit_fn
        self.grid = grid

    def __call__(self, *args, **kwargs):
        return self.jit_fn.launch(self.grid, args, kwargs)


def jit(fn: Optional[Callable] = None, **jit_options):
    """Decorator: compile a Python function as a Triton-style block kernel."""
    if fn is not None:
        return JITFunction(fn)

    def decorator(inner: Callable) -> JITFunction:
        return JITFunction(inner)

    return decorator
