"""The "backend": execute Block IR with NumPy.

In real Triton, the backend lowers Block IR through TTIR/TTGIR/LLVM/PTX and
runs each program instance on a GPU thread block.  Here we launch one Python
"thread block" (a NumPy call) per `program_id` tuple, and each block instruction
becomes one vectorized NumPy operation over all N lanes.  That is the single
most important thing to take away: **a Triton kernel is scalar-looking Python,
but every `tl.*` op is a vector instruction over a whole block**.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from .errors import TinyTritonError
from .ir import Function, Instruction

NP_DTYPE = {
    "i1": np.bool_,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "f16": np.float16,
    "f32": np.float32,
    "f64": np.float64,
    "ptr": np.int64,  # pointers are stored as integer "virtual addresses"
}


def np_dtype(dtype: str):
    try:
        return NP_DTYPE[dtype]
    except KeyError:
        raise TinyTritonError(f"unsupported dtype {dtype!r}") from None


def cast(arr: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "i1":
        return arr.astype(np.bool_)
    return arr.astype(np_dtype(dtype))


@dataclass
class PtrBuffer:
    """A buffer visible to a kernel through a pointer argument."""

    name: str
    array: np.ndarray  # contiguous numpy view of the underlying storage
    dtype: str
    writeback: Optional[Callable[[], None]] = None


class Memory:
    """A tiny address-space model: each buffer occupies a flat range."""

    GAP = 16  # spacing between buffers (helps catch off-by-one bugs)

    def __init__(self):
        self._next_addr = 0
        self._regions: list[tuple[int, int, np.ndarray]] = []  # (base, size, flat)
        self._bases: dict[str, int] = {}

    def register(self, buf: PtrBuffer) -> None:
        if buf.name in self._bases:
            return
        flat = buf.array.reshape(-1)
        if not flat.flags["C_CONTIGUOUS"]:
            raise TinyTritonError(
                f"buffer {buf.name!r} must be C-contiguous for the interpreter"
            )
        base = self._next_addr
        self._next_addr += flat.size + self.GAP
        self._regions.append((base, flat.size, flat))
        self._bases[buf.name] = base

    def base_of(self, name: str) -> int:
        return self._bases[name]

    def _locate(self, addr: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Return [(selection_mask, flat_buffer, relative_index)] per region."""
        result = []
        for base, size, flat in self._regions:
            sel = (addr >= base) & (addr < base + size)
            idx = np.where(sel, addr - base, 0)
            result.append((sel, flat, idx))
        return result

    def load(
        self,
        addr: np.ndarray,
        dtype: str,
        mask: Optional[np.ndarray] = None,
        other: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        original_shape = addr.shape
        addr = np.atleast_1d(np.asarray(addr, dtype=np.int64))
        if mask is not None:
            mask = np.atleast_1d(np.asarray(mask, dtype=bool))
            mask = np.broadcast_to(mask, addr.shape)
        out = np.zeros(addr.shape, dtype=np_dtype(dtype))
        valid = np.zeros(addr.shape, dtype=bool)
        for sel, flat, idx in self._locate(addr):
            values = flat[idx]
            out = np.where(sel, values, out)
            valid |= sel
        required = mask if mask is not None else np.ones(addr.shape, dtype=bool)
        if np.any(required & ~valid):
            bad = addr[required & ~valid]
            raise TinyTritonError(f"out-of-bounds memory load at address {bad[:4]}")
        if other is not None:
            other = np.broadcast_to(np.atleast_1d(other), addr.shape)
            out = np.where(required, out, cast(other, dtype))
        elif mask is not None:
            out = np.where(required, out, cast(np.zeros((), dtype=np_dtype(dtype)), dtype))
        return cast(out, dtype).reshape(original_shape)

    def store(
        self,
        addr: np.ndarray,
        value: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> None:
        addr = np.atleast_1d(np.asarray(addr, dtype=np.int64))
        value = np.broadcast_to(np.atleast_1d(value), addr.shape)
        active = np.ones(addr.shape, dtype=bool) if mask is None else \
            np.broadcast_to(np.atleast_1d(np.asarray(mask, dtype=bool)), addr.shape)
        matched = np.zeros(addr.shape, dtype=bool)
        for sel, flat, idx in self._locate(addr):
            write_sel = sel & active
            if np.any(write_sel):
                flat[idx[write_sel]] = value[write_sel]
            matched |= sel
        if np.any(active & ~matched):
            bad = addr[active & ~matched]
            raise TinyTritonError(f"out-of-bounds memory store at address {bad[:4]}")


def _execute_instruction(
    inst: Instruction,
    values: dict[str, np.ndarray],
    constexprs: dict[str, Any],
    program_ids: dict[int, int],
    memory: Memory,
) -> Optional[np.ndarray]:
    """Execute one IR instruction; returns its value (None for `store`)."""
    op = inst.op
    ops = inst.operands

    def get_operand(i: int) -> Optional[np.ndarray]:
        o = ops[i] if i < len(ops) else None
        return None if o is None else values[o]

    if op == "const":
        return np.asarray(inst.attrs["value"], dtype=np_dtype(inst.dtype))
    if op == "arg":
        name = inst.attrs["name"]
        kind = inst.attrs.get("kind", "scalar")
        if kind == "ptr":
            return np.asarray(memory.base_of(name), dtype=np.int64)
        if name not in values:
            raise TinyTritonError(f"missing runtime value for argument {name!r}")
        return cast(np.asarray(values[name]), inst.dtype)
    if op == "program_id":
        return np.asarray(program_ids.get(inst.attrs.get("axis", 0), 0),
                          dtype=np.int32)
    if op == "arange":
        return np.arange(inst.attrs["start"], inst.attrs["end"], dtype=np.int32)
    if op == "addptr":
        left, right = get_operand(0), get_operand(1)
        return np.asarray(left, dtype=np.int64) + np.asarray(right, dtype=np.int64)
    if op == "load":
        addr = get_operand(0)
        mask = get_operand(1)
        other = get_operand(2)
        return memory.load(addr, inst.dtype, mask, other)
    if op == "store":
        memory.store(get_operand(0), get_operand(1), get_operand(2))
        return None
    if op == "where":
        cond, x, y = get_operand(0), get_operand(1), get_operand(2)
        return cast(np.where(np.asarray(cond, dtype=bool), x, y), inst.dtype)
    if op in ("max", "min", "sum"):
        x = get_operand(0)
        if x.ndim == 0:
            return cast(x, inst.dtype)
        if op == "max":
            r = np.max(x)
        elif op == "min":
            r = np.min(x)
        else:
            r = np.sum(x)
        return cast(np.asarray(r), inst.dtype)
    if op in ("exp", "log", "sqrt", "abs"):
        x = get_operand(0)
        if op == "exp":
            r = np.exp(cast(x, inst.dtype))
        elif op == "log":
            r = np.log(cast(x, inst.dtype))
        elif op == "sqrt":
            r = np.sqrt(cast(x, inst.dtype))
        else:
            r = np.abs(x)
        return cast(r, inst.dtype)
    if op in ("and", "or", "xor", "shl", "shr"):
        left, right = get_operand(0), get_operand(1)
        left = np.asarray(left, dtype=np_dtype(inst.dtype))
        right = np.asarray(right, dtype=np_dtype(inst.dtype))
        fn = {
            "and": np.bitwise_and,
            "or": np.bitwise_or,
            "xor": np.bitwise_xor,
            "shl": np.left_shift,
            "shr": np.right_shift,
        }[op]
        return cast(fn(left, right), inst.dtype)
    if op in ("lt", "le", "gt", "ge", "eq", "ne"):
        left, right = get_operand(0), get_operand(1)
        fn = {
            "lt": np.less, "le": np.less_equal, "gt": np.greater,
            "ge": np.greater_equal, "eq": np.equal, "ne": np.not_equal,
        }[op]
        return fn(left, right)
    if op == "neg":
        return cast(-get_operand(0), inst.dtype)
    if op == "not":
        return np.logical_not(np.asarray(get_operand(0), dtype=bool))
    if op == "invert":
        return cast(np.invert(np.asarray(get_operand(0), dtype=np_dtype(inst.dtype))),
                    inst.dtype)

    # Arithmetic binary operations.
    if op in ("add", "sub", "mul", "div", "floordiv", "mod", "pow"):
        left, right = get_operand(0), get_operand(1)
        if op == "div":
            dtype = inst.dtype
            if dtype in ("f16", "f32", "f64"):
                left = np.asarray(left, dtype=np_dtype(dtype))
                right = np.asarray(right, dtype=np_dtype(dtype))
                return cast(np.true_divide(left, right), dtype)
            return cast(np.true_divide(left, right), dtype)
        fn = {
            "add": np.add, "sub": np.subtract, "mul": np.multiply,
            "floordiv": np.floor_divide, "mod": np.remainder,
            "pow": np.power,
        }[op]
        return cast(fn(left, right), inst.dtype)

    raise TinyTritonError(f"interpreter: unhandled op {op!r}")


def execute_program(
    func: Function,
    constexprs: dict[str, Any],
    memory: Memory,
    scalars: dict[str, Any],
    program_ids: dict[int, int],
) -> None:
    """Run one program (one block instance) of the kernel."""
    values: dict[str, np.ndarray] = {}
    for name, value in scalars.items():
        values[name] = np.asarray(value)
    for inst in func.instructions:
        result = _execute_instruction(
            inst, values, constexprs, program_ids, memory
        )
        if result is not None:
            values[inst.result] = result
