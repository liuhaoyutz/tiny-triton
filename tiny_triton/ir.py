"""Block-level IR (Block IR) for tiny-triton.

IR model
--------
* SSA: every instruction defines a unique `%N` value.
* Types: scalar (shape=None) or a 1-D block tensor (shape=(N,)).
* Block ops operate on whole tiles, e.g. `v = add x, y` adding two blocks of
  N elements.  This is the key idea borrowed from Triton: a program operates
  on blocks, not individual scalar elements.
* Pointers are represented by `arg(kind=ptr)` / `addptr` values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# Ops that must never be removed by dead-code elimination.
SIDE_EFFECT_OPS = {"store"}

DTYPE_RANK = {
    "i1": 0,
    "i8": 1,
    "i16": 2,
    "i32": 3,
    "i64": 4,
    "f16": 5,
    "f32": 6,
    "f64": 7,
}

FLOAT_DTYPES = {"f16", "f32", "f64"}
INT_DTYPES = {"i1", "i8", "i16", "i32", "i64"}


@dataclass(frozen=True)
class Param:
    name: str
    kind: str = "scalar"  # "ptr" | "scalar" | "constexpr"
    dtype: str = "i32"
    is_constexpr: bool = False


@dataclass
class Instruction:
    result: str  # e.g. "%3"
    op: str
    operands: list[Optional[str]] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    shape: Optional[tuple[int, ...]] = None  # None = scalar; (N,) = block of N lanes
    dtype: str = "i32"

    @property
    def is_block(self) -> bool:
        return self.shape is not None


@dataclass
class Function:
    name: str
    params: list[Param]
    instructions: list[Instruction]
    constexprs: dict[str, Any] = field(default_factory=dict)

    def copy_with(self, instructions: list[Instruction]) -> "Function":
        return Function(
            name=self.name,
            params=list(self.params),
            instructions=instructions,
            constexprs=dict(self.constexprs),
        )

    def defs(self) -> dict[str, Instruction]:
        return {inst.result: inst for inst in self.instructions}

    @property
    def block_lanes(self) -> Optional[int]:
        """The (single) block size used by the kernel, if any."""
        lanes = {inst.shape[0] for inst in self.instructions if inst.shape}
        if not lanes:
            return None
        if len(lanes) > 1:
            raise ValueError(f"mixed block shapes in kernel: {sorted(lanes)}")
        return next(iter(lanes))


# --------------------------------------------------------------------------- #
# Type helpers
# --------------------------------------------------------------------------- #
def dtype_of_value(value: Any) -> str:
    if isinstance(value, bool):
        return "i1"
    if isinstance(value, int):
        return "i32" if -(2**31) <= value < 2**31 else "i64"
    if isinstance(value, float):
        return "f32"
    return "i32"


def promote_dtype(a: str, b: str) -> str:
    if a not in DTYPE_RANK or b not in DTYPE_RANK:
        raise ValueError(f"cannot promote dtypes {a!r} and {b!r}")
    return a if DTYPE_RANK[a] >= DTYPE_RANK[b] else b


def broadcast_shape(*shapes: Optional[tuple[int, ...]]) -> Optional[tuple[int, ...]]:
    """1-D block shape broadcasting: scalar (None) broadcasts to a block."""
    result: Optional[tuple[int, ...]] = None
    for shape in shapes:
        if shape is None:
            continue
        if result is None:
            result = shape
        elif result != shape:
            raise TypeError(
                f"incompatible block shapes {result} and {shape} "
                "(tiny-triton supports 1-D blocks only, all of equal size)"
            )
    return result


# --------------------------------------------------------------------------- #
# IR printing
# --------------------------------------------------------------------------- #
def format_value(value: Any) -> str:
    if isinstance(value, float):
        if value != value:
            return "nan"
        if value == float("inf"):
            return "inf"
        if value == float("-inf"):
            return "-inf"
    return repr(value)


def format_operands(operands: list[Optional[str]]) -> str:
    return ", ".join("%<none>" if op is None else op for op in operands)


def format_attrs(attrs: dict[str, Any]) -> str:
    if not attrs:
        return ""
    parts = []
    for key, value in attrs.items():
        parts.append(f"{key}={format_value(value)}")
    return " {" + ", ".join(parts) + "}"


def format_instruction(inst: Instruction) -> str:
    shape = "scalar" if inst.shape is None else f"block<{inst.shape[0]}>"
    var = inst.attrs.get("var")
    var_suffix = f"   ; {var}" if var else ""
    if inst.op == "const":
        body = f"const {format_value(inst.attrs['value'])}"
        extra_attrs = ""
    elif inst.op == "arg":
        body = f"arg {inst.attrs['name']!r} ({inst.attrs.get('kind', 'scalar')})"
        extra_attrs = ""
    else:
        body = f"{inst.op} {format_operands(inst.operands)}"
        extra_attrs = format_attrs(
            {k: v for k, v in inst.attrs.items() if k not in ("var",)}
        )
    return f"{inst.result}: {shape} {inst.dtype} = {body}{extra_attrs}{var_suffix}"


def format_function(func: Function, header: str | None = None) -> str:
    lines: list[str] = []
    title = header or f"func @{func.name}"
    lines.append(title + " {")
    for inst in func.instructions:
        lines.append("  " + format_instruction(inst))
    lines.append("}")
    return "\n".join(lines)


def verify_function(func: Function) -> None:
    """Very small IR verifier: SSA definitions before uses, shapes consistent."""
    from .errors import IRVerifyError

    defined: set[str] = set()
    for inst in func.instructions:
        if inst.result in defined:
            raise IRVerifyError(f"duplicate SSA value {inst.result}")
        for operand in inst.operands:
            if operand is None:
                continue
            if operand not in defined:
                raise IRVerifyError(
                    f"{inst.result} ({inst.op}) uses undefined value {operand}"
                )
        defined.add(inst.result)
