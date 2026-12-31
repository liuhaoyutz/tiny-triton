"""Optimization passes over Block IR.

Each pass takes a `Function` and returns a new `Function` (or the same object
when nothing changed).  The passes are intentionally tiny and readable so you
can see how a compiler iteratively rewrites IR:

    constant folding  ->  common-subexpression elimination  ->  dead code elim
"""

from __future__ import annotations

from typing import Any

from .ir import (
    SIDE_EFFECT_OPS,
    Function,
    Instruction,
    format_function,
    verify_function,
)
from .frontend import _fold_binop

FOLDABLE_BINOPS = {
    "add", "sub", "mul", "div", "floordiv", "mod", "pow",
    "and", "or", "xor", "shl", "shr",
    "lt", "le", "gt", "ge", "eq", "ne",
}
FOLDABLE_UNARY = {"neg", "not", "invert"}
PURE_NON_CSE = {"arg", "store", "load"}  # loads are treated as side-effecting


def _rewrite_operands(func: Function, mapping: dict[str, str]) -> Function:
    if not mapping:
        return func
    changed = False
    new_insts = []
    for inst in func.instructions:
        operands = [mapping.get(op, op) if op is not None else None
                    for op in inst.operands]
        if operands != inst.operands:
            changed = True
            inst = Instruction(
                inst.result, inst.op, operands, dict(inst.attrs),
                inst.shape, inst.dtype,
            )
        new_insts.append(inst)
    return func.copy_with(new_insts) if changed else func


def constant_fold(func: Function) -> Function:
    """Evaluate instructions whose operands are all compile-time constants."""
    consts: dict[str, tuple[Any, str]] = {}
    new_insts: list[Instruction] = []
    mapping: dict[str, str] = {}
    for inst in func.instructions:
        if inst.op == "const":
            consts[inst.result] = (inst.attrs["value"], inst.dtype)
            new_insts.append(inst)
            continue
        if inst.op in FOLDABLE_BINOPS and len(inst.operands) == 2:
            a, b = inst.operands
            if a in consts and b in consts:
                value = _fold_binop(inst.op, consts[a][0], consts[b][0])
                mapping[inst.result] = inst.result
                new_insts.append(
                    Instruction(
                        inst.result, "const", [], {"value": value},
                        inst.shape,
                        "i1" if isinstance(value, bool) else inst.dtype,
                    )
                )
                consts[inst.result] = (value, new_insts[-1].dtype)
                continue
        if inst.op in FOLDABLE_UNARY and len(inst.operands) == 1:
            a = inst.operands[0]
            if a in consts:
                value = consts[a][0]
                if inst.op == "neg":
                    value = -value
                elif inst.op == "not":
                    value = not value
                elif inst.op == "invert":
                    value = ~value
                new_insts.append(
                    Instruction(
                        inst.result, "const", [], {"value": value},
                        inst.shape,
                        "i1" if isinstance(value, bool) else inst.dtype,
                    )
                )
                consts[inst.result] = (value, new_insts[-1].dtype)
                continue
        new_insts.append(inst)
    return func.copy_with(new_insts)


def cse(func: Function) -> Function:
    """Remove duplicate pure instructions (same op, operands, attrs, type)."""
    seen: dict[tuple, str] = {}
    mapping: dict[str, str] = {}
    new_insts: list[Instruction] = []
    for inst in func.instructions:
        operands = [mapping.get(op, op) if op is not None else None
                    for op in inst.operands]
        if operands != inst.operands:
            inst = Instruction(
                inst.result, inst.op, operands, dict(inst.attrs),
                inst.shape, inst.dtype,
            )
        if inst.op not in PURE_NON_CSE:
            attrs_key = tuple(
                sorted((k, repr(v)) for k, v in inst.attrs.items())
            )
            key = (inst.op, tuple(operands), attrs_key, inst.shape, inst.dtype)
            if key in seen:
                mapping[inst.result] = seen[key]
                continue
            seen[key] = inst.result
        new_insts.append(inst)
    if not mapping:
        return func
    result = func.copy_with(new_insts)
    # A removed definition may still be referenced via another mapping's result
    # (handled because operands were rewritten as we walked); rewrite any
    # transitive references just in case.
    return _rewrite_operands(result, mapping)


def dce(func: Function) -> Function:
    """Dead code elimination: drop pure instructions whose results are unused."""
    live: set[str] = set()
    kept_reversed: list[Instruction] = []
    for inst in reversed(func.instructions):
        keep = inst.op in SIDE_EFFECT_OPS or inst.result in live
        if not keep:
            continue
        kept_reversed.append(inst)
        for op in inst.operands:
            if op is not None:
                live.add(op)
    kept = list(reversed(kept_reversed))
    if len(kept) == len(func.instructions):
        return func
    return func.copy_with(kept)


def simplify(func: Function) -> Function:
    """Run canonicalization passes until a fixed point (with a tiny cap)."""
    passes = [constant_fold, cse, dce]
    count = len(func.instructions)
    for _ in range(8):
        for p in passes:
            func = p(func)
            verify_function(func)
        new_count = len(func.instructions)
        if new_count == count:
            break
        count = new_count
    return func


# --------------------------------------------------------------------------- #
# Layout assignment (the Triton "block -> threads" mapping, simplified)
# --------------------------------------------------------------------------- #
class LayoutPlan:
    """How a block of N lanes is distributed over a thread block.

    Real Triton assigns a full `BlockedLayout` (size-per-thread, threads-per-
    warp, warps-per-CTA, order) that feeds the GPU backend, TTGIR and LLVM.
    Here we keep only the essential arithmetic:

        block_lanes = num_threads * lanes_per_thread

    Each thread owns `lanes_per_thread` contiguous elements; a reduction across
    the block becomes intra-thread ops + a warp/CTA-level tree reduction.
    """

    def __init__(self, block_lanes, num_warps, threads, lanes_per_thread):
        self.block_lanes = block_lanes
        self.num_warps = num_warps
        self.threads = threads
        self.lanes_per_thread = lanes_per_thread

    def describe(self) -> str:
        if self.block_lanes is None:
            return "scalar kernel: no block layout needed"
        return (
            f"block<{self.block_lanes}> -> {self.threads} threads "
            f"({self.num_warps} warps) x {self.lanes_per_thread} lanes/thread"
        )

    def __repr__(self) -> str:
        return f"LayoutPlan({self.describe()})"


def assign_layout(func: Function, num_warps: int = 4) -> LayoutPlan:
    lanes = func.block_lanes
    if lanes is None:
        return LayoutPlan(None, num_warps, 1, 1)
    requested_threads = max(1, 32 * num_warps)
    threads = min(requested_threads, lanes)
    # Pick the largest power-of-two divisor of `lanes` not exceeding `threads`.
    while threads > 1 and lanes % threads != 0:
        threads //= 2
    if lanes % threads != 0:
        threads = 1
    effective_warps = max(1, (threads + 31) // 32)
    return LayoutPlan(lanes, effective_warps, threads, lanes // threads)
