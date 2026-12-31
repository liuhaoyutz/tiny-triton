"""AST -> Block IR frontend (the "tracing / compilation" step of @jit).

It walks the Python AST of a kernel function and emits SSA-style Block IR
instructions.  Key ideas demonstrated:

* **Compile-time constants (`tl.constexpr`)** are evaluated in Python and are
  never lowered to runtime values.  They drive block sizes, loop unrolling and
  compile-time branches.
* **Blocks are first-class values.**  Every instruction is either scalar or a
  block of N lanes; binary ops broadcast a scalar to a block.
* **Only structured, static control flow** is supported.  `for` loops over
  `range(constexpr)` are **unrolled at compile time**; `if` requires a
  compile-time condition.  There is no runtime branching in this teaching
  subset (real Triton lowers some of it to masked/predicated code).
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from typing import Any, Optional

from .errors import CompileError
from .ir import (
    FLOAT_DTYPES,
    Function,
    Instruction,
    Param,
    broadcast_shape,
    dtype_of_value,
    format_value,
    promote_dtype,
    verify_function,
)

BINOP_OPS = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.FloorDiv: "floordiv",
    ast.Mod: "mod",
    ast.Pow: "pow",
    ast.BitAnd: "and",
    ast.BitOr: "or",
    ast.BitXor: "xor",
    ast.LShift: "shl",
    ast.RShift: "shr",
}

CMP_OPS = {
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
    ast.Eq: "eq",
    ast.NotEq: "ne",
}

UNARY_OPS = {
    ast.USub: "neg",
    ast.UAdd: "pos",
    ast.Not: "not",
    ast.Invert: "invert",
}

# tl.* ops whose result has the same shape/dtype as their first argument.
ELEMENTWISE_UNARY = {"exp", "log", "sqrt", "abs"}


@dataclass
class Value:
    """A frontend value: either a compile-time constant or an IR SSA value."""

    ssa: Optional[str]
    shape: Optional[tuple[int, ...]]
    dtype: str
    const: Any = None
    pointee: Optional[str] = None  # element dtype for pointer values

    @property
    def is_const(self) -> bool:
        return self.ssa is None

    @property
    def is_block(self) -> bool:
        return self.shape is not None


def _const_value(v: Any) -> Value:
    return Value(ssa=None, shape=None, dtype=dtype_of_value(v), const=v)


class Frontend:
    def __init__(
        self,
        func_def: ast.FunctionDef,
        runtime_arg_specs: list[tuple[str, str, str]],
        constexpr_values: dict[str, Any],
        kernel_name: Optional[str] = None,
    ):
        """runtime_arg_specs: list of (name, kind, dtype) for ptr/scalar args."""
        self.func_def = func_def
        self.kernel_name = kernel_name or func_def.name
        self.runtime_arg_specs = list(runtime_arg_specs)
        self.constexpr_values = dict(constexpr_values)
        self.instructions: list[Instruction] = []
        self.params: list[Param] = []
        self.env: dict[str, Value] = {}
        self.values_by_ssa: dict[str, Value] = {}
        self._const_ssa: dict[tuple, str] = {}
        self._counter = 0

    # -- emit helpers ----------------------------------------------------- #
    def _fresh(self) -> str:
        name = f"%{self._counter}"
        self._counter += 1
        return name

    def emit(
        self,
        op: str,
        operands: list[Optional[str]],
        shape: Optional[tuple[int, ...]],
        dtype: str,
        attrs: Optional[dict[str, Any]] = None,
    ) -> str:
        ssa = self._fresh()
        inst = Instruction(
            result=ssa,
            op=op,
            operands=list(operands),
            attrs=dict(attrs) if attrs else {},
            shape=shape,
            dtype=dtype,
        )
        self.instructions.append(inst)
        return ssa

    def materialize(self, value: Value) -> str:
        """Return an SSA operand for a value, emitting `const` if needed.

        Never mutates `value`: a compile-time constant stays a constant object
        (so e.g. `BLOCK` can be folded into `tl.arange` even after being used
        in a runtime expression), exactly like Triton keeps `tl.constexpr`
        values out of runtime registers.
        """
        if value.ssa is not None:
            return value.ssa
        key = (value.dtype, format_value(value.const))
        if key not in self._const_ssa:
            ssa = self.emit("const", [], None, value.dtype, {"value": value.const})
            self._const_ssa[key] = ssa
        return self._const_ssa[key]

    def register(self, ssa: str, value: Value) -> Value:
        value.ssa = ssa
        self.values_by_ssa[ssa] = value
        return value

    def handle_value(self, value: Value) -> Value:
        return value

    # -- entry ------------------------------------------------------------ #
    def compile(self) -> Function:
        args = self.func_def.args
        all_arg_names = [a.arg for a in args.args]
        annotations = {
            a.arg: a.annotation for a in args.args if a.annotation is not None
        }

        # Bind parameters in source order.
        runtime_iter = iter(self.runtime_arg_specs)
        for name in all_arg_names:
            annotation = annotations.get(name)
            if self._is_constexpr_annotation(annotation):
                if name not in self.constexpr_values:
                    raise CompileError(
                        f"kernel {self.kernel_name}: missing constexpr value for "
                        f"parameter {name!r}"
                    )
                val = self.constexpr_values[name]
                self.params.append(
                    Param(name=name, kind="constexpr", dtype=dtype_of_value(val),
                          is_constexpr=True)
                )
                self.env[name] = _const_value(val)
                continue
            try:
                _, kind, dtype = next(runtime_iter)
            except StopIteration:
                raise CompileError(
                    f"kernel {self.kernel_name}: no runtime argument supplied "
                    f"for parameter {name!r}"
                ) from None
            if kind == "ptr":
                ssa = self.emit(
                    "arg", [], None, "ptr",
                    {"name": name, "kind": "ptr", "pointee": dtype},
                )
                value = Value(ssa, None, "ptr", pointee=dtype)
                self.params.append(Param(name=name, kind="ptr", dtype="ptr"))
            else:
                ssa = self.emit(
                    "arg", [], None, dtype, {"name": name, "kind": "scalar"}
                )
                value = Value(ssa, None, dtype)
                self.params.append(Param(name=name, kind="scalar", dtype=dtype))
            self.register(ssa, value)
            self.env[name] = value

        try:
            leftover = next(runtime_iter)
        except StopIteration:
            leftover = None
        if leftover is not None:
            raise CompileError(
                f"kernel {self.kernel_name}: too many runtime arguments "
                f"(extra: {leftover[0]!r})"
            )

        for stmt in self.func_def.body:
            self.visit_stmt(stmt)

        func = Function(
            name=self.kernel_name,
            params=self.params,
            instructions=self.instructions,
            constexprs=dict(self.constexpr_values),
        )
        verify_function(func)
        return func

    @staticmethod
    def _is_constexpr_annotation(annotation: Optional[ast.expr]) -> bool:
        if annotation is None:
            return False
        if isinstance(annotation, ast.Name):
            return annotation.id == "constexpr"
        if isinstance(annotation, ast.Attribute):
            return annotation.attr == "constexpr"
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            return annotation.value in ("constexpr", "tl.constexpr")
        return False

    # -- statements ------------------------------------------------------- #
    def visit_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Call):
                self.visit_call(stmt.value)
            elif isinstance(stmt.value, ast.Constant) and isinstance(
                stmt.value.value, str
            ):
                pass  # docstring
            else:
                raise CompileError(
                    f"unsupported expression statement at line {stmt.lineno}"
                )
        elif isinstance(stmt, ast.Assign):
            value = self.visit_expr(stmt.value)
            for target in stmt.targets:
                self.assign_target(target, value)
        elif isinstance(stmt, ast.AnnAssign):
            # Annotation (e.g. `x: tl.constexpr = ...`) is ignored at runtime.
            if stmt.value is None:
                return
            value = self.visit_expr(stmt.value)
            self.assign_target(stmt.target, value)
        elif isinstance(stmt, ast.AugAssign):
            left = self.visit_expr(stmt.target)
            right = self.visit_expr(stmt.value)
            value = self.binop(_binop_name(stmt.op), left, right)
            self.assign_target(stmt.target, value)
        elif isinstance(stmt, ast.For):
            self.visit_for(stmt)
        elif isinstance(stmt, ast.If):
            self.visit_if(stmt)
        elif isinstance(stmt, ast.Pass):
            return
        elif isinstance(stmt, ast.Return):
            if stmt.value is not None:
                raise CompileError("kernels cannot return values")
        else:
            raise CompileError(
                f"unsupported statement {type(stmt).__name__} at line "
                f"{stmt.lineno}"
            )

    def assign_target(self, target: ast.expr, value: Value) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = value
        else:
            raise CompileError(
                "only simple variable assignment is supported in kernels"
            )

    def visit_for(self, stmt: ast.For) -> None:
        if not isinstance(stmt.iter, ast.Call) or not isinstance(
            stmt.iter.func, ast.Name
        ) or stmt.iter.func.id != "range":
            raise CompileError(
                "only `for i in range(...)` loops are supported (and they must "
                "have compile-time bounds)"
            )
        call = stmt.iter
        if call.keywords:
            raise CompileError("range() does not take keyword arguments")
        bounds = []
        for arg in call.args:
            val = self.visit_expr(arg)
            if not val.is_const or not isinstance(val.const, int):
                raise CompileError(
                    "for-loop bounds must be compile-time integer constants "
                    "(tl.constexpr); runtime loops are not supported in "
                    "tiny-triton"
                )
            bounds.append(val.const)
        if len(bounds) not in (1, 2, 3):
            raise CompileError("range() takes 1 to 3 arguments")
        range_obj = range(*bounds)
        if len(range_obj) > 1024:
            raise CompileError(
                f"compile-time unrolling would emit {len(range_obj)} iterations; "
                "refusing (block sizes in this teaching compiler are small)"
            )
        loop_name = stmt.target
        if not isinstance(loop_name, ast.Name):
            raise CompileError("for-loop target must be a simple variable")
        for i in range_obj:
            self.env[loop_name.id] = _const_value(i)
            for body_stmt in stmt.body:
                self.visit_stmt(body_stmt)
        # Loop variable is left bound to its final value, like Python would.
        if len(range_obj):
            self.env[loop_name.id] = _const_value(range_obj[-1])
        for orelse_stmt in stmt.orelse:
            self.visit_stmt(orelse_stmt)

    def visit_if(self, stmt: ast.If) -> None:
        cond = self.visit_expr(stmt.test)
        if not cond.is_const:
            raise CompileError(
                "runtime `if` is not supported in tiny-triton; the condition "
                "must be a compile-time constant (e.g. a tl.constexpr)"
            )
        branch = stmt.body if cond.const else stmt.orelse
        for s in branch:
            self.visit_stmt(s)

    # -- expressions ------------------------------------------------------ #
    def visit_expr(self, node: ast.expr) -> Value:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bool, int, float)):
                return _const_value(node.value)
            if isinstance(node.value, str):
                return _const_value(node.value)
            raise CompileError(f"unsupported literal {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in ("True", "False"):
                return _const_value(node.id == "True")
            raise CompileError(f"undefined variable {node.id!r} in kernel")
        if isinstance(node, ast.BinOp):
            left = self.visit_expr(node.left)
            right = self.visit_expr(node.right)
            return self.binop(_binop_name(node.op), left, right)
        if isinstance(node, ast.UnaryOp):
            operand = self.visit_expr(node.operand)
            return self.unary(_unary_name(node.op), operand)
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise CompileError("chained comparisons are not supported")
            left = self.visit_expr(node.left)
            right = self.visit_expr(node.comparators[0])
            return self.binop(_cmp_name(node.ops[0]), left, right)
        if isinstance(node, ast.BoolOp):
            op = "and" if isinstance(node.op, ast.And) else "or"
            values = [self.visit_expr(v) for v in node.values]
            result = values[0]
            for v in values[1:]:
                result = self.logical(op, result, v)
            return result
        if isinstance(node, ast.IfExp):
            cond = self.visit_expr(node.test)
            if cond.is_const:
                return self.visit_expr(node.body if cond.const else node.orelse)
            raise CompileError(
                "runtime conditional expression is not supported; use tl.where"
            )
        if isinstance(node, ast.Call):
            return self.visit_call(node)
        if isinstance(node, ast.Subscript):
            return self.visit_subscript(node)
        raise CompileError(
            f"unsupported expression {type(node).__name__} at line "
            f"{getattr(node, 'lineno', '?')}"
        )

    def visit_subscript(self, node: ast.Subscript) -> Value:
        base = node.value
        if isinstance(base, ast.Name) and base.id in self.env:
            container = self.env[base.id]
            if container.is_const:
                if isinstance(node.slice, ast.Constant):
                    try:
                        return _const_value(container.const[node.slice.value])
                    except Exception as exc:
                        raise CompileError(f"bad subscript: {exc}") from None
                raise CompileError("only constant subscripts are supported")
        raise CompileError(
            "runtime tensor indexing is not supported; use tl.load on pointer+offset"
        )

    def visit_call(self, node: ast.Call, produce: bool = True) -> Value:
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            base_name = func.value.id
            if base_name in ("tl", "language", "tt", "triton_language"):
                op = func.attr
                args = [self.visit_expr(a) for a in node.args]
                kwargs = {}
                for kw in node.keywords:
                    if kw.arg is None:
                        raise CompileError("**kwargs are not supported in kernels")
                    kwargs[kw.arg] = self.visit_expr(kw.value)
                return self.tl_op(op, args, kwargs, produce=produce)
        raise CompileError(
            "only tl.* operations are supported inside kernels "
            f"(got call at line {getattr(node, 'lineno', '?')})"
        )

    # -- semantics -------------------------------------------------------- #
    def binop(self, op: str, lhs: Value, rhs: Value) -> Value:
        # Pointer arithmetic: ptr + block_of_offsets -> block of pointers.
        if lhs.dtype == "ptr" or rhs.dtype == "ptr":
            if op != "add":
                raise CompileError("only `ptr + offsets` pointer arithmetic is supported")
            if lhs.dtype == "ptr" and rhs.dtype == "ptr":
                raise CompileError("cannot add two pointers")
            if lhs.dtype != "ptr":
                lhs, rhs = rhs, lhs
            if rhs.dtype not in ("i32", "i64"):
                raise CompileError("pointer offset must be an integer")
            shape = broadcast_shape(lhs.shape, rhs.shape)
            lssa = self.materialize(lhs)
            rssa = self.materialize(rhs)
            ssa = self.emit("addptr", [lssa, rssa], shape, "ptr")
            return self.register(
                ssa, Value(ssa, shape, "ptr", pointee=lhs.pointee)
            )

        # Compile-time folding when both operands are constants.
        if lhs.is_const and rhs.is_const:
            return _const_value(_fold_binop(op, lhs.const, rhs.const))

        if op in ("and", "or", "xor", "shl", "shr"):
            if lhs.dtype not in ("i1", "i8", "i16", "i32", "i64") or rhs.dtype not in (
                "i1", "i8", "i16", "i32", "i64"
            ):
                raise CompileError(f"bitwise op {op} requires integer operands")
        if op == "mod" and lhs.dtype in FLOAT_DTYPES:
            raise CompileError("`%` on floats is not supported; use fmod")

        shape = broadcast_shape(lhs.shape, rhs.shape)
        dtype = _result_dtype(op, lhs.dtype, rhs.dtype)
        lssa = self.materialize(lhs)
        rssa = self.materialize(rhs)
        ssa = self.emit(op, [lssa, rssa], shape, dtype)
        return self.register(ssa, Value(ssa, shape, dtype))

    def logical(self, op: str, lhs: Value, rhs: Value) -> Value:
        if lhs.is_const and rhs.is_const:
            return _const_value(bool(lhs.const) and bool(rhs.const)
                                if op == "and" else bool(lhs.const) or bool(rhs.const))
        for v in (lhs, rhs):
            if v.dtype not in ("i1", "i8", "i16", "i32", "i64"):
                raise CompileError(f"`{op}` expects boolean/integer operands")
        shape = broadcast_shape(lhs.shape, rhs.shape)
        ssa = self.emit(op, [self.materialize(lhs), self.materialize(rhs)],
                        shape, "i1")
        return self.register(ssa, Value(ssa, shape, "i1"))

    def unary(self, op: str, operand: Value) -> Value:
        if op == "pos":
            return operand
        if operand.is_const:
            if op == "neg":
                return _const_value(-operand.const)
            if op == "not":
                return _const_value(not operand.const)
            if op == "invert":
                return _const_value(~operand.const)
        if operand.dtype == "ptr":
            raise CompileError("cannot apply unary operator to a pointer")
        if op == "invert" and operand.dtype in FLOAT_DTYPES:
            raise CompileError("`~` requires an integer operand")
        if op == "not":
            dtype = "i1"
        else:
            dtype = operand.dtype
        ssa = self.emit(op, [self.materialize(operand)], operand.shape, dtype)
        return self.register(ssa, Value(ssa, operand.shape, dtype))

    # -- tl.* builtins ---------------------------------------------------- #
    def tl_op(self, op: str, args: list[Value], kwargs: dict[str, Value],
              produce: bool = True) -> Value:
        handler = getattr(self, f"tl_{op}", None)
        if handler is None:
            raise CompileError(f"unknown tl operation: tl.{op}")
        if produce:
            return handler(args, kwargs)
        # Statement form, e.g. `tl.store(...)`: the result is discarded, so
        # don't materialize operand constants that are only needed by the value.
        return handler(args, kwargs)

    @staticmethod
    def _bind(op: str, args, kwargs, names, defaults) -> dict[str, Value]:
        if len(args) > len(names):
            raise CompileError(f"tl.{op}: too many positional arguments")
        bound: dict[str, Value] = {}
        for name, val in zip(names, args):
            bound[name] = val
        for key, val in kwargs.items():
            if key not in names:
                raise CompileError(f"tl.{op}: unexpected keyword argument {key!r}")
            if key in bound:
                raise CompileError(f"tl.{op}: argument {key!r} given twice")
            bound[key] = val
        for name, default in zip(names, defaults):
            if name not in bound:
                if default is _REQUIRED:
                    raise CompileError(f"tl.{op}: missing argument {name!r}")
                bound[name] = default
        return bound

    def tl_program_id(self, args, kwargs) -> Value:
        b = self._bind("program_id", args, kwargs, ("axis",), (_const_value(0),))
        axis = b["axis"]
        if not axis.is_const or not isinstance(axis.const, int):
            raise CompileError("tl.program_id axis must be a compile-time integer")
        ssa = self.emit("program_id", [], None, "i32", {"axis": axis.const})
        return self.register(ssa, Value(ssa, None, "i32"))

    def tl_arange(self, args, kwargs) -> Value:
        b = self._bind("arange", args, kwargs, ("start", "end"), (_REQUIRED, _REQUIRED))
        start, end = b["start"], b["end"]
        if not (start.is_const and end.is_const):
            raise CompileError("tl.arange bounds must be compile-time constants")
        if not (isinstance(start.const, int) and isinstance(end.const, int)):
            raise CompileError("tl.arange bounds must be integers")
        n = end.const - start.const
        if n <= 0:
            raise CompileError("tl.arange requires end > start")
        if n > 4096:
            raise CompileError("tl.arange block size too large for tiny-triton")
        ssa = self.emit(
            "arange", [], (n,), "i32", {"start": start.const, "end": end.const}
        )
        return self.register(ssa, Value(ssa, (n,), "i32"))

    def tl_load(self, args, kwargs) -> Value:
        b = self._bind(
            "load", args, kwargs, ("ptr", "mask", "other"),
            (_REQUIRED, _const_value(None), _const_value(None)),
        )
        ptr, mask, other = b["ptr"], b["mask"], b["other"]
        if ptr.dtype != "ptr":
            raise CompileError("tl.load expects a pointer as its first argument")
        mask_ssa = None
        if mask.const is not None or mask.ssa is not None:
            if mask.is_const:
                raise CompileError("tl.load mask must be an i1 value, not a Python constant")
            self._check_mask_shape(mask, ptr.shape, "tl.load", )
            mask_ssa = self.materialize(mask)
        other_ssa = None
        if other.const is not None or other.ssa is not None:
            if other.shape is not None and ptr.shape is not None and other.shape != ptr.shape:
                raise CompileError("tl.load `other` shape must match pointer shape")
            other_ssa = self.materialize(other)
        attrs = {"pointee": ptr.pointee}
        ssa = self.emit(
            "load",
            [self.materialize(ptr), mask_ssa, other_ssa],
            ptr.shape,
            ptr.pointee,
            attrs,
        )
        return self.register(ssa, Value(ssa, ptr.shape, ptr.pointee))

    def tl_store(self, args, kwargs) -> Value:
        b = self._bind(
            "store", args, kwargs, ("ptr", "value", "mask"),
            (_REQUIRED, _REQUIRED, _const_value(None)),
        )
        ptr, value, mask = b["ptr"], b["value"], b["mask"]
        if ptr.dtype != "ptr":
            raise CompileError("tl.store expects a pointer as its first argument")
        shape = broadcast_shape(ptr.shape, value.shape)
        if shape != ptr.shape and ptr.shape is not None:
            raise CompileError("tl.store value shape must match pointer shape")
        if value.shape is not None and ptr.shape is None:
            raise CompileError(
                "tl.store cannot store a block through a scalar pointer"
            )
        if value.dtype == "ptr":
            raise CompileError("cannot store a pointer value")
        mask_ssa = None
        if not (mask.is_const and mask.const is None):
            if mask.is_const:
                raise CompileError("tl.store mask must be an i1 value")
            self._check_mask_shape(mask, ptr.shape, "tl.store")
            mask_ssa = self.materialize(mask)
        self.emit(
            "store",
            [self.materialize(ptr), self.materialize(value), mask_ssa],
            None,
            "void",
        )
        return _const_value(None)  # statement-only; result unused

    def _check_mask_shape(self, mask: Value, ptr_shape, who: str) -> None:
        if mask.dtype != "i1":
            raise CompileError(f"{who} mask must have dtype i1")
        if mask.shape is not None and ptr_shape is not None and mask.shape != ptr_shape:
            raise CompileError(f"{who} mask shape must match pointer/memory shape")

    def tl_max(self, args, kwargs):
        return self._reduction("max", args, kwargs)

    def tl_min(self, args, kwargs):
        return self._reduction("min", args, kwargs)

    def tl_sum(self, args, kwargs):
        return self._reduction("sum", args, kwargs)

    def _reduction(self, op, args, kwargs) -> Value:
        b = self._bind(op, args, kwargs, ("x", "axis"), (_REQUIRED, _const_value(None)))
        x, axis = b["x"], b["axis"]
        if not (axis.is_const and axis.const is None):
            raise CompileError(
                f"tl.{op}: axis reduction is not supported (only full reduction)"
            )
        if x.shape is None:
            raise CompileError(f"tl.{op} expects a block argument")
        if x.dtype == "ptr":
            raise CompileError(f"tl.{op} on a pointer is invalid")
        ssa = self.emit(op, [self.materialize(x)], None, x.dtype)
        return self.register(ssa, Value(ssa, None, x.dtype))

    def tl_where(self, args, kwargs) -> Value:
        b = self._bind(
            "where", args, kwargs, ("condition", "x", "y"),
            (_REQUIRED, _REQUIRED, _REQUIRED),
        )
        cond, x, y = b["condition"], b["x"], b["y"]
        if cond.dtype != "i1":
            raise CompileError("tl.where condition must be i1")
        shape = broadcast_shape(cond.shape, x.shape, y.shape)
        dtype = promote_dtype(x.dtype, y.dtype)
        ssa = self.emit(
            "where",
            [self.materialize(cond), self.materialize(x), self.materialize(y)],
            shape,
            dtype,
        )
        return self.register(ssa, Value(ssa, shape, dtype))

    def _elementwise(self, op, args, kwargs) -> Value:
        b = self._bind(op, args, kwargs, ("x",), (_REQUIRED,))
        x = b["x"]
        if x.shape is None:
            raise CompileError(f"tl.{op} expects a block argument in tiny-triton")
        if x.dtype == "ptr":
            raise CompileError(f"tl.{op} on a pointer is invalid")
        if op in ("exp", "log", "sqrt") and x.dtype not in FLOAT_DTYPES:
            raise CompileError(f"tl.{op} requires a floating-point block")
        ssa = self.emit(op, [self.materialize(x)], x.shape, x.dtype)
        return self.register(ssa, Value(ssa, x.shape, x.dtype))

    def tl_exp(self, args, kwargs):
        return self._elementwise("exp", args, kwargs)

    def tl_log(self, args, kwargs):
        return self._elementwise("log", args, kwargs)

    def tl_sqrt(self, args, kwargs):
        return self._elementwise("sqrt", args, kwargs)

    def tl_abs(self, args, kwargs):
        return self._elementwise("abs", args, kwargs)


class _Required:
    pass


_REQUIRED = _Required()


def _binop_name(node: ast.operator) -> str:
    name = BINOP_OPS.get(type(node))
    if name is None:
        raise CompileError(f"unsupported binary operator {type(node).__name__}")
    return name


def _cmp_name(node: ast.cmpop) -> str:
    name = CMP_OPS.get(type(node))
    if name is None:
        raise CompileError(f"unsupported comparison {type(node).__name__}")
    return name


def _unary_name(node: ast.unaryop) -> str:
    name = UNARY_OPS.get(type(node))
    if name is None:
        raise CompileError(f"unsupported unary operator {type(node).__name__}")
    return name


def _result_dtype(op: str, a: str, b: str) -> str:
    if op in ("lt", "le", "gt", "ge", "eq", "ne"):
        return "i1"
    if op == "div":
        if a in FLOAT_DTYPES or b in FLOAT_DTYPES:
            return promote_dtype(a, b)
        return "f32"
    if op in ("floordiv", "mod"):
        return promote_dtype(a, b)
    return promote_dtype(a, b)


def _fold_binop(op: str, a: Any, b: Any) -> Any:
    try:
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "div":
            return a / b
        if op == "floordiv":
            return a // b
        if op == "mod":
            return a % b
        if op == "pow":
            return a**b
        if op == "and":
            return a & b
        if op == "or":
            return a | b
        if op == "xor":
            return a ^ b
        if op == "shl":
            return a << b
        if op == "shr":
            return a >> b
        if op == "lt":
            return a < b
        if op == "le":
            return a <= b
        if op == "gt":
            return a > b
        if op == "ge":
            return a >= b
        if op == "eq":
            return a == b
        if op == "ne":
            return a != b
    except ZeroDivisionError:
        raise CompileError(f"compile-time division by zero: {a} {op} {b}") from None
    raise CompileError(f"cannot fold operator {op}")
