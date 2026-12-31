"""The `tl` (triton.language) teaching subset.

These stubs exist so that kernels can use `tl.constexpr` as an annotation and
so that calling a tl op outside a @jit kernel gives a clear error.  During JIT
compilation, the frontend recognizes calls of the form `tl.<op>(...)` in the
Python AST and lowers them to Block IR instructions.
"""


class constexpr:
    """Annotation marker: the argument is a compile-time constant."""


def _not_at_runtime(name):
    raise RuntimeError(
        f"tl.{name}() can only be used inside a kernel decorated with @jit"
    )


def program_id(axis=0):
    _not_at_runtime("program_id")


def arange(start, end):
    _not_at_runtime("arange")


def load(ptr, mask=None, other=None):
    _not_at_runtime("load")


def store(ptr, value, mask=None):
    _not_at_runtime("store")


def max(x, axis=None):
    _not_at_runtime("max")


def min(x, axis=None):
    _not_at_runtime("min")


def sum(x, axis=None):
    _not_at_runtime("sum")


def exp(x):
    _not_at_runtime("exp")


def log(x):
    _not_at_runtime("log")


def sqrt(x):
    _not_at_runtime("sqrt")


def abs(x):
    _not_at_runtime("abs")


def where(cond, x, y):
    _not_at_runtime("where")
