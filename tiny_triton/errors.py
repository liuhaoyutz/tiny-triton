"""Errors raised by the tiny-triton compiler."""


class TinyTritonError(Exception):
    """Base class for all tiny-triton errors."""


class CompileError(TinyTritonError):
    """Raised when the Python AST cannot be compiled to Block IR."""


class IRVerifyError(TinyTritonError):
    """Raised when the IR is malformed."""
