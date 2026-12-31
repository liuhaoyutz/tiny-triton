"""Global configuration / debugging switches for tiny-triton."""

_DUMP = False


def set_dump(enabled: bool = True) -> None:
    """Enable/disable printing the compilation pipeline when a kernel compiles."""
    global _DUMP
    _DUMP = bool(enabled)


def dump_enabled() -> bool:
    return _DUMP
