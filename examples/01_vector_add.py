"""Example 1: vector addition — the "hello world" of Triton.

Each program handles one block of BLOCK elements:
    pid      = tl.program_id(0)
    offs     = pid * BLOCK + tl.arange(0, BLOCK)
    mask     = offs < N
    x        = tl.load(X + offs, mask=mask, other=0.0)
    y        = tl.load(Y + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, x + y, mask=mask)

Run:  python3 examples/01_vector_add.py
"""

import numpy as np

from tiny_triton import jit, set_dump, tl


@jit
def vector_add(X, Y, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, x + y, mask=mask)


def main():
    N = 1000
    BLOCK = 256
    rng = np.random.default_rng(0)
    x = rng.standard_normal(N).astype(np.float32)
    y = rng.standard_normal(N).astype(np.float32)
    out = np.zeros(N, dtype=np.float32)

    grid = ((N + BLOCK - 1) // BLOCK,)
    set_dump(True)
    vector_add[grid](x, y, out, N, BLOCK=BLOCK)

    expected = x + y
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)
    print("\nvector_add OK: max error =", float(np.max(np.abs(out - expected))))


if __name__ == "__main__":
    main()
