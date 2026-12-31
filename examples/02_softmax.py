"""Example 2: row-wise softmax — shows reductions and fused elementwise ops.

One program handles one row of length N (padded up to the next power of two or
simply loaded with a mask).  The data flow mirrors a real Triton softmax:

    row = tl.load(X + offs, mask=mask, other=-inf)
    row = row - tl.max(row)            # numerical stability
    num = tl.exp(row)
    den = tl.sum(num)
    tl.store(OUT + offs, num / den, mask=mask)

Run:  python3 examples/02_softmax.py
"""

import numpy as np

from tiny_triton import jit, set_dump, tl


@jit
def softmax_rows(X, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=-1.0e30)
    x = x - tl.max(x)
    e = tl.exp(x)
    s = tl.sum(e)
    y = e / s
    tl.store(OUT + row * N + offs, y, mask=mask)


def main():
    ROWS, N = 8, 100
    BLOCK = 128
    rng = np.random.default_rng(1)
    x = rng.standard_normal((ROWS, N)).astype(np.float32)
    out = np.zeros_like(x)

    set_dump(True)
    softmax_rows[(ROWS,)](x, out, N, BLOCK=BLOCK)

    shifted = x - x.max(axis=1, keepdims=True)
    expected = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-5)
    print("\nsoftmax_rows OK: row sums =", out.sum(axis=1))


if __name__ == "__main__":
    main()
