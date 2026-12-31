"""Example 3: a fused kernel with `tl.where`, masks, and constants.

Computes  out[i] = relu(a[i]) * b[i] + bias   where relu uses tl.where,
and also demonstrates compile-time constexpr folding (USE_BIAS).

Run:  python3 examples/03_fused_relu_scale.py
"""

import numpy as np

from tiny_triton import jit, set_dump, tl


@jit
def fused_relu_scale(A, B, OUT, N, BLOCK: tl.constexpr, SCALE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    a = tl.where(a > 0.0, a, 0.0)
    y = a * b * SCALE
    tl.store(OUT + offs, y, mask=mask)


def main():
    N = 300
    BLOCK = 128
    rng = np.random.default_rng(2)
    a = rng.standard_normal(N).astype(np.float32)
    b = rng.standard_normal(N).astype(np.float32)
    out = np.zeros(N, dtype=np.float32)

    # SCALE is a constexpr: it is baked into the compiled kernel, not passed at
    # runtime.  Changing it triggers a recompilation (a new specialization).
    set_dump(True)
    fused_relu_scale[(3,)](a, b, out, N, BLOCK=BLOCK, SCALE=0.5)

    expected = np.maximum(a, 0.0) * b * 0.5
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)
    print("\nfused_relu_scale OK")


if __name__ == "__main__":
    main()
