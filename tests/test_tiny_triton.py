"""tiny-triton test suite (run with `pytest` or `python3 tests/test_tiny_triton.py`)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tiny_triton import compile_kernel, jit, set_dump, tl
from tiny_triton.errors import CompileError
from tiny_triton.ir import format_function
from tiny_triton.passes import assign_layout, simplify


@jit
def vadd(X, Y, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, x + y, mask=mask)


@jit
def axpy(X, OUT, N, ALPHA, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, ALPHA * x + 1.0, mask=mask)


@jit
def sum_all(X, OUT, N, BLOCK: tl.constexpr):
    # grid=(1,): one block of BLOCK elements, masked to N, reduced to scalar.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    s = tl.sum(x)
    tl.store(OUT, s)


@jit
def const_fold_kernel(X, OUT, N, BLOCK: tl.constexpr, TWO: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # TWO * 3 + 1 is all-constant: the frontend folds it to 7.0.
    tl.store(OUT + offs, x * (TWO * 3 + 1), mask=mask)


@jit
def loop_unrolled(X, OUT, N, BLOCK: tl.constexpr, K: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    acc = tl.load(X + offs, mask=mask, other=0.0)
    for i in range(K):
        acc = acc + i
    tl.store(OUT + offs, acc, mask=mask)


def test_vector_add():
    N, BLOCK = 1000, 256
    rng = np.random.default_rng(0)
    x = rng.standard_normal(N).astype(np.float32)
    y = rng.standard_normal(N).astype(np.float32)
    out = np.zeros(N, dtype=np.float32)
    grid = ((N + BLOCK - 1) // BLOCK,)
    vadd[grid](x, y, out, N, BLOCK=BLOCK)
    np.testing.assert_allclose(out, x + y, rtol=1e-5, atol=1e-5)


def test_axpy_scalar_arg_and_broadcast():
    N, BLOCK = 37, 16
    rng = np.random.default_rng(1)
    x = rng.standard_normal(N).astype(np.float32)
    out = np.zeros(N, dtype=np.float32)
    axpy[(3,)](x, out, N, 2.5, BLOCK=BLOCK)
    np.testing.assert_allclose(out, 2.5 * x + 1.0, rtol=1e-5, atol=1e-5)


def test_reduction_and_scalar_store():
    N, BLOCK = 50, 64
    x = np.arange(1, N + 1, dtype=np.float32)
    out = np.zeros(1, dtype=np.float32)
    sum_all[(1,)](x, out, N, BLOCK=BLOCK)
    assert abs(float(out[0]) - x.sum()) < 1e-3


def test_constexpr_compile_time_fold():
    N, BLOCK = 20, 32
    x = np.arange(1, N + 1, dtype=np.float32)
    out = np.zeros(N, dtype=np.float32)
    const_fold_kernel[(1,)](x, out, N, BLOCK=BLOCK, TWO=2.0)
    np.testing.assert_allclose(out, x * 7.0)


def test_loop_unrolling():
    N, BLOCK, K = 12, 16, 5
    x = np.arange(N, dtype=np.float32)
    out = np.zeros(N, dtype=np.float32)
    loop_unrolled[(1,)](x, out, N, BLOCK=BLOCK, K=K)
    np.testing.assert_allclose(out, x + sum(range(K)))


def test_compile_cache_and_layout():
    N, BLOCK = 16, 16
    x = np.zeros(N, dtype=np.float32)
    y = np.zeros(N, dtype=np.float32)
    out = np.zeros(N, dtype=np.float32)
    vadd[(1,)](x, y, out, N, BLOCK=BLOCK)
    first = vadd._cache
    vadd[(1,)](x, y, out, N, BLOCK=BLOCK)
    assert len(vadd._cache) == 1 and vadd._cache is first
    compiled = next(iter(vadd._cache.values()))
    layout = compiled.layout
    assert layout.block_lanes == 16 and layout.threads * layout.lanes_per_thread == 16


def test_layout_plan():
    @jit
    def k(X, BLOCK: tl.constexpr):
        o = tl.arange(0, BLOCK)
        tl.store(X + o, o * 0)

    x = np.zeros(64, dtype=np.int32)
    k[(1,)](x, BLOCK=64)
    compiled = next(iter(k._cache.values()))
    plan = assign_layout(compiled.func, num_warps=4)
    assert plan.block_lanes == 64 and plan.threads == 64 and plan.lanes_per_thread == 1
    assert plan.threads * plan.lanes_per_thread == plan.block_lanes


def test_simplify_removes_dead_code():
    @jit
    def k(X, OUT, BLOCK: tl.constexpr):
        o = tl.arange(0, BLOCK)
        dead = o * 123
        _unused = dead + 1
        tl.store(OUT + o, o)

    x = np.zeros(8, dtype=np.int32)
    out = np.zeros(8, dtype=np.int32)
    k[(1,)](x, out, BLOCK=8)
    compiled = next(iter(k._cache.values()))
    ops = [inst.op for inst in compiled.optimized.instructions]
    assert "mul" not in ops  # dead `o * 123` was eliminated
    assert out.tolist() == list(range(8))


def test_memory_out_of_bounds_without_mask():
    @jit
    def k(X, OUT, BLOCK: tl.constexpr):
        o = tl.arange(0, BLOCK)
        tl.store(OUT + o, o)

    x = np.zeros(4, dtype=np.int32)
    out = np.zeros(4, dtype=np.int32)
    try:
        k[(1,)](x, out, BLOCK=8)
    except Exception as exc:  # TinyTritonError
        assert "out-of-bounds" in str(exc)
    else:
        raise AssertionError("expected out-of-bounds error")


def test_mask_prevents_out_of_bounds_and_fills_other():
    @jit
    def k(X, OUT, N, BLOCK: tl.constexpr):
        o = tl.arange(0, BLOCK)
        m = o < N
        v = tl.load(X + o, mask=m, other=7.0)
        tl.store(OUT + o, v + 1.0, mask=m)

    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    out = np.full(8, -1.0, dtype=np.float32)
    k[(1,)](x, out, 3, BLOCK=8)
    assert out.tolist()[:3] == [2.0, 3.0, 4.0]
    assert out.tolist()[3:] == [-1.0] * 5  # masked-out lanes untouched


def test_compile_errors():
    @jit
    def bad_runtime_if(X, N, BLOCK: tl.constexpr):
        o = tl.arange(0, BLOCK)
        if o < N:
            tl.store(X + o, o)

    @jit
    def bad_op(X, BLOCK: tl.constexpr):
        o = tl.arange(0, BLOCK)
        tl.store(X + o, tl.not_a_real_op(o))

    x = np.zeros(8, dtype=np.int32)
    calls = [
        (lambda: bad_runtime_if[(1,)](x, 4, BLOCK=8), "bad_runtime_if"),
        (lambda: bad_op[(1,)](x, BLOCK=8), "bad_op"),
    ]
    for call, name in calls:
        try:
            call()
        except CompileError:
            pass
        else:
            raise AssertionError(f"expected CompileError for {name}")


def test_ir_roundtrip_and_verify():
    func = compile_kernel(
        vadd.fn,
        [("X", "ptr", "f32"), ("Y", "ptr", "f32"), ("OUT", "ptr", "f32"),
         ("N", "scalar", "i32")],
        {"BLOCK": 32},
        verbose=False,
    )
    text = format_function(func.func)
    assert "program_id" in text and "addptr" in text and "store" in text
    opts = simplify(func.func)
    assert len(opts.instructions) <= len(func.func.instructions)


def test_language_stubs_raise_outside_jit():
    try:
        tl.arange(0, 4)
    except RuntimeError:
        pass
    else:
        raise AssertionError("tl.arange should raise outside @jit")


if __name__ == "__main__":
    import traceback

    failures = 0
    for name, obj in sorted(globals().items()):
        if name.startswith("test_") and callable(obj):
            try:
                obj()
                print(f"PASS {name}")
            except Exception:
                failures += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    print(f"\n{len([n for n in globals() if n.startswith('test_')]) - failures} passed, {failures} failed")
    sys.exit(1 if failures else 0)
