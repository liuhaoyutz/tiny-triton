# tiny-triton

一个**最小化、教学用途**的 AI 编译器，用约 1000 行 Python 演示 Triton 的核心工作原理：

> 你写的是"标量风格"的 Python 函数，但每个 `tl.*` 操作实际上是对一整个**块（block）**的向量指令；
> `@jit` 在编译期把 Python AST 变成 SSA 形式的 **Block IR**，做常量折叠 / CSE / 死代码消除，
> 再把 block 映射到线程布局（layout），最后由后端按 `program_id` 的 grid 逐个启动。

> 注意：这是独立的玩具实现，不依赖也不修改仓库里真正的 Triton / FlagTree 代码。

## 目录结构

```
tiny-triton/
├── tiny_triton/
│   ├── language.py      # tl.* 的占位 API（只用于 kernel 书写和 type 标注）
│   ├── frontend.py      # Python AST -> Block IR（编译期求值 constexpr、展开循环）
│   ├── ir.py            # Block IR 数据结构、打印、基础校验
│   ├── passes.py        # 优化：常量折叠、CSE、死代码消除、layout 分配
│   ├── numpy_interp.py  # 后端：用 NumPy 解释执行 Block IR（每个 program 一次）
│   └── driver.py        # @jit 装饰器：特化、缓存、grid 启动
├── examples/
│   ├── 01_vector_add.py          # 最基础的 block 级向量加法 + 掩码
│   ├── 02_softmax.py             # 归约 + 融合 elementwise（逐行 softmax）
│   └── 03_fused_relu_scale.py    # tl.where、constexpr 折叠
└── tests/test_tiny_triton.py     # 13 个测试
```

## 快速开始

```bash
cd haoyu/tiny-triton
PYTHONPATH=. python3 examples/01_vector_add.py   # 会打印完整编译流水线
PYTHONPATH=. python3 tests/test_tiny_triton.py   # 或 pytest
```

## 编译流水线（对应真实 Triton）

| 阶段 | tiny-triton | 真实 Triton |
|---|---|---|
| 前端 | AST → Block IR（SSA） | Python AST → TTIR |
| 优化 | 常量折叠 / CSE / DCE | TTIR canonicalize / optimize |
| Layout | block → threads × lanes/thread | TTGIR BlockedLayout / warp 分布 |
| 后端 | NumPy 解释执行，每个 grid 点一个「线程块」 | LLVM → PTX/cubin → GPU 启动 |

一个 `@jit` kernel 的典型写法（见 `examples/01_vector_add.py`）：

```python
@jit
def vector_add(X, Y, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, x + y, mask=mask)

vector_add[grid](x, y, out, N, BLOCK=256)
```

## 教学型编译器支持的范围

- **块级值**：标量 / 1-D block（`shape=(N,)`），二元运算自动广播标量到 block。
- **`tl.constexpr`**：编译期常量，可驱动 `tl.arange` 长度、循环展开、`if` 编译期分支。
- **支持的操作**：`program_id`、`arange`、`load`/`store`（含 `mask`/`other`）、
  `max`/`min`/`sum`（全归约）、`exp`/`log`/`sqrt`/`abs`、`where`，以及算术、比较、位运算。
- **控制流**：只支持 `for i in range(constexpr)`（编译期展开）和编译期 `if`；
  运行期 `if` / 动态循环会明确报错（真实 Triton 用 mask / predicated 方式处理）。
- **指针**：用 `X + offsets` 做指针算术，形成 block 指针；越界读写（未被 mask 屏蔽）会报错。
- **缓存/特化**：按 `(constexpr 值, 参数 kind + dtype)` 缓存编译结果。

## 阅读顺序建议

1. `ir.py` —— 先看 Block IR 长什么样；
2. `frontend.py` —— 看 AST 如何变成 SSA、`constexpr` 如何被折叠；
3. `passes.py` —— 看典型优化 pass 与 layout 计算；
4. `numpy_interp.py` —— 看一条 block 指令如何变成一次 NumPy 向量操作；
5. `driver.py` —— 看 `kernel[grid](...)` 如何特化、缓存并逐 program 启动。
