# MegaMoE Triton（Ascend 950）实现分析报告

> **目标**：为后续 agent 使用 `~/triton/Triton-distributed-ascend` 中提供的 Triton 通信算子 API，在本仓实现 MegaMoE 前向算子提供可直接落地的设计、API 映射、数值契约和避坑指南。
>
> **范围与假设**：
> - 目标硬件仅 **Ascend 950PR/950DT**，不考虑 Atlas A2/A3（910B）路径。
> - 本机没有可运行的 950 环境，**本报告只做静态代码/文档分析，没有运行任何 Triton 通信样例**。
> - 本仓既有实现位于 `experiments/megamoe/`（Ascend C + DeepJIT），公开 API、CPU Golden、Cascade 参考和测试可直接作为 Triton 实现的验收基准。
> - 参考仓库：
>   - `~/triton/Triton-distributed-ascend`（通信封装、教程、API 文档）
>   - `~/triton/triton-ascend`（Triton-Ascend 前端、`tl.dot_scaled` lowering、扩展接口和约束文档）
>   - `~/mojo_opset` / `~/mojo_opset_x`（`npu_kernels_3`/dev4 的 `gmm_swiglu_quant.py`、残留开发报告与探针；详细复核见增补计划）

> **2026-12-18 计划更新（优先阅读）**：当前执行基线改为 **先做 W8A8（`fp8xfp8`），W4A8 等底层支持后再做**；目标规格 **EP16/EP32**，调试 **EP4/EP8**；Triton 内部模块化封装为 `metadata`/`dispatch`/`gmm_swiglu_quant`/`gmm2`/`combine`/`finalize` 等，并增加模块级测试。  
> 详见 **`megamoe_triton_w8a8_plan.md`**：该文包含 `~/mojo_opset_x` 残留开发过程复核、W8A8 权重契约、模块接口、模块级测试可行性、EP16/32 容量核算与新版 M0-M4 路线。**本文中"首选 W4A8 / FP4→E4M3 展开 / 先做 W4A8"及旧 §4.8 路线仅作为后续 W4A8 参考，与增补计划冲突处以增补计划为准。**
>
> **2026-12-21 最终形态硬约束（新增，不可降级）**：最终成品必须是**与本仓 AscendC MegaMoE 融合范围一致的单个 Triton 融合算子**——单次 `forward` 只发射 **1 个 device kernel**，在同一个 kernel 内完成 input prepare/quant(if BF16)/route/count exchange(跨 rank)/dispatch/**共享专家（W8A8，v0 优先支持）**/routed GMM1+SwiGLU+MX quant/GMM2/combine/unpermute(finalize)/stats；**不允许最终版由多个 Triton kernel/普通 torch 算子串联交付**。模块封装、单模块 kernel 与 multi-kernel pipeline 只作为源码组织、模块级测试和调试脚手架，不是最终产品形态。详见增补计划 §3.4 与 §4.3（M2.5/M3 单 kernel 门禁）。
>
> **2026-12-21 范围更新（W8A8 共享专家优先）**：**W8A8 共享专家（`S>=1`，`S=0` 兼容）纳入 v0 优先支持范围**，不再后置到 W4A8/M4；独立 Triton 模块必须支持 `mma_type="fp8xfp8"` 下的 routed + shared（含独立 `shared_intermediate_hidden`/`I_s`、2D/3D shared 权重、每专家单独 BF16 后在 finalize FP32 相加、不乘路由权、不计入 stats）。当前 `megamoe/api.py::SymmBuffer` 拒绝 `fp8xfp8` + shared 是 **native 产品门禁**，不是 Triton v0 的限制；后续接公开 API 时只为 `backend="triton"` 放宽并补测试，保持 native 路径不变。

---

## 0. 结论速览（TL;DR）

1. **算法逻辑可拆成 Triton 可表达的阶段**：路由元数据 → Dispatch（FP8+E8M0 scale，可选路由权重）→ 本地专家 GMM1（`tl.dot_scaled`）→ Clamp/SwiGLU/可选乘权 → BF16 舍入 + MXFP8 量化 → GMM2（`tl.dot_scaled`）→ Combine 回源 → FP32 归约 + 共享专家相加 → 单次 BF16 舍入。核心计算可以复用 `mojo_opset` `npu_kernels_3` 的 `gmm_swiglu_quant` 内核骨架；通信可复用 `alltoallv-gmm-udma.py`、`gmm-alltoallv-udma.py`、`moe-dispatch-udma.py`、`moe-combine-udma.py`、`gmm-combine-udma.py` 中的成熟模式。**注意：这些阶段拆分只用于内部模块封装/测试/编译内联，最终交付必须融合为单个 Triton kernel（见第 8 条、§3.5），不能停留在多 kernel 串联。**
2. **最大的计算侧陷阱：`tl.dot_scaled` 当前没有 native 混合 MXFP8×MXFP4 路径**。
   - `triton-ascend` 的 `DotScaledConverter` 只把 **FP8×FP8**（e4m3/e5m2 任意组合）和 **FP4×FP4**（e2m1×e2m1）降为原生 `hfusion::MatMulMxOp`。
   - **e4m3×e2m1（A8W4）会退回 BF16 解包/转 BF16 + scale 展开 + 普通 BF16 matmul 的软件分解路径**，不是原生 MX 指令。
   - **当前决策（2026-12-18）**：**先做 W8A8（e4m3×e4m3 原生 MX）**，W4A8 等底层原生混合支持后再做；v0 不为 W4A8 做展开，仅在权重接口预留格式字段。
   - **W4A8 后续参考方案**：离线把 FP4 E2M1 权重精确展开成 E4M3（全部取值可精确表示），保持原 E8M0 scale 字节不变，统一走 e4m3×e4m3 原生路径；代价是权重存储/读取字节数翻倍，但数值等价、可复用 W8A8 内核。若未来编译器/性能支持真 W4A8，再单独验证混合分解/原生 MX 路径。
3. **最大的数值契约差异**：`gmm_swiglu_quant` 内核直接把 `tl.dot_scaled` 的 FP32 累加结果送进 SwiGLU；而本仓 MegaMoE 契约要求 **GMM1 输出先舍入到 BF16，再转 FP32 做 clamp/SwiGLU**。GMM2 输出也必须先舍入到 BF16，再做 Combine 的 FP32 加权累加和最终一次 BF16 舍入。实现时必须显式补上这些 BF16 舍入边界。
4. **最大的通信侧陷阱**：
   - 950 上跨 rank 主通路用 **UDMA**（`putmem_nbi`/`putmem_nbi_lowlevel`/`putmem_signal_nbi_lowlevel` + `quiet_lowlevel`），**本地 self rank 不能用 UDMA**（UDMA 不能给自己发），必须走本地 MTE/store 拷贝。
   - **同一个 `(peer, qp_id)` 只能由单个核提交且完成**；默认单 QP 时“一核一 peer”；多 QP 必须在 `aclshmem_init` 前通过 `aclshmemx_set_qp_num` 配置，并使用 `*_lowlevel(..., qp_id=...)`。
   - UDMA `putmem` 的 `dst` 是**本地对称内存偏移地址**（传本地 symmetric tensor 的指针/偏移，SDK 内部按 `pe` 翻译），**不能传 `dl.symm_at()` 的结果**；MTE 路径才用 `dl.symm_at()` 拿远端映射指针做 `tl.load/tl.store`。
   - `dl.wait` 是非消耗语义，且 **必须配合 `dl.consume_token` 建立数据依赖**，否则 wait 会被编译器当死代码删除。信号槽间隔至少 64B（教程常用 `int32 * 16`；`moe-dispatch-udma.py` 用 256B 间距；建议至少 64B，保守可对齐 256B），用 epoch/单调递增 set 值避免复位竞争。
   - UDMA 单请求上限 256MiB（教程按 `UDMA_MAX_BYTES=256*1024*1024` 拆分）；`putmem` 是阻塞同步的，`putmem_nbi` 后必须 `quiet_lowlevel` 再 notify/复用源缓冲；`barrier_all/sync_all` 不会排空 UDMA 队列。
5. **集成侧必须先决策 SHMEM 会话归属**：本仓 `deep_ep._native` 会校验并加载自带的 SHMEM 库（`dependencies.lock.json` 固定 `shmem release/v1.8.0`、revision `b41a8fa...`），而 Triton 教程用 Python `import shmem` 的 `aclshmem_init`。同一进程只能有一个活跃 SHMEM 会话，且不能同时加载两份不同路径的 `libshmem.so`。建议：
   - **v0 先在独立模块**（如 `experiments/megamoe/python/deep_ep_experimental/megamoe_triton/`）用 Python `shmem` 管理会话，完整接口/权重格式独立，直接复用现有 `reference.py/golden.py` 做验收；
   - 验证后再决定是否复用/扩展 DeepEP native runtime 的对称堆（给 Triton kernel 传对称指针视图）或增加 `backend="triton"` 分支。**不要在已有 `_OWNER` 活跃时再次 `aclshmem_init`，也不要打破现有 `test_public_api.py` 对 NZ 权重/native mock 的断言。**
6. **内存容量风险**：最坏接收行数 `Rmax = P * B_cap * min(K, L)`。目标改为 EP16/32 后，常用配置（`ep32_bs96` 约 0.10GiB、`deepseek_v4_pro` P=32 B=4096 约 5.75GiB）用完整接收 buffer 即可低于 40GB；但大 B/大 H（如 P32 B16384 H7168 对称约 23GiB、本地 gmm2_out 约 42GiB）仍会先撞 HBM/超限。v0 采用 **full-capacity + 严格容量/显存校验**，ring staging + credit 留到 M4 性能/大配置阶段（参考 `moe-dispatch-udma.py`/`alltoallv-gmm-udma.py`）。
7. **Triton-Ascend 通用约束**：950 只有 248KB UB；CV 融合尾轴需 512B 对齐（纯 VV 32B）；UB overflow 是编译期错误；`tl.dot_scaled` 输出只支持 FP32、rhs 为 `[K,N]`、scale 为 `[N,K//32]` 且不转置；K 建议 64 对齐；`tl.arange`/block shape 必须 2 的幂；核数必须运行时查询（不硬编码 28/56）；外部指针参数不能假定别名；`disable_auto_inject_block_sync=True` 配合手工 `sync_block_*`；显式 `scope` 的 cube/vector 依赖必须手工同步；`activation_clamp` 等 per-call 标量建议 `do_not_specialize` 避免重复编译。
8. **最终产品形态硬约束**：**单个 Triton 融合算子、单次 forward 仅 1 个 device kernel，融合范围对标 AscendC MegaMoE 单 kernel `Process()`**（native 证据：`mega_moe_jit.cpp` 生成单个 `__global__ __mix__(1,2)` kernel，`forward.cpp` 每次只调用一次 `launch_kernel`，`mega_moe_entry.hpp` 内单次 `op.Process()` 覆盖 input prepare/dispatch/shared/GMM1+activation/GMM2/combine/unpermute）。内部按模块封装只为编译内联、代码维护和模块级测试；最终不能停留在多 kernel 串联。融合 kernel 内用角色分工、AIC/AIV `sync_block_*`、全局整数 flags/counters/credits、UDMA 信号等同步，禁止普通 store 跨核自旋 barrier / `atomic_xchg` / float atomics。
9. **W8A8 共享专家优先（2026-12-21）**：v0 必须同时支持 **W8A8 routed + W8A8 shared**。shared 是每 rank 本地 dense FFN（S 个专家对本地 B 个 token 全量计算，不需 dispatch/combine，不乘 `topk_weights`，不计入 `cumulative_local_expert_recv_stats`），权重 `[S,H,2I_s]`/`[S,I_s,H]` E4M3 + N-major E8M0，每专家输出单独 BF16 舍入后在 finalize 中 FP32 相加；`I_s` 可与 routed `I` 不同。它复用同一套 `e4m3×e4m3` `tl.dot_scaled` GMM1+MX quant+GMM2 模块，并最终并入同一融合 kernel。现有 native `fp8xfp8` 拒绝 shared 只是当前 native 产品门禁；Triton 独立模块不受此限制，后续接入公开 API 时仅为 triton 分支放宽。

---

## 1. 目标算子契约：本仓 MegaMoE

### 1.1 公开 API、参数与约束

来源：`experiments/megamoe/python/deep_ep_experimental/megamoe/api.py`、`README.md`、`validation.py`、`weights.py`。

公开入口（inference-only，原位写 `y`，返回 `None`）：

```python
def fp8_fp4_mega_moe(
    y, l1_weights, l2_weights, sym_buffer,
    shared_l1_weights=None, shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    recipe=(1, 1, 32), activation="swiglu",
    activation_clamp=None, fast_math=True,
    *, x=None, timer=None,
) -> None
```

便捷入口 `mega_moe(x, topk_idx, topk_weights, l1_weights, l2_weights, sym_buffer, ...)`；权重准备 `transform_weights_for_mega_moe(raw_l1, raw_l2)`。`recipe` 固定 `(1,1,32)`、`activation="swiglu"`、`fast_math=True`；反向/训练不支持。

主要维度/约束（`api.py::SymmBuffer.__init__`、`README.md`）：

| 符号 | 含义 | 约束 |
|---|---|---|
| `P` | EP world size | 2..128（`SymmBuffer`），`E % P == 0` |
| `B` | 每 rank token 数 | 1..65536（MTE 口径），各 rank 同序同容量调用 |
| `H` | hidden | 1024..8192，64 对齐（URMA 要求 256 对齐） |
| `I` | SwiGLU 后宽度 `intermediate_hidden` | 256..4096，128 对齐 |
| `K` | top-k | 1..32，1≤K≤E；同 token 专家不重复，**不支持 `-1` 无效槽** |
| `E` / `L` | 全局专家数 / 每 rank 路由专家 `L=E/P` | `L ≤ 128` |
| `S` | 每卡共享专家数 | 0..8（URMA 0..1） |
| `mma_type` | `"fp8xfp4"`（W4A8）或 `"fp8xfp8"`（A8W8） | native 当前门禁：共享专家仅 W4A8；**Triton v0 优先支持 W8A8 routed+shared，见增补计划**；无 BF16×BF16 GEMM |
| `topk_weights_type` | 路由权重乘的位置 | 0（默认，GMM2 后）或 1（GMM1/SwiGLU 后、量化前）；buffer 创建后固定，所有 rank 一致 |
| `activation_clamp` | SwiGLU clamp `C` | `None` 映射到 FP32 最大有限值 `0x1.fffffep+127`；非负、非 NaN host 实数，按值捕获 |

`SymmBuffer` 提供输入视图：

- `x`: FP8 E4M3 `[capacity, H]`
- `x_sf`: **packed int16** `[capacity, H/64]`，按字节重解释为 E8M0 `[capacity, H/32]`（每 int16 含两个 E8M0），不能做数值转换，只能 `view(uint8)`。
- `topk_idx`: int64 `[capacity, K]`（也接受 int32）
- `topk_weights`: FP32 `[capacity, K]`，可为负、可为 0
- `y`: 调用方预分配 BF16 `[B,H]`，不能与任何输入重叠
- `cumulative_local_expert_recv_stats`: 可选 int32 `[L]`，在**原值上累加**本次每个本地路由专家接收的 token 数（共享专家不计入）；原实现 `cumulative_stats.add_(result[1])` 且在 runtime stream 上 `record_stream`。

输入 `x` 两种形态：

1. 默认 `x=None`：使用 `sym_buffer.x[:B]` + `sym_buffer.x_sf[:B]`，FP8 数据已是量化后的，流水只做搬运/打包，**不能重新量化**。
2. 显式 BF16 `x [B,H]`：kernel 内先按参考算法量化为 MXFP8（block=32）再做 GMM，**不是 BF16 GEMM**。

### 1.2 数学与数值契约（必须逐条对齐）

本仓的权威数值参考：`reference.py`（NumPy oracle）、`golden.py`（CPU Golden 生成/比较）、`cascade.py`（NPU 算子级联参考）、`tests/test_reference.py`（边界锚点）。

#### 1.2.1 路由与专家归属

全局专家 ID 按 rank 连续分组：rank `r` 拥有 `[rL, (r+1)L)`。对 slot `k` 的专家 `e=topk_idx[b,k]`：

```text
dst_rank = e // L
local_expert = e - dst_rank * L
```

每个 `(token, slot)` 只有一个目标 rank（同 token 的 top-k 专家唯一）。CPU Golden 按 owner 顺序累加、按专家分组计算。

#### 1.2.2 输入量化 `quantize_input`（`reference.py:45`）

对每个 32 元素块 `b`（输入先舍入 BF16）：

```text
x_bf = bf16(x)                                # ties-to-even
a_b  = max_j |x_bf[j]|
e_b  = max(floor(log2(max(a_b, 2^-119))) - 8, -127)
s_b  = 2^e_b
q_j  = FP8_E4M3_RNE( clamp(|x_bf[j]| / s_b, 0, 448) * sign(x_bf[j]) )
scale_byte = e_b + 127  (uint8 E8M0，零块时为 0)
```

要点：

- 零块：`a_b=0` → `e_b=-127` → `scale_byte=0`、`q=0`（**不是 127**）。
- E4M3 转换是 **RNE（ties-to-even）**，饱和 ±448；`x` 必须先 BF16 舍入。
- `x_sf` 在 buffer 中是 packed int16 `[B,H/64]`，字节序直接 `view(uint8)` 得到 `[B,H/32]`（低字节在前）；解析/传递时不要做 FP32 数值转换。

#### 1.2.3 权重格式

原始 ND 权重与 scale：

| 投影 | 原始权重 | 原始 scale |
|---|---|---|
| GMM1 | `[L, 2I, H]` (FP8 E4M3) 或 `[L,2I,H/2]` (packed FP4 uint8) | `[L,2I,H/64,2]` E8M0（可来自 packed int16 `[L,2I,H/64]` 或 int32 `[L,2I,H/128]`） |
| GMM2 | `[L, H, I]` (FP8) 或 `[L,H,I/2]` (packed FP4) | `[L,H,I/64,2]` E8M0 |

FP4 E2M1 打包：**低 nibble 为偶数 K 元素，高 nibble 为奇数 K 元素**；每个字节 2 个值；E8M0 scale 每 32 个逻辑 K 元素一个字节，形状逻辑上 `[..., N, K/32]`（raw scale 的 N-major 正好匹配 `tl.dot_scaled` 的 rhs_scale 方向，无需转置）。

GMM1 的 N 维原始语义为 `[gate | up]`：前 `I` 列是 gate，后 `I` 列是 up。共享专家权重为 2D（`S=1`）或 3D（`S` 个），支持独立 `shared_intermediate_hidden`（现有测试 `urma_shared_shapes` 用共享 `I=512`、路由 `I=256`）。

`weights.py` 的权重量化/更新语义与 `transform_weights_for_mega_moe` 的 NZ 结果是 Ascend C 路径专用；Triton 路径应另建 ND 布局预处理（见 §4.2），不要直接把 `npu_format_cast` 得到的 NZ 权重交给 Triton 的线性寻址。

#### 1.2.4 单专家前向（`reference.py:101`、`cascade.py:266-290`）

```text
C1 = bf16( x @ W1^T )                         # GMM1 结果必须先 BF16 舍入！
gate, up = split(C1, 2, axis=-1)              # gate=C1[:, :I], up=C1[:, I:]
C = activation_clamp (None -> FP32_MAX)
gate = min(gate, C)                           # 只裁上界
up   = clip(up, -C, C)                        # 双向裁
a = gate / (1 + exp(clip(-gate, -80, 80))) * up   # SwiGLU，FP32；等价 gate * sigmoid(gate) * up
if topk_weights_type == 1:                    # 提前乘权（FP32）
    a = a * route_weight[:, None]
a_bf = bf16(a)
a_q, a_sf = MXFP8_quant_block32(a_bf)         # 再次 BF16 舍入后量化；见下
z = bf16( a_q @ W2^T )                        # GMM2 结果也 BF16 舍入
if topk_weights_type == 0:                    # 默认后乘权，在最终 FP32 归约时乘
    contribution = z * route_weight[:, None]  # 语义上 FP32 累加
```

注意：

- `a` 的乘法/加法顺序为 `gate * sigmoid(gate) * up`（参考实现用 `gate/(1+exp(clip(-gate,-80,80))) * up`；`reference.py:107`）。
- `a` 在量化前先 `bf16(a)`；`MXFP8_quant_block32` 内部还会做一次 `bf16`（幂等），但 **GMM1 输出的 BF16 舍入不能省**。
- `topk_weights_type=1` 的乘权发生在 FP32 激活上、**BF16 舍入和 MX 量化之前**；`type=0` 在 GMM2 的 BF16 输出之后、最终 FP32 归约中乘权。`tests/test_reference.py::test_route_weight_does_not_commute_with_fp8_quantization` 明确验证两者不等价。
- 共享专家不乘路由权重，输出同样为 BF16（`z_shared = bf16(...)`）。

#### 1.2.5 Combine / 最终归约（`reference.py:115`、`golden.py:179-210`）

```text
acc_fp32[token] = Σ_{k: 路由槽} w_k * FP32(z_{token,k})       # type0: w_k=g；type1: w_k=1
                + Σ_{s: 共享专家} FP32(z_shared_s[token])    # 不加权
y[token] = bf16(acc_fp32[token])                              # 最终只舍入一次，RNE
```

- 每个路由槽的 `z` 已经是 BF16 舍入后的值（转 FP32 参与累加）。
- 共享专家输出各自 BF16 舍入后转 FP32 相加。
- 路由专家按专家/owner 顺序累加；不同 FP32 加法顺序会带来微小差异，验收按 `golden.compare` 容差（`diff_thd=0.01, pct_thd=0.05, max_diff=0.1`）及 `accuracy.py` 判断，但**中间 BF16/MX 舍入顺序必须一致**，否则量化误差会放大。
- `cumulative_local_expert_recv_stats[local_e]` 精确等于本次从所有源 rank 收到并路由到该本地专家的行数（同 token top-k 不重复，计数不会重复）；共享专家不计入。

### 1.3 验收与现有测试入口

- CPU-only（本机可跑）：
  - `experiments/megamoe/tests/test_reference.py`、`test_golden.py`、`test_public_api.py`、`test_store.py`、`test_timer.py`、`test_packaging.py` 等。
  - `golden.py` 可完全离线生成 Golden：`python -m deep_ep_experimental.megamoe.golden --config smoke --ep-size 2 --ranks 0-1 ...`（配置见 `configs/smoke.json`：`B=1,17,96; H=1024,I=256,E=8,K=2,S=0`）。注意现有 `golden.py` 的 routed 权重 fixture 固定 FP4（`make_weights` 默认），只有 shared 支持 `shared_fixture="native-fp8"`；Triton W8A8 v0 同时覆盖 routed+shared，需要新增/参数化 **W8A8 native_fp8 fixture/oracle**（routed 与 shared 都用 `make_weights(native_fp8=True)`），不能破坏旧 golden 语义。
- 设备侧（后续在 950 上跑）：
  - NPU cascade：`cascade.CascadeReference.forward()` 用 `npu_moe_init_routing_v2` + `npu_grouped_matmul` + `npu_dynamic_mx_quant` + `npu_moe_finalize_routing` 拼接同构参考。
  - `configs/deepseek_v4_pro.json`（`H=7168,I=3072,E=384,K=6,S=0`，`B=96/4096`）、`deepseek_v4_pro_shared1.json`、`deepseek_v4_1.json`、`ep32_bs96.json`、`smoke.json`、`model_1.json`。
  - `scripts/check_ep32_replay.py`、`scripts/batch_launch.py` 用于多机测试（Triton v0 可先不覆盖 EP32 分层）。

---

## 2. 可用 Triton / Triton-distributed-ascend 能力盘点

### 2.1 运行环境、初始化与仓库边界

依据 `Triton-distributed-ascend/API_REFERENCE_zh.md`、`docs_ascend/zh/getting-started/*`、`tutorials/ascend/utils.py`、`tutorials/ascend/README_zh.md`：

- 仅支持 Ascend 950PR/950DT；需 CANN 9.1+/9.2、匹配的 PyTorch/torch_npu；`TRITON_USE_ASCEND=ON` 从 Triton-distributed-ascend 构建/安装 Triton，`AscendNPU-IR/build/bin` 加入 `PATH`，并安装匹配的 `shmem` Python wheel。
- 导入与初始化：

```python
import shmem as ash
from triton_dist.language.extra import libshmem_device as sh   # 跨平台代理，Ascend 调到 libaclshmem_device
from triton_dist.language.extra.ascend import libaclshmem_device  # Ascend 专用入口
import triton_dist.language as dl
from triton.language.extra.cann import extension as al

# 必须在 aclshmem_init 之前配置 QP（若使用多 QP）
# ash.aclshmemx_set_qp_num(ash.OpEngineType.UDMA, qp_num)

ash.set_conf_store_tls(False, "")
attr = ash.InitAttr()
attr.my_rank = rank
attr.n_ranks = world_size
attr.local_mem_size = heap_bytes          # 2MiB 对齐，<= 40GB
attr.ip_port = f"tcp://{ASH_MASTER_ADDR}:{ASH_MASTER_PORT}"  # 兼容 tcp6://[...]
attr.option_attr.data_op_engine_type = ash.OpEngineType.UDMA   # 950 推荐 UDMA；MTE 也支持
assert ash.aclshmem_init(attr) == 0

peer_buf   = ash.aclshmem_create_tensor(shape, dtype=..., device_id=local_rank)
signal_buf = ash.aclshmem_create_tensor(shape, dtype=torch.int32, device_id=local_rank)
# ... 使用 Triton kernel ...
ash.aclshmem_free_tensor(signal_buf)
ash.aclshmem_free_tensor(peer_buf)
ash.aclshmem_finalize()   # 所有 rank 集体调用
```

- 常量：`SHMEM_PAGE_SIZE = 2 MiB`，`ACLSHMEM_MAX_LOCAL_SIZE = 40 GiB`（`tutorials/ascend/utils.py:21-25`）。所有 rank 必须以相同参数、相同顺序集体创建/释放对称 tensor；`aclshmem_malloc/free` 是集合语义；堆上限 40GB。
- 多 rank 监听：`HCCL_NPU_SOCKET_PORT_RANGE=auto` 可避免节点内端口冲突；`ASH_MASTER_ADDR/PORT` 是 SHMEM bootstrap 端口，独立于 `MASTER_PORT`。
- 注意：**同一进程只能有一个 SHMEM runtime**；`deep_ep._runtime.Runtime` 的 `_OWNER` 和 `_native.py` 的打包 SHMEM 校验都会阻止第二份 SHMEM 库/会话。详见 §3.3。

### 2.2 通信原语与阻塞/顺序语义

依据 `API_REFERENCE_zh.md`、`python/triton_dist/language/distributed_ops.py`、`python/triton_dist/language/extra/ascend/libaclshmem_device.py`、`docs_ascend/zh/api/triton_dist_semantics.rst`。

#### 2.2.1 Triton-distributed 语言原语（`dl.*`）

| API | 关键语义/限制 | 在 MegaMoE 中的用途 |
|---|---|---|
| `dl.rank(axis=-1)` / `dl.num_ranks(axis=-1)` | 当前 PE / 总 PE，int32 | 取 rank/world |
| `dl.symm_at(ptr, rank)` | **只能传标量指针**；返回目标 rank 同偏移的远程指针，结果可按普通 Triton 指针做 `tl.load/tl.store` | MTE 路径远程读写；**不能作为 UDMA `dst` 使用** |
| `dl.wait(barrierPtrs, numBarriers, scope, semantic, waitValue=1)` | **阻塞轮询**；Ascend 实际统一 `scope="sys"`；`semantic` 建议 `acquire`；**非消耗**，只读不复位；`barrierPtrs` 必须是标量指针，相邻槽 64B 对齐（int32 步长 16，int64/uint64 步长 8）；返回 `int32 token` | 等待数据就绪/credit/完成信号 |
| `dl.consume_token(value, token)` | 编译期依赖锚点，运行时零开销；**漏掉会被编译器把 wait 当死代码删掉** | `wait` 后必须把 token 注入后续读取的数据/指针 |
| `dl.notify(ptr, rank, signal=1, sig_op="set", comm_scope="inter_node")` | Ascend 仅允许 `int32/int64/uint64` 指针；`int64/uint64` 仅 `set`（`add` 仅 950）；本端信号写完成即返回，**不等待对端读取** | 发布 ready/done、credit 回传；适合 epoch `set` |
| `dl.atomic_add/...` | 对本地内存做原子操作；`atomic_add` 目标是本地内存，避免所有 rank 竞争同一远端地址 | 本地计数、归约辅助 |

标准正确模式：

```python
token = dl.wait(sig_ptr, 1, "sys", "acquire", waitValue=epoch)
ready_ptr = dl.consume_token(data_ptr, token)
data = tl.load(ready_ptr + offs)
```

#### 2.2.2 ACLSHMEM 设备端 API（`libaclshmem_device` / `libshmem_device`）

`libaclshmem_device.py` 关键接口与约束：

- **RMA**：
  - `putmem(dest, source, bytes, pe)`：**阻塞**，返回时数据已到远端；`dest` 为远端对称地址（传本地 symmetric tensor 的指针 + 偏移，按 `pe` 翻译）；`source` 可为本地 GM 或 shmem；不支持指定 `qp_id`。
  - `getmem(dest, source, bytes, pe)`：阻塞远端读；`source` 为远端对称地址，`dest` 为本地地址。
  - `putmem_nbi` / `getmem_nbi`：高层非阻塞，忽略 `qp_id`（会发 warning），必须 `quiet()`。
  - `putmem_nbi_lowlevel(dest, source, bytes, pe, qp_id=None, *, transport)` / `getmem_nbi_lowlevel`：`transport` 编译期常量（`UDMA`/`ROCE`/`MTE`，不能 `AUTO`）；UDMA/RoCE 可用 `qp_id`；MTE 不允许 `qp_id`；必须用匹配的 `quiet_lowlevel` 完成。
  - `putmem_nbi(..., qp_id)` 高层忽略 QP，**多 QP 必须用 `*_lowlevel`**。
  - `putmem_signal_nbi_lowlevel(dest, source, nbytes, sig_addr, signal, sig_op, pe, qp_id=None, *, transport=UDMA)`：仅 UDMA、仅 `ACLSHMEM_SIGNAL_SET`、`sig_addr` 必须是 `uint64*`、`signal` 为 `uint64`；阻塞/完成仍用 `quiet_lowlevel(pe, qp_id, transport=UDMA)`；**数据+sig 同请求**，适合 tile/segment 就绪通知。
  - `putmem_signal` / `putmem_signal_nbi`：高层版本（int32 信号）；可用于一般 put+signal；注意 `sig_addr` 类型与信号槽对齐。
  - `quiet()`：等待高层通用路由提交的操作完成；`quiet_lowlevel(pe=None, *, transport, qp_id=None)`：MTE 为核级完成（省略 pe/qp），UDMA/RoCE 为指定 (pe, qp) 完成。
  - `fence()`：本端内存顺序屏障（阻塞本端前序 load/store 完成/可见，不等对端）；MTE 路径必须 `store → fence()/quiet_lowlevel(MTE) → notify`；阻塞式 `putmem` 返回后不需要再 fence。
  - `signal_op(sig_addr, signal, sig_op, pe)`：int32 远端信号更新，无 nbi；`signal_wait_until(sig_addr, cmp_, cmp_val)`：本地阻塞轮询比较。
  - 标量原子：`atomic_op`、`atomic_fetch_op`、`atomic_compare_swap`；`transport=AUTO` 路由顺序 MTE→RoCE→UDMA；950 支持 `fp32`/int64 等更多组合；HNS_1825 RoCE 原子有额外限制（见 API 文档）。
  - 标量/指针：`remote_ptr(local_ptr, pe)`（同 `symm_at`）、`g`、`int_p`。
- **同步/屏障**：
  - `barrier_all()` / `barrier(team)`：`cube_and_vector` 跨 PE 会合屏障；**不排空 UDMA**，进入前应先 `quiet_lowlevel` 完成各 peer/QP；
  - `barrier_all_vec()` / `barrier_vec(team)` / `sync_vec_all()`：vector 核屏障；
  - `sync(team, transport=AUTO|ROCE)` / `sync_all(transport=AUTO|ROCE)`：显式 `transport=UDMA/MTE` 被拒绝（SHMEM 无 UDMA sync 入口）；同样不等待未完成 UDMA；
  - `barrier` 算法是集中式 pull，内部处理快 peer 进入下一轮 barrier 的 `cmp_val+1` 情况（`triton_dist_semantics.rst`）。
- **Core type 标注**：RMA、putmem_signal、UDMA quiet、原子操作等标注为 `vector`；barrier/sync/fence/quiet/signal_op/wait 为 `cube_and_vector` 或 `cube_or_vector`；在混合 kernel 中编译器据此拆分函数。`dl.symm_at`/`dl.wait`/`dl.notify` 走 Distributed Dialect，不依赖 `remote_ptr`。

#### 2.2.3 通信硬约束（来自教程与文档，必须遵守）

1. **UDMA 一核一 `(peer, qp)`**：同一个 peer 的同一个 QP 的 put/quiet 必须由同一核发起；多核并发读写同一 peer 单 QP 会破坏信号槽/数据（`reverse_all2all.md` 常见问题、`moe-dispatch-udma.py` 路由表、`test_rma_transport_runtime.py` 注释）。只使用默认单 QP 时，每个 peer 分配唯一一个发送核（`alltoallv-gmm-udma` 的 `program p` 对应第 p 个远端 rank）；需要多核时先在 init 前配置 `QP_NUM` 并用低层 `qp_id`，每个 `(peer, qp)` 仍只归属一个核。
2. **UDMA 不能发给自己**：`r == rank` 的本地数据走本地 MTE/store 拷贝（`moe-combine-udma.py:206`、`reverse-all2all.md`、`gmm-alltoallv-udma.py` 将本 rank 行直接写 output）。本地 shmem ↔ 本地 GM 也必须走 MTE 路径，不能用 UDMA。
3. **UDMA 请求大小上限**：单次 `putmem` 最多 256MiB（`tutorials/ascend/README_zh.md`、`alltoallv-gmm-udma.py` `UDMA_MAX_BYTES=256*1024*1024`、`moe-dispatch-udma.py` 校验 `TILE*d*2`）；长段要按行/元素切块并在每个 peer/QP 正确 `quiet`。
4. **UDMA `dst` 是本地对称偏移，不是 `symm_at` 指针**；且 RMA 地址翻译必须基于**完整对称分配基址**，不能传一个 rank-local 长度依赖 subview 作为基址（`moe-combine-udma.py:440-442` 注释）。在 kernel 里传对称 tensor 基指针 + 偏移即可（SDK 内部按当前指针减 heap_base 与 `pe` 翻译）。
5. **完成与顺序**：
   - `putmem`（阻塞）返回即数据到达远端；`putmem_nbi`/`lowlevel` 必须 `quiet(pe, qp)` 后才能复写源 buffer 或发下一个依赖信号；`quiet` 只表示本端发送完成，不等于远端已消费；远端可见性由信号 + 远端 `wait/acquire` 保证。
   - SO 强序提交 != 远端到达；`quiet` != barrier；`sync/barrier` 不排空 UDMA。
   - `putmem_signal_nbi_lowlevel` 的信号更新在数据写完成后由 UDMA 引擎完成，但 `.so` 仍需 `quiet_lowlevel` 做本端队列回收（教程中每个组发送后先 `quiet_lowlevel` 再 `dl.notify` 或直接用 signal；`alltoallv-gmm` 选择 `putmem_nbi` + `quiet_lowlevel` + `dl.notify` 以统一组粒度）。
6. **信号槽布局**：每槽独占 cacheline。`dl.wait` 的 `numBarriers` 会按 64B 步长读取多个槽（`int32` 步长 16，`int64/uint64` 步长 8）；`moe-dispatch-udma.py` 注释称目标 Ascend950 cache line 256B，使用 `SLOT = 32` int64 words（256B）。保守做法：每槽至少 64B 对齐，若同一时刻不同 rank/核写相邻槽，使用 256B 间距避免 false sharing；不要在 64B 步长内混用不同字段。
7. **信号协议设计**：
   - `dl.wait` 非消耗、不复位；多 waiter 读同一槽安全；
   - 环形复用 buffer 必须有唯一 credit 回传者（consumer 读完 `notify(..., 0)` 或写回递增 generation/credit）；不复用的“一次性槽”用唯一地址或 **epoch 单调递增值**（`set` 同值无害、旧值小于新值，避免 reset 竞态），每次 forward `epoch += 1`，workspace 创建时清零一次并 `dist.barrier()` 对齐；
   - 不要用会被多个核写坏的 `add` 计数器（除非确认每个事件恰好一次且无丢/重；`gmm-alltoallv-udma.py` 明确记录了 `topk=8` 丢 `add` 导致挂死，改用每 tile `set` 唯一槽）。
8. **MPI / QP 配置**：`configure_udma_qps(qp_num)` 内部调用 `aclshmemx_set_qp_num(UDMA, qp_num)` 和可选 `aclshmemx_set_qp_net_layer`，必须在 `aclshmem_init` 前、所有 rank 一致；环境变量 `QP_NUM`、`QP_SET_NET_LAYER`、`QP_NET_LAYERS` 及分 tier QP 配置见 `tutorials/ascend/README_zh.md`。UDMA relay（`*_relay`）需要 SHMEM/编译器开启 relay，默认构建未开启。
9. **跨机/拓扑**：`alltoallv-gmm-udma` / `moe-dispatch-udma` 展示 node/frame 分层 QP 选择与网络层选择；UDMA 跨节点能力依赖 SHMEM 拓扑和网络配置。先以 UDMA 默认单/多 QP 本机/机框验证，部署目标明确后按教程选择 `INTRA_NODE/INTER_NODE/INTER_FRAME_QP_NUM`；不要硬编码 peer 顺序导致 incast（可用 `dist_swizzle2d` 的 rank 旋转思路）。

### 2.3 计算原语与 Triton-Ascend 扩展接口

#### 2.3.1 `tl.dot_scaled`

来源：`triton-ascend/python/triton/language/core.py:2064`、`semantic.py:1653-1727`、`third_party/ascend/lib/TritonToLinalg/TritonOpConverter.cpp:3114`、`docs/zh/python-api/_ascend_constraints.py:776-795`、`mojo_opset/npu_kernels_3/.../gmm_swiglu_quant.py`。

签名/参数：

```python
acc = tl.dot_scaled(
    lhs, lhs_scale, lhs_format,      # lhs 2D [M,K] or packed; lhs_scale [M,K/32]
    rhs, rhs_scale, rhs_format,      # rhs 2D [K,N]; rhs_scale [N,K/32] (不转置!)
    acc=acc,                         # 可选，FP32，形状 [M,N]
    fast_math=False,
    lhs_k_pack=True, rhs_k_pack=True,
    out_dtype=tl.float32,            # 只支持 float32
)
```

关键规则/坑：

- 支持格式：`e4m3`、`e5m2`、`bf16`、`fp16`、`e2m1`；FP4 E2M1 打包为 uint8，**低 nibble 为第一个逻辑 K 元素**；`lhs_k_pack`/`rhs_k_pack` 在 Ascend 上不支持设为 False（文档 `_ascend_constraints` 标注 not supported；默认 True）。
- `tl.dot_scaled` 只支持 `out_dtype=tl.float32`（其他 dtype 编译期报错；`test_dot_scaled_operand_types.py`）。
- **Scale 类型/形状歧义**：
  - Python 校验 `verify_scaled_shape` 用 `scale_factor = 16 if lhs_scale.dtype.is_fp8e4nv() else 32`；因此若 scale 传 `uint8/int8`（E8M0 字节，推荐），形状为 `[M,K//32]`、`[N,K//32]`；若 scale 本身是 `float8_e4m3`（E4M3 浮点 scale），形状才是 `[M,K//16]`。
  - 文档 `_ascend_constraints.py` 写“fp8 data types … scale shape [M,K//16]”容易误导；以 `semantic.py` 的 dtype 判断和测试为准：**MegaMoE 的 E8M0 scale 必须传 uint8/int8，形状 `[...,K//32]`**。
  - `tl.dot_scaled` 的 scale 语义就是 E8M0：`2^(code-127)`，code=127 为 1；与 `reference.py` 完全一致。
- **原生 MX lowering 支持范围**（`TritonOpConverter.cpp:3132-3145`）：
  - `isFP8Input`: lhs 和 rhs 都是 `E4M3/E5M2`；
  - `isFP4Input`: lhs 和 rhs 都是 `E2M1`；
  - 另外要求 `lhs_k_pack && rhs_k_pack`、scale 为整数 8-bit、dst 为 2D FP32、FP4 packed 存储 K ≥ 64 bytes（128 个 FP4 逻辑元素）。
  - **e4m3 × e2m1 不满足以上任一条件，走通用分解路径**（unpack FP4→BF16，FP8→BF16，scale 展开，`linalg::MatmulOp`）；不是原生 `MatMulMxOp`。
  - 通用分解路径中 `fast_math=False` 会处理 E8M0 code=0 和 scale NaN 的严格语义；`fast_math=True` 使用 index 移位近似。原生路径走 `hfusion::MatMulMxOp`，其 `fast_math` 处理需实测确认。
- **K / 布局约束**：
  - rhs 必须是 `[K,N]`，rhs_scale 必须是 `[N,K/32]`，**不要转置 rhs_scale**（`gmm_swiglu_quant` 注释明确）；
  - 文档要求 K 为 64 的倍数；`gmm_swiglu_quant` 输入校验只要求 K%32==0，并通过 `_stage_tiles` 选取 `BLOCK_K` 整除 K（测试有 K=96, BLOCK_K=32 的案例）。MegaMoE API 保证 `H%64==0`、`I%128==0`，所以 GMM1 的 K=H、GMM2 的 K=I 都满足 64 对齐；仍建议校验 K%64==0 并选择 **2 的幂且整除 K** 的 `BLOCK_K`（>=32/64），避免 scale k 轴尾部越界/硬件 fault。
  - 文档 `_ascend_constraints` 标注推荐输入范围 `[-5,5]`（避免 scale/数值极端；MegaMoE 测试数据权重 std 较小、激活有限；极端压力测试要关注 E8M0 0/255 与 NaN 边界）。
- **推荐 compile hint**：`tl.extra.cann.extension.compile_hint(x_tile, "dot_pad_only_k")`（`gmm_swiglu_quant.py` 对 lhs tile 使用）；普通矩阵乘教程用 `compile_hint(accumulator, "matmul_at_least_once")`。`compile_hint` 属于 Ascend 扩展，用于布局/padding/流水提示，不是语义操作。
- **原生指令对 scale/UB 的约束**：`gmm_swiglu_quant.py` 注释指出 `BN/BK` 必须是 2 的幂（非 2 的幂 scale tile extent 会触发 AIC cube 指令 fault），非 2 的幂 `BM` 在 `BN=128` 时可能导致 quant epilogue UB overflow；请保持 `BLOCK_N`、`BLOCK_K` 为 2 的幂，`BLOCK_M` 在 grouped/quant 场景取 2 的幂。

#### 2.3.2 Triton-Ascend 扩展接口（`triton.language.extra.cann.extension` / `al`）

依据 `triton-ascend/docs/zh/python-api/triton.language.extra.cann.extension.rst`、`_ascend_constraints.py:953-1073`、`docs/zh/programming_guide/cv_fusion_operator.md`：

| API | 用途/限制 |
|---|---|
| `al.scope(core_mode="cube"\|"vector")` | 混合 kernel 中显式划分 Cube/Vector scope；每个 kernel 支持一个 cube scope + 一个 vector scope，二者并行执行；跨 scope 数据依赖必须用 `sync_block_set/sync_block_wait` 显式同步 |
| `al.sync_block_set(sender, receiver, event_id, sender_pipe=None, receiver_pipe=None)` | sender/receiver 为 `"cube"`/`"vector"` 且不同；`event_id` 0..15；必须在匹配 sender core type 的 `al.scope` 内；每调用递增 event counter |
| `al.sync_block_wait(sender, receiver, event_id, ...)` | 等待并递减计数；event_id 与 set 匹配；必须在匹配 receiver core type 的 scope 内 |
| `al.sync_block_all(mode, event_id)` | `mode in {"all_cube","all_vector","all","all_sub_vector"}`；event_id 0..15；用于全核同步（如 `moe-dispatch` 的 planner 收尾） |
| `al.sub_vec_id()` / `al.sub_vec_num()` | 本 AI Core 内 Vector 核序号 / 每 AIC 的 AIV 数；**仅在混合 AIC+AIV kernel 有效**；纯 Cube/纯 Vector kernel 调用会编译错误 |
| `al.compile_hint(ptr, hint_name, hint_val=None)` | 传 Ascend 编译提示，如 `"matmul_at_least_once"`、`"dot_pad_only_k"`、`"hivm.multi_buffer"`、`"overflow_mode"` |
| `al.multibuffer(src, size)` | 对已有 tensor 设置多缓冲，当前只支持 size=2 |
| `al.parallel(..., bind_sub_block=...)` | 特殊并行循环；循环体内不能有依赖/冲突，最多一个 compute op；`bind_sub_block=True` 在 950 上可用性依赖目标/配置，不建议作为默认简单写法 |
| `al.extract_slice / insert_slice / get_element` | UB 内局部切块/拼接，用于避免大 accumulator 导致 UB overflow（attention 教程用 extract/insert slice） |
| `al.copy / copy_from_ub_to_l1 / fixpipe` | buffer language 数据搬运（UB→L1、L0C→UB 等）；`copy` 要求源在 UB、目标 L1/UB，同 dtype/shape；`fixpipe` L0C→UB；需要 `triton.extension.buffer.language`（`bl`）显式 buffer 管理时使用 |
| `al.gather_out_to_ub / scatter_ub_to_out / index_put / index_select_simd` | 950 专用离散 gather/scatter 扩展；dtype 限 fp16/bf16/fp32（index_put/scatter/gather），index_select 不支持尾轴；不检查越界 |
| `al.cast(..., overflow_mode=...)` | Ascend 扩展 cast；默认浮点降精度 RTNE；整数可指定 `overflow_mode="saturate"`；`al.sort` 只用尾轴（大 shape/多维 `tl.sort` 可能精度问题） |
| `triton_dist.jit(core_ratio=(cube,vector))` | Ascend 编译属性 `distributed.core_ratio`，合法比例 `(0,1),(1,0),(1,1),(1,2)`；普通 `@triton.jit` 教程也广泛可用；`core_ratio` 参与 cache key |
| `tl.extra.cann.libdevice.rint(x)` | round-half-to-even（RNE）；`quant.py` 用它实现 banker's rounding；与 `reference.py` 的 ties-to-even 对齐时显式使用 |
| `tl.extra.cann.libdevice` 其他数学函数 | exp2/log2/exp/fast_* 等，支持平台/编译模式约束见 `_ascend_constraints` |

注意：`triton_dist.jit` 会自动链接 `libshmem_device` 外部库并安装 post-compile hook；使用 `dl.*` / `libshmem_device` 的 kernel 应运行在从 Triton-distributed-ascend 构建的 Triton 环境中（`triton_dist` 依赖其 `_C.libtriton.distributed` 和 AscendNPU-IR lowering），不要假设独立 `triton-ascend` 发行包具备分布式方言。

#### 2.3.3 编译选项（Ascend 950 相关）

`triton-ascend/docs/zh/environment_variable_and_compiler_options_reference.md:255-350`：

- `compile_mode`: `"simd"`（常用常规路径）、`"simd_simt_template"`（默认）、`"simt_only"`（仅 950）。通信/混合教程多显式用 `compile_mode="simd"`。
- `enable_mixed_cv`: 开启 950 mixed CV 路径；教程中混合 Cube+Vector kernel 使用 `True`。
- `enable_dynamic_cv_pipeline`: 950 默认 `True` 的 DynamicCV 流水优化；其生效时内部会设置 `set_workspace_multibuffer=0`、`enable_mixed_cv=True`、`disable_auto_inject_block_sync=True`；若 kernel 需要自己管理同步/流水，教程使用 **`enable_dynamic_cv_pipeline=False`** + 显式 `enable_mixed_cv=True` + `disable_auto_inject_block_sync=True`（见 `alltoallv-gmm-udma.py:321-326`、`gmm-combine-udma.py:1114-1115`、`dispatch-gmm-udma.py:757-762`）。
- `disable_auto_inject_block_sync`: 使用 `sync_block_all/set/wait` 时**必须**设 `True`，否则编译器自动插入核间同步与手写同步冲突。
- `multibuffer`: 总开关（默认 True）；`num_stages=1` 也会关闭自动多缓冲；`Config(..., multibuffer=False)` 可在 UB 紧张时关闭；`multibuffer_mode={"gm":..,"l1":..,"l0c":..,"ub":..}` 可细粒度控制。
- `enable_preload`: 教程 `dispatch-gmm-udma` 设 True，`gmm-combine-udma` 设 False；按实测调。
- `num_warps` 仅纯 SIMT 路径有效；Ascend 不为 GPU 的 `num_warps/num_stages` 自动调优，不要照搬 GPU 配置；`triton_dist.tune.autotune` 的 Ascend 实现用 `torch.npu.Event`、多 rank 取 max。
- `template`/debug：`TRITON_COMPILE_ONLY=1`、`TRITON_KERNEL_DUMP`、`TRITON_DEBUG=1`、`ENABLE_PRINT_UB_BITS=1`（查看 UB 占用）；`TRITON_INTERPRET=1` 不支持分布式/原生 dot_scaled，仅适合普通 Python 逻辑单测。

### 2.4 教程样例与 MegaMoE 阶段映射

`tutorials/ascend/` 下样例（均按你说明可运行且精度正常，本报告不运行）：

| 样例 | 可复用的模式/关键点 | 对应 MegaMoE 阶段 |
|---|---|---|
| `moe-dispatch-udma.py` | 常驻单 kernel 的 packers→senders→consumers 角色划分；每源/每目的 ring + stage 双缓冲；`TILE/STAGE_DEPTH/WINDOW`；`putmem_signal_nbi_lowlevel` 用 `epoch*2^32+tile` uint64 信号；每 `(peer,qp)` 单 issuer；本地 self copy 到 output；接收任务表按 tile/expert 切分 | Dispatch 的完整参考（尤其大容量流式/多 QP/元数据路由） |
| `moe-combine-udma.py` | 直接 UDMA bucket put 到最终 returned 布局；新增 `putmem` 阻塞副本作为 completion（避免 quiet 的额外同步）；self bucket 本地 MTE 拷贝；`barrier_all_vec`；`scatter_sum` 归约到输出 | Combine 回源 + 最终归约 |
| `alltoallv-gmm-udma.py` | 向量 scope 做 local copy + 每 peer 一个 UDMA issuer；`putmem_nbi` + `quiet_lowlevel(UDMA)` + `dl.notify(ready)`；`publish_plan` 按 expert group 发布/等待；Cube scope 持久 grouped GEMM（`tl.dot`）；显式 `scope(core_mode=...)`、compile options；`_build_dispatch_routes`/`_build_gmm_metadata` host 表生成 | Dispatch + GMM1（改成 `tl.dot_scaled` + activation/quant）与重叠调度 |
| `gmm-alltoallv-udma.py` | 反向：GMM 计算结果按 (expert, source) 分段，overlap GEMM 与 UDMA 回传；每 segment/tile readiness slot（`set` 单调 sequence 防丢）；`KernelLauncher` 编译缓存/stream 复用；`OutputTailGuard`；`puts_per_drain` 控制窗口 | GMM2 + Combine 回源（低延迟重叠） |
| `gmm-combine-udma.py` | 单混合 kernel 内 Cube GMM + AIV0 publish + AIV1 batch_send + AIV1/AIV0 reduce；`sync_block_set/wait` cube→vector；`finish_round` 跨 rank ack；`single_reduce_tokens` FP32 归约 | 融合 GMM2+UDMA+reduce 的模板（v1 性能路径） |
| `dispatch-gmm-udma.py` | 独立 metadata kernel：路由求逆、count_matrix 用阻塞 `putmem` + `signal_op` 交换、offset/tile 表；主 fused body 分 wave（producer pack -> UDMA send -> 双 AIV 接收/restore + Cube GMM）；epoch 计数；counts 异步拷回 host；workspace 复用 | 元数据/计数交换与 fused Dispatch+GMM 参考；注意它用 `putmem`+`signal_op` 做小 count matrix 交换，和 MegaMoE 路由元数据最接近 |
| `gemm-reduce-scatter-udma.py` / `allgather-gemm-udma.py` | UDMA 跨卡整块交换 + MTE 本地自环/消费者细粒度流水双链路；`barrier_all_vec`/notify 混合；tile 切分与 credit | 若需要双链路/流式 staging 的补充参考 |
| `allgather-gemm.py` / `gemm-reduce-scatter.py` | 纯 MTE 的 `dl.symm_at` + `tl.store` + `fence` + `notify/wait` 模式 | MTE 备选/本地通信参考 |

`mojo_opset` 参考：

- `npu_kernels_3:mojo_opset/kernels/npu_a5_triton/gmm_swiglu_quant.py`：**与 MegaMoE GMM1 最接近的现成实现**（grouped matmul + SwiGLU + MXFP8 quant，forward-only，950，`tl.dot_scaled` 双 accumulator，weight `[E,K,N]` + N-major scale `[E,N,K/32]`，`group_list` int64 cumsum）。差异见 §4.6。
- `mojo_opset/kernels/npu_a5_triton/moe_finalize_routing.py`：纯 Vector 的 MoE 路由归约/共享相加模板；A5 256KB UB 的 `BLOCK_H` 上限（bf16 4096 / fp32 2048）、`STATIC_TOPK<=32` 展开、stride 与 mask 写法，可用于最终 finalize kernel。
- `mojo_opset/kernels/npu_a5_triton/group_gemm.py`：普通 `tl.dot` grouped GEMM 的 diagonal swizzle 与空组跳过；`quant.py` 的 `rint`/动态量化写法；`swiglu.py` 的 `silu` 写法。
- `mojo_opset/kernels/npu_a5_triton/indexer_k_norm_rope_store.py`：`tl.cast` 到 FP8 时 NaN 被映射为 0 的后端坑（有限数据契约下可忽略，但做 NaN 处理时需显式写 code 127）；E8M0 scale 打包处理方式。

### 2.5 Triton-Ascend 通用注意事项（汇总）

来自 `triton-ascend/docs/zh/programming_guide/*`、`FAQ.md`、`migration_guide/*`、`DEBUG_GUIDE/ub_overflow.md`：

1. **核数/分核**：
   - 纯 Vector kernel 用 `driver.active.utils.get_aivector_core_num()` / `get_device_properties()["num_vectorcore"]` 作为 grid；混合 Cube+Vector kernel 用 `get_aicore_num()` / `num_aicore`，运行时按 1 AIC : 2 AIV 调度；不在 950 上硬编码 28/56，必须查询。
   - grid 尽量等于物理核数，在 kernel 内 `for task in range(pid, total, ncore)`；grid 远大于物理核会多轮下发开销；有顺序依赖/未通过安全分析的 kernel 不要依赖自动多波映射。
2. **UB/L1 与尾轴对齐**：
   - 950 UB 248KB、L1 512KB（`programming_guide/index.md:441-448`）；`multi-buffer` 默认开启会按倍数增加 UB 占用，UB overflow 编译期报错；UB 紧张时降 tile / 临时张量 / 关闭 multibuffer / 用 `extract_slice` 切 accumulator。
   - 尾轴对齐：VV 类 32B 对齐，CV 类（Cube+Vector）512B 对齐；不满足会硬件补齐，非对齐 shape 性能明显变差，可用“借轴转置”或 `insert_slice` 重排。Tensor 尾轴为 small/odd（MegaMoE H/I 校验已保证 64/128 对齐）也要注意中间 tile（如 scale 的 `K/32`、N_GROUPS）是 32B 对齐。
   - `tl.maximum/minimum/clamp` 的 `propagate_nan` 参数在 UB 紧张时避免不必要的 NaN 处理开销。
3. **指针别名**：`FAQ.md:79-95` 明确编译器假设外部指针参数指向不同内存，无法识别指针别名；同一 tensor 作为多个指针参数传入不受支持，可能导致优化失效/错误。MegaMoE 输出与输入不重叠校验要保留；kernel 里避免把同一对称 buffer 的别名以多个指针参数传入（需要时传一个基指针 + 偏移）。
4. **动态 shape/标量**：kernel 的 `tl.arange` 长度、block shape 必须 2 的幂；`tl.reshape` 的维度需符合编译期约束；动态标量（rank、epoch、BS、activation_clamp 等）用 `@triton.jit(do_not_specialize=[...])`，否则每次新值可能触发重新编译；大偏移量必须 `.to(tl.int64)`（H*N*E、B*K*H 等远超 int32）。
5. **浮点/量化**：
   - 默认浮点降精度 `tl.cast` 走 RTNE；需要明确 ties-to-even 的整数/量化舍入用 `al.cast` 或 `tl.extra.cann.libdevice.rint`；与 `reference.py` 的 `fp8_encode` 对齐需验证 E4M3 cast 饱和/RNE（建议按 gmm 测试的 1-LSB/dual-reference 方法验证）。
   - `tl.sigmoid`/`tl.exp` 的实现精度和溢出行为与 NumPy 不同；MegaMoE 参考显式把 `-gate` clip 到 `[-80,80]` 再算 `1/(1+exp)`，建议在 Triton 中用 `gate * tl.sigmoid(gate)` 或显式 `tl.exp` 并验证极端值；饱和/NaN 策略保持有限数据契约。
   - `float8_e8m0fnu` 在 torch_npu 上很多数值算子不支持，所有 scale 只做字节 reinterpret/view，不做数学转换。
6. **调试/构建**：
   - `ASCEND_HOME_PATH` 必须 source CANN 环境；`bishengir-opt`/`hivmc` 找不到时配 `PATH` 或 `ASCEND_NPU_IR_ROOT/build/bin`；`TORCH_NPU` 与 PyTorch 版本必须匹配；`HCCL_NPU_SOCKET_PORT_RANGE=auto` 避免端口冲突。
   - `TRITON_DEBUG=1`、`TRITON_KERNEL_DUMP=1`、`ENABLE_PRINT_UB_BITS=1`、`TRITON_DEVICE_PRINT=1`（设备打印）可用于后续 950 调试；本机无设备时不运行。

---

## 3. 关键可行性结论与设计决策

### 3.1 W4A8 / A8W8：`tl.dot_scaled` 混合格式限制与路径选择

> **2026-12-18 更新**：当前 v0 只做 **W8A8（`fp8xfp8`）**，直接使用下表的 e4m3×e4m3 原生 MX 路径；W4A8 相关方案（方案 A/B/C）降级为后续参考，不进入 v0 实现范围。

**源码事实**（`triton-ascend/third_party/ascend/lib/TritonToLinalg/TritonOpConverter.cpp:3114-3245`）：

```cpp
bool isFP8Input = (lhsElemType == E4M3 || lhsElemType == E5M2) &&
                  (rhsElemType == E4M3 || rhsElemType == E5M2);
bool isFP4Input = (lhsElemType == E2M1) && (rhsElemType == E2M1);
bool useNativeMx = (isFP8Input || isFP4Input) && dstType.getRank() == 2 &&
                   dstType.getElementType().isF32() && op.getLhsKPack() && op.getRhsKPack() &&
                   hasE8M0Scale(lhsScale) && hasE8M0Scale(rhsScale) &&
                   (!isFP4Input || lhs.shape.back() >= 64);
if (useNativeMx) { /* hfusion::MatMulMxOp(lhsFormat, rhsFormat) */ }
// 否则：FP4 解包到 BF16/FP16，FP8 转 BF16/FP16，scale 展开，linalg::MatmulOp
```

**对本仓 MegaMoE 的影响**：

| 情形 | `tl.dot_scaled` 路径 | 建议 |
|---|---|---|
| `fp8xfp8`（A8W8 路由/共享权重） | e4m3×e4m3 → **原生 MX**（要求 K%32 scale 分组、K 64 对齐文档、K_pack=True、scale uint8） | **v0 优先同时支持 routed+shared**；权重转 routed `[L,K,N]`/shared `[S,K,N]`，scale 保持 N-major `[...,N,K/32]`；shared dense 路径复用同一 GMM1/GMM2 内核 |
| `fp8xfp4`（W4A8） | e4m3×e2m1 → **非原生**，走 BF16 分解；e2m1×e2m1 才原生，但语义不适用于 FP8 激活 | **首选方案 A**：离线 FP4→E4M3 精确展开后走 e4m3×e4m3 原生路径；**备选方案 B**：直接调 e4m3×e2m1 观察分解路径的正确性/性能；**方案 C**：AIV/kernel 内 FP4→FP8 转成 FP8 workspace 再走原生（保留权重大小需额外搬运，且 AIV→Cube 数据流需验证） |
| 共享专家 BF16（URMA 旧路径） | 普通 `tl.dot` BF16 | 不在本轮 950 Triton v0 优先范围；如需要单独加 BF16 GMM 分支 |

**方案 A 为什么数值等价**：

- E2M1 的全部 16 个码值（含 ±0）都能被 E4M3FN 精确表示（幅度 0/0.5/1/1.5/2/3/4/6，E4M3 尾数/指数范围完全覆盖）。
- 权重 scale 的 E8M0 字节完全不变；`dot_scaled` 的数学是 `Σ (a_i * 2^(sa-127)) * (w_i * 2^(sw-127))` 在 FP32 累加（MX 指令路径）。`fp4→fp8` 只是把相同数值放到 e4m3 编码里，不改变权重数值/scale。
- 唯一代价：weight 存储从 `K/2` 字节/行变成 `K` 字节/行（2× 带宽/显存）；`W1`、`W2` 都要展开；可在 `prepare_weights_triton` 中一次性离线完成，不计入 forward 热路径；对性能敏感的 Decode 后续可尝试方案 B/C 或向 triton-ascend 提混合 MX 支持。
- 展开实现注意：低 nibble 对应偶数 K、高 nibble 对应奇数 K；用查表把 4-bit 映射为 E4M3 8-bit 码；不要经 FP32 数值再 cast（避免 NaN/舍入差异，虽然这些值精确），直接码表映射最安全；展开后按 `[E,N,K]` 生成，再转置到 `[E,K,N]`（`contiguous`），scale 用原始 uint8 字节视图 reshape `[E,N,K/32]`，禁止对 E8M0 做数值运算。

**方案 B 的风险**：分解路径先将 FP8/FP4 转 BF16（数值本身精确），再将 E8M0 scale 转为 BF16/FP16 并逐元素乘到操作数上，再做普通 BF16（或 FP16）矩阵乘。它**不是 MX 硬件累加**，性能可能比原生路径差很多；且 `scaleTo16` 对极端 E8M0 码（0/255）与 `fast_math` 行为需单独验证；只建议作为对照实验，不作为主路径。

### 3.2 通信引擎与协议选择

- **主路径：UDMA for cross-rank + MTE/local store for self-copy**。
  - 依据 950 教程：`moe-dispatch-udma.py`、`alltoallv-gmm-udma.py`、`gmm-alltoallv-udma.py`、`moe-combine-udma.py` 全部以 UDMA 为主；950 的 UDMA 是新增高跨卡带宽链路，MTE 作为本地自环/细粒度搬运更合适。
  - 使用 `ash.OpEngineType.UDMA` 初始化。若简单起见用单 QP：每个远端 peer 由唯一逻辑核（或核内固定子核）负责 UDMA 发送/quiet；本地 self 行通过 MTE/tl.store 写本地对称内存。后续需要多 QP 再用 `configure_udma_qps` + `putmem_nbi_lowlevel(..., qp_id=...)`/`quiet_lowlevel`。
  - 接收侧：**`dl.wait(sig_ptr, 1, "sys", "acquire", waitValue=epoch)` + `dl.consume_token`**，然后读取本地对称缓冲；发布侧用 `putmem_nbi`（或 `putmem_signal_nbi_lowlevel`）完成后 `quiet_lowlevel` 再 `dl.notify`（`notify` 信号槽用 int32/int64/uint64 必须符合规范）。
  - 若采用 MTE 备选路径（仅当目标部署/性能选择）：`remote_ptr = dl.symm_at(local_buf, peer)`；`tl.store(remote_ptr + off, data, mask)`；每批写完 `libshmem_device.fence()`（或 `quiet_lowlevel(transport=MTE)`）再 `dl.notify`。注意 MTE 只能覆盖 MTE 可访问域，跨节点/跨框通常需要 UDMA/RoCE；不要在没有拓扑确认时用 MTE 写远端。
- **信号/epoch 方案**：
  - 每轮 forward `epoch = b._generation`（int32 或打包 uint64）；信号槽 `flags` 在 buffer 创建时清零一次，之后只 `set` 不回写 0（不复用槽，或用 `epoch` 单调值 + 唯一槽）；
  - Dispatch：按 `(destination, source)` 或 `(destination, source, publish_group)` 发布 ready；`publish_group` 参考 `alltoallv-gmm-udma.publish_plan`，默认按 expert 数分约 5 轮、首轮小 group 以降低首 tile 等待；最简单 v0 可每 `(dst, source)` 一个 ready 槽（全部发送完再 set），后续再组粒度化；
  - Combine：每个 destination 在 GMM2/发送完给每个 source 后 `set` completion 槽（即使无行也 set，方便 source 统一 wait 所有 P 个 rank）；source 等所有 destination（或仅非空 peer）完成后 finalize；若某些 rank 无行可跳过需 metadata 同步避免死锁，v0 统一全 peer 信号最稳。
  - 环形复用（流式 staging）时 consumer 释放必须回传 credit（`notify(..., 0)` 或 `set(epoch)` 递增）；确保每个槽只有一个复位/credit 写者。
- **屏障使用**：避免在 worker 角色分支里调用全局 `barrier_all` 导致部分核阻塞；教程用局部 `notify/wait` 做角色同步，只有全核参与的阶段（如 planner 写完所有 metadata）才用 `sync_block_all("all_vector", event_id)`/`barrier_all_vec`。进入 collective barrier 前先 `quiet_lowlevel` 排空 UDMA（对每个 peer/QP）。
- **本地 self 拷贝的可见性**：`tl.store` 写本地对称内存后，同核/跨核消费者需要 MTE 完成保证：单 kernel 内用 `libshmem_device.fence()` 或 `quiet_lowlevel(transport=MTE)` 后再 `dl.notify`/读；跨 kernel 同 stream 顺序自然保证（但跨 rank UDMA 信号仍需远端 wait）。

### 3.3 SHMEM 会话与仓库集成方式

**冲突事实**：

- 本仓 `deep_ep/_native.py::_load_bundled_shmem` 加载 wheel 内置 SHMEM 库（`libshmem.so` 等），要求没有已加载的不同路径同名 SHMEM 库；`dependencies.lock.json` 固定 SHMEM `release/v1.8.0`，revision `b41a8fa...`。
- Triton-distributed-ascend 的 `triton_dist` 按当前安装的 Python `shmem` 包/其 `3rdparty/shmem`（子模块 commit `246d038...`）工作；教程通过 `ash.aclshmem_init` 初始化。`deep_ep._runtime.Runtime` 用 native `create_megamoe_runtime` 自己调用 `aclshmemx_init...`；同一进程已有 `_OWNER` 时再调用 native 或 Python init 都会冲突/报错（`csrc/runtime/session.cpp`/`_runtime.py` 检查 active session）。
- 另外，Triton kernel 的 `dl.symm_at`/`libshmem_device` 依赖设备端全局 SHMEM state 符号（`aclshmem_ptr` 用 `device_state->heap_base`/peer heap base），需要与初始化会话的 SHMEM 库/版本/引擎匹配。仅用 native runtime 初始化但用另一份 Python `shmem`/Triton 库链接可能 ABI/符号不一致。

**推荐集成路线（按风险递增）**：

1. **独立 Triton 模块（v0，推荐先做）**：
   - 路径建议：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/`（或 `experiments/megamoe_triton/`），独立维护 `TritonSymmBuffer`/`Plan`，用 Python `shmem` 初始化 UDMA 会话（与教程一致：`set_conf_store_tls`、`InitAttr`、`aclshmem_create_tensor`），用 `StoreGroup`/现有 `reference.py`/`golden.py`/`benchmark.py` 验证。
   - 公开函数可先提供 `fp8_fp4_mega_moe`/`mega_moe` 同名兼容包装，但权重预处理走新的 ND 布局，不要复用 native `nz` 校验；保持 `y` 原位写、`cumulative_stats` 累加语义。
   - 约束用户：同一进程不与其他 DeepEP native `Runtime` 同时持有活跃 SHMEM 会话；或在模块构造时检查 `deep_ep._runtime._OWNER`/`runtime_busy` 并给出明确错误。若要同进程共存，需后续方案 2。
2. **复用 deep_ep native SHMEM 会话（v1 集成）**：
   - 让 native runtime 提供可在 Python 侧创建/映射对称张量视图的能力（类似 `csrc/direct/ops/dispatch.cpp::MakeShmemTensor` 的 `from_blob`/自定义 tensor 包装；或者暴露 `workspace_address` + capacity 给 Python 通过 `torch.from_blob`/NPU storage 创建 tensor，需保证 tensor 生命周期不释放 native workspace）。
   - Triton kernel 直接接收这些对称指针；SWIG/符号由已加载的同版本 SHMEM 会话满足；**不调用 Python `aclshmem_init`**。但要确认编译 Triton 时链接的 SHMEM 与 native 内置库 revision 一致（否则设备端结构体布局可能变）。
3. **作为新 backend 接入现有 `SymmBuffer`**：
   - 需要扩展 `backend.py::select_backend`（允许 `"triton"`，可先用 `DEEPEP_MEGAMOE_BACKEND=triton` 显式选择）、`_runtime.py::_MEGAMOE_PROFILES`、`api.py` 分支、`weights.py`/`transform_weights_for_mega_moe` 返回类型校验、打包校验脚本和测试 mock。现有 `tests/test_public_api.py` 对 native `Plan` 调用参数、样式、NZ 权重格式（`test_fp4_and_packed_e8m0_are_reinterpreted_without_numeric_cast` 断言 `npu_format_cast` 事件、format=50）有强断言；**必须保持 native 路径完全不变，新增分支不能被旧测试误触发**。
   - 建议先在独立模块把正确性打通，再讨论是否将 `SymmBuffer` 的权重准备分叉为 `triton` 格式（`prepare_weights_triton` 返回 ND FP8/ND uint8+scale）和 `native` 格式（NZ），避免破坏现有 API。

### 3.4 对称内存预算与流式方案

- 现有 `SymmBuffer`/native `buffer_size` 也考虑了最坏接收行数 `maxOutputSize = num_max_tokens_per_rank * epWorldSize * min(topk, local_experts)`；Triton 若按最坏行数分配对称接收缓冲：
  - `recv_x`: `Rmax * H * 1 B`（FP8）
  - `recv_sf`: `Rmax * (H/32) * 1 B`
  - `recv_w`: `Rmax * 4 B`（仅 type1）
  - `returned`（combine）：`capacity_B * K * H * 2 B`（BF16 回传结果）+ 可选元数据
  - `shared_out`: `S * B * H * 2 B`（BF16 共享输出；`S=0` 不分配）
  - counts/flags/route tables：`P*P*L*4`（full count matrix）等小量
- 40GB 上限下的数值例子（仅 recv_x）：
  - `deepseek_v4_pro`: P=64, L=6, K=6, B_cap=4096, H=7168 → `Rmax=4096*64*6=1,572,864` → `recv_x ≈ 11.3GB`；总 workspace 可能约 15–20GB，尚可；
  - `deepseek_v4_1`: P=64, L=6, K=6, B_cap=16384, H=5120 → `Rmax=16384*64*6=6,291,456` → `recv_x ≈ 32.2GB`，加 scale/combine/shared 很快超过 40GB；
  - 最大规格 B=65536,K=32,H=8192 更不可行。
- 结论：
  - **v0**：在小配置（smoke / 小模型 / 小 B）先按完整 Rmax 分配，host 计算必需字节并检查 `<= 40GB`、2MiB 对齐；超过时显式报错并提示需要使用流式版本或减小 `num_max_tokens_per_rank`；不要把全量接收缓冲分配写死在 kernel 参数之外。
  - **v1（必须做）**：采用**有界 ring staging + credit** 的流式 Dispatch/Combine，参考 `moe-dispatch-udma.py`（`ring [owners,DEPTH,TILE,D]`、`stage [R,STAGE_DEPTH,TILE,D]`、`ready/free` flags、`_drain_send_window`）和 `alltoallv-gmm-udma.py`（`publish_group` per expert group、`stage` 槽按 source 复用需 consumer 完成 credit）。GMM1 按 expert group 消费 stage 后释放；GMM2 结果可写本地普通 GM/workspace（无需对称，只要接收侧返回的 `returned` 对称缓冲），`returned` 大小 `B_cap*K*H*2` 通常远小于 `Rmax*H`；若 B 很大导致 `returned` 超 40GB，再引入按 token batch 的 combine 流式化。
- 对称内存只放“跨 rank 可见读写”的缓冲：dispatch payload/scales/weights、combine returned、信号、计数矩阵；本地中间 `packed_x`/`act_fp8`/`act_sf`/`shared_out`/route tables 放普通 GM workspace（更省对称堆且避免 40GB/MTE 映射负担）。注意 UDMA `source` 可为本地普通 GM（`API_REFERENCE`/`performance_optimization` 允许“本地地址即可（shmem 或普通 GM）”），所以 source 侧 pack/staging 可以放普通 GM；但 **UDMA `dest` 必须是远端对称内存**，因此接收 payload、combine returned 必须对称。
- 所有对称分配必须所有 rank 相同 shape/大小、按相同顺序创建/释放；`aclshmem_create_tensor` 是集合调用；`aclshmem_finalize` 在所有 rank 完成后集体调用。销毁前需要 `torch.npu.synchronize()`/等待在途 UDMA/事件完成，避免释放正在访问的 buffer。

### 3.5 最终形态硬约束：单 Triton 融合算子（与 AscendC 融合范围一致）

**事实依据（本仓 native 路径）**：

- `experiments/megamoe/csrc/jit/mega_moe_jit.cpp` 生成并发射单个
  `extern "C" __global__ __mix__(1, 2) void mega_moe_jit(...)` /
  `mega_moe_urma_jit(...)`；`csrc/forward.cpp` 每次 forward 只调用一次
  `launch_kernel`；`csrc/kernel_launch.cpp` 只选择一个 JIT kernel。
- `experiments/megamoe/csrc/kernels/mega_moe/mega_moe_entry.hpp` 在单 kernel 内
  调用一次 `op.Process()`；`mega_moe_wave_a8w8.hpp::Process()` 在一个 kernel 内
  完成 `QuantizeLocalTokens`/route mask/reset/shared input prepare → `SyncAll` →
  GMM pipeline（shared/routed GMM1+activation+MX quant、GMM2、combine）→
  cross-rank output sync → `UnpermuteTokens`（finalize）；A8W4/URMA 同样有单
  kernel 的 `Process()`/`ProcessRouted()`/`ProcessShared()` 路径。
- URMA entry 注释明确 "a DeepJIT binary carries exactly one kernel"。

**因此 Triton 交付必须满足以下门禁**：

1. **单次 forward 1 个 device kernel**：profiler/trace 中本算子单次调用只有
   一个 kernel event；不得在 forward 内调用额外 Triton kernel、torch/torch_npu
   计算算子或设备同步读回（权重 prepare/alloc 在计时/forward 外）。
2. **融合范围对齐**：单 kernel 内覆盖 input prepare（含 BF16→MXFP8 quant 若启用）、
   路由/count exchange（跨 rank）、dispatch（UDMA/MTE self）、**W8A8 shared
   expert（v0 优先，S≥0）**、routed GMM1+SwiGLU+MX quant、routed GMM2、combine、
   unpermute/finalize（type0/type1 路由权、shared 相加、stats）。本阶段 W8A8
   routed+shared 的最终单 kernel 必须覆盖上述全链路；后续加 W4A8 也必须并入
   同一融合 kernel 或其 constexpr 特化，不能回退多 launch。
3. **单 kernel 内同步**：按教程/原生模式使用角色分工、AIC/AIV `sync_block_*`/
   显式 `scope`、全局整数 flags/counters/credits、UDMA `quiet_lowlevel`+
   notify/wait、`dl.wait`+`consume_token`；禁止普通 store 自旋 grid barrier
   （跨核可见性无保证）、`atomic_xchg`（MLIR 崩溃）、浮点 atomics（破坏确定性/
   数值契约）。
4. **模块化与测试边界**：模块封装（`metadata`/`dispatch`/`gmm_swiglu_quant`/
   `gmm2`/`combine`/`finalize`）最终以 `@triton.jit` 设备端 helper/constexpr
   分支/代码生成片段形式被融合 kernel 内联；单模块 kernel 与 multi-kernel
   pipeline 只用于 M1/M2 调试、精度定位和模块级测试，**不能作为最终验收/性能
   交付路径**。M2.5/M3 必须有单 kernel launch 数检查 + 单 kernel golden 对比。
5. **blocker 处理**：若单 kernel 暂时因编译器/同步原语限制受阻，必须明确记录
   blocker 并向平台确认，不得用多 kernel 版本宣称完成。

---

## 4. 推荐实现架构与逐阶段设计

> **重要**：以下 §4.2-§4.7 的阶段/模块拆分为**模块封装、编译内联与模块级测试**
> 的设计说明；最终交付必须按 §3.5 收敛为单个 Triton 融合 kernel，不能用多 kernel
> pipeline 作为最终形态。

### 4.1 模块划分（建议）

> **2026-12-18/21 更新**：最新模块封装与接口契约见 `megamoe_triton_w8a8_plan.md` §3（新增 `config.py/layout.py/pipeline.py`，模块拆成 `metadata/dispatch/gmm_swiglu_quant/gmm2/combine/finalize/input_quant/shared`；**W8A8 shared 已提前到 v0 优先支持，不再"共享后置"**；W8A8 v0 权重为 E4M3，不再需要 FP4 展开）。下面保留原目录草案供参考。
> **2026-12-21 硬约束**：模块是源码/测试/内联边界，不是多 kernel 交付边界；最终 `pipeline.py` 必须发射单个融合 kernel（见 §3.5 与增补计划 §3.4）。

```text
experiments/megamoe/python/deep_ep_experimental/megamoe_triton/  # 建议独立模块，后续再接入现有包
├── __init__.py          # 导出 TritonSymmBuffer / fp8_fp4_mega_moe / mega_moe / transform_weights_triton
├── buffers.py           # TritonSymmBuffer：shmem 会话/对称分配/普通 GM workspace/stream/epoch/lifecycle
├── weights.py           # raw ND → Triton GMM 权重布局（FP4→FP8 展开、转置、scale byte reinterpret）
├── reference_helpers.py # 复用的 metadata/路由索引 host/CPU 参考函数（可 import 现有 reference/golden）
├── kernels/
│   ├── common.py        # tl 辅助：MX quant、BF16 舍入、int64 offset、signal/consume 包装
│   ├── input_quant.py   # BF16 x → FP8 + E8M0 scale（reuse reference 公式）
│   ├── metadata.py      # 路由直方图/计数交换/count matrix/bucket prefix/scatter map/expert offsets
│   ├── dispatch.py      # pack（FP8+scale[+weight]）→ UDMA send / local MTE copy + ready signals
│   ├── gmm1.py          # 改造 gmm_swiglu_quant：grouped dot_scaled×2 + clamp + SwiGLU + (type1 weight) + BF16 + MX quant
│   ├── gmm2.py          # grouped dot_scaled GMM2 → BF16 输出（可拆成通用 grouped GMM）
│   ├── combine.py       # GMM2 行 bucket → UDMA 回源 returned / 本地 self copy + completion signals
│   ├── finalize.py      # 按 token/K 读取 returned × route weight(FP32) + shared FP32 → BF16 y；stats
│   └── shared.py       # 共享专家 GMM1+SwiGLU+quant+GMM2 调度（S loop/E=S，独立 shared_intermediate）
└── runtime_api.py       # 可选：兼容现有 fp8_fp4_mega_moe/mega_moe 签名与参数校验
```

（也可以把 kernels 放一个文件 `megamoe_kernels.py` 起步，但按阶段分文件便于单测和后续融合。）

### 4.2 权重准备与布局

#### 4.2.1 Triton 权重布局契约

对每个投影统一生成 **ND contiguous** 张量（不要 NZ）：

| 张量 | 形状 | dtype | 说明 |
|---|---|---|---|
| `w1_data` | `[L, H, 2I]` | FP8 E4M3 (`float8_e4m3fn` 或 uint8 bit view) | 原始 `[L,2I,H]` 转置，第一半列 gate，第二半列 up；FP4 先展开为 FP8 |
| `w1_scale` | `[L, 2I, H/32]` | uint8 | E8M0 字节；原始 `[L,2I,H/64,2]` 直接 view uint8 reshape |
| `w2_data` | `[L, I, H]` | FP8 E4M3 | 原始 `[L,H,I]` 转置（`K=I,N=H`） |
| `w2_scale` | `[L, H, I/32]` | uint8 | 原始 `[L,H,I/64,2]` view/reshape |
| `shared_w1_data` | `[S, H_s, 2I_s]` | FP8 E4M3 | 独立 `I_s` 支持；2D `[H_s,2I_s]` 归一化成 `[1,...]` |
| `shared_w1_scale` | `[S, 2I_s, H_s/32]` | uint8 | 同上 |
| `shared_w2_data` / `scale` | `[S, I_s, H_s]` / `[S,H_s,I_s/32]` | FP8 / uint8 | 同上 |
| （备选未展开 FP4） | `w1_data_packed [L,H/2,2I]` / `w2_packed [L,I/2,H]` | uint8 | 若走混合 e4m3×e2m1 方案 B：保持 low nibble 在前，按 `[K/2,N]` 布局；scale 不变 |

注意：

- `tl.dot_scaled` 的 lhs 是 `[M,K]`，rhs 是 `[K,N]`；`w1_data` 的 `K=H`、`N=2I`；`w2_data` 的 `K=I`、`N=H`；rhs_scale `[N,K/32]` 已经是 N-major。
- 原始权重 `[E,N,K]` 是 K 连续；改成 `[E,K,N]` 是 N 连续，转置仅改变存储布局不改变数值；这样可直接复用 `gmm_swiglu_quant` 的 tile load（`w_g + k[:,None]*N + n[None,:]`）。如果不想离线转置，也可以 kernel 内反向 gather `[BK,BN]`，但 GM 访问不连续、性能差且难复用现成 kernel；建议离线转置。
- FP4 展开实现片段（host/numpy 或 torch 均可，一次性）：

```python
# 仅示意：E2M1 nibble -> E4M3 码，离线 prepare 时执行
# E2M1 码表 [0,1,2,3,4,5,6,7]（幅度）对应值 {0,.5,1,1.5,2,3,4,6}；bit3 为符号
# 用 torch 构造 16 项查找表，直接映射到 float8_e4m3fn 的 uint8 码
LUT = torch.tensor([0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
                    0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC], dtype=torch.uint8)
# 注意：实际请用 fp8_encode(FP4) 生成/校验该 LUT（0.5=0x30 等需与 reference.fp8_encode 对齐）
lo = data & 0x0F          # 偶数 K
hi = (data >> 4) & 0x0F   # 奇数 K
out = torch.empty((*data.shape[:-1], data.shape[-1] * 2), dtype=torch.uint8)
out[..., 0::2] = LUT[lo]; out[..., 1::2] = LUT[hi]
# 然后 out 视为 float8_e4m3fn / uint8，transpose 到 [E,K,N] contiguous
# scale: scale_bytes.view(torch.uint8).reshape(E,N,K//32) 不做数值转换
```

（报告中的 LUT 仅示意编码思想；实施时务必用 `reference.py::fp8_encode(FP4)` 验证所有 16 个码的字节值，尤其 `-0`/`0.5/1` 等 E4M3 编码，并写 CPU 单测逐字节比对。）

- **权重不能原地修改/版本失配**：保留 `WeightHandle`/`PreparedWeights` 语义（若接入现有 API）；Triton 权重同样按 `transform_weights_triton` 一次准备、在 forward 只读；如果支持权重更新，需在 update 后重新 prepare 布局（FP4→FP8 展开副本也要同步更新），避免只更新一份。
- 共享专家 2D/3D 兼容：`shared_l1_weights` / `shared_l2_weights` 对 W8A8 v0 为 `(weight, scale)` 对，权重 E4M3、scale E8M0（int16/int32/uint8 view）；`S=1` 时 2D `[2I_s,H]`/`[H,I_s]` 归一化为 `[1,...]`，同时支持 `S>1` 3D；`I_s` 可与 routed `I` 不同（现有测试 `test_urma_shared_shapes...` 允许共享 `I_s=512`、路由 `I=256`）。Triton prepared shared 权重直接生成 `[S,H,2I_s]`/`[S,I_s,H]` + N-major scale，不采用 native EP32 的 `[gate128,up128]` interleave 布局。

#### 4.2.2 输入准备

- `x` 为 FP8 时：保持 `x` 指针 + `x_sf` 字节（int16 `[B,H/64]` → uint8 `[B,H/32]`），不复算 scale；dispatch pack 直接按行拷贝 H 字节 fp8 和 H/32 字节 scale。
- `x` 为 BF16 时：先跑 `input_quant` kernel：
  - 每个 program 处理若干 token 行；每行按 `BLOCK_H`（如 1024/2048，依 UB）循环列块；按 32-element 组计算 `amax`、`e`、`q`；
  - 必须先 `x.to(tl.bfloat16)`（输入本身 BF16）→ `tl.float32` 计算；`amax = tl.max(tl.abs(group), axis=...)`；`e = tl.where(amax > 0, tl.floor(tl.log2(amax)) - 8.0, -127.0)` 再 `tl.maximum(e, -127.0)`（等价 `max(amax,2^-119)` 公式）；
  - `q = x_group * tl.exp2(-e)` clamp `[-448, 448]`；`tl.cast` 到 `tl.float8e4nv`（或先 `tl.extra.cann.libdevice.rint`/验证 RNE；若需要精确匹配 `fp8_encode` 的 RNE，应在设备侧确认 cast 行为，必要时用软件 8-bit 编码 LUT/比较）；
  - scale byte `((e + 127).to(tl.int32)).to(tl.uint8)`；零组 e=-127 → byte 0；写入 `x_fp8` 和 `x_sf_u8`（普通 GM workspace，随后 dispatch pack 拷贝；也可与 pack 融合）。
  - 若希望减少一次 GM 往返，可在 dispatch pack 的 gather 阶段直接从 BF16 x 读取并量化到发送 staging；v0 分开两 kernel 更清晰，后续再融合。

### 4.3 路由元数据与计数交换

#### 4.3.1 计数/偏移符号

设 rank `r`，world `P`，local experts `L`，每 rank 本地 token 数 `B`，top-k `K`。定义：

- `C_s[d, le]`：源 rank `s` 发往目标 rank `d` 的本地专家 `le` 的路由行数（`d∈[0,P)`, `le∈[0,L)`）。
- 源 `s` 本地桶顺序按 `(d, le)` 字典序（或任意固定顺序，所有 rank 一致）：
  - `send_counts_s[d, le] = C_s[d, le]`
  - `send_bucket_base_s[d, le] = Σ_{(d',le') < (d,le)} C_s[d',le']`（源本地 `route` 排序位置）
  - 源 `returned` 缓冲同样按桶顺序 `(d,le)` 排列，每个路由槽位置 `return_pos = send_bucket_base_s[d,le] + pos_in_bucket`；总行数固定 `B*K`（若契约保证所有槽有效且无重复；否则跳过无效槽并需约定）。
- 目标 `r` 接收布局 `[local_expert][source]`：
  - `recv_counts_r[s, le] = C_s[r, le]`
  - `expert_count_r[le] = Σ_s C_s[r, le]`
  - `expert_offsets_r[le] = Σ_{le'<le} expert_count_r[le']`（长度 L+1，`total_rows_r`）
  - `source_offsets_r[le, s] = Σ_{s'<s} C_{s'}[r, le]`
  - 源 `s` 发往 `r` 的桶 `(r,le)` 落在目标行区间 `[expert_offsets_r[le] + source_offsets_r[le,s], +C_s[r,le])`。

交换 count matrix：每 rank 只需把自己的 `C_s[d,le]` 行（大小 `P*L` int32）放到对称 `count_matrix[P, P*L]` 的 `count_matrix[s, :]`，然后所有 rank 可读全矩阵。小数据量（P≤128,L≤128 → `P*P*L*4 ≤ 8MB`）。v0 可选两种交换方式：
1. **设备侧 SHMEM/UDMA（推荐最终方案）**：metadata kernel 每个 rank 写本地 `count_matrix[s, :]`（本地对称区，`count_matrix` 本身在对称 buffer 或普通 GM? 要让远端读/写，放对称 buffer）；用阻塞 `putmem` 把自己的 `P*L*4` 字节写到每个 peer 的 `count_matrix[s,:]` 槽（每 peer 一次，小消息），再发 epoch 信号；所有 rank 等齐 P 个信号后读取；参考 `dispatch-gmm-udma.kernel_dispatch_gmm_metadata:167-194`（阻塞 `putmem` + `signal_op` + `signal_wait_until`）。注意每个 peer 的小 put 由固定单核发（避免多核同 peer），并且写完本地 count row 后若用 UDMA 读本地 GM，先 `quiet_lowlevel(MTE)` 保证本地写完成（或直接把 count row 放在对称 buffer 由 `putmem` 源地址读取，仍需确保源数据已写并由内核顺序/quiet 保证可见；tutorial 中使用 `sh.quiet_lowlevel(MTE)` 后 putmem）。
2. **临时 HCCL / host（仅 v0 调试验证）**：用 `dist.all_to_all_single` 交换每 rank 的 `[P,L]` count 行（或 `all_gather`），在同一个 stream 上等待完成；但会引入 host/collective 依赖，不符合最终“Triton 通信 API 实现”的性能目标，只建议作为可选的调试 fallback，不要作为最终热路径。
- **路由直方图/桶内位置/scatter map**：
  - 路由 kernel 输入 `topk_idx [B,K]`，每个 rank 计算：
    - 全 `E=P*L` 个全局 expert 的发送计数或直接对 `(d,le)` 桶计数 `C_s[d,le]`；因为 `E` 可能较大（最大 16384），用 `tl.arange(0, pow2(E))` 对 E 做一次向量化直方图可能超出 UB/寄存器；推荐两阶段：
      * 每个 program/token 分块读 `topk_idx`，将 `(d,le)` 桶号写入普通 GM 的 `route_buckets [B*K]`（或直接在寄存器里用 `tl.atomic_add` 对 GM 计数数组 `C_s[d*L+le]` 计数，例如每个 token 每槽一次原子加；B*K=24576，量不大）；
      * 用 `tl.cumsum` 对桶计数做前缀（长度 `pow2(P*L)` 若 `P*L` 大，分块扫描/多 program 做 block scan + 累加；参考 `moe-dispatch` `_segment_plan`/`build_receive_tasks` 对小 E 的向量化前缀；对 E 大时分块循环）；
      * 再次遍历路由槽，用 `tl.atomic_add` 在桶计数器（初始化为 prefix base 或 `pos = tl.atomic_add(counter + bucket, 1)` + `send_bucket_base[bucket]`）得到 `pos_in_bucket`，写 `bucket_routes[return_pos] = token*K+slot`（或 `(token,slot)` 编码）、`scatter_map[token*K+slot] = return_pos`；`route_weights`/`route_slot` 同步。原子顺序不确定不影响正确性，只要 pack 与 scatter map 用同一 `return_pos`；但 **每个桶内行顺序必须与目标返回顺序一致**：destination 返回时按接收布局顺序（即源发送顺序）原样写回 source returned；source 用 `scatter_map` 把每个 original slot 映射到其 `return_pos`，因此不需要源桶内行是 token 排序。GMM 每行独立计算，行顺序不影响结果；同一 token 多个槽的最终 FP32 累加顺序由 source finalize 按 `k=0..K-1` 固定，不走桶顺序，因此结果稳定。
      * 若不想用原子（Triton 本地 GM 原子在 Ascend 上可用，但需确认并发核/核内一致性；`moe-finalize`/tutorial 用过 `tl.atomic_add(..., sem="release", scope="sys")` 对 workspace；也可用每 token 顺序扫描/CPU 排序 v0 调试），可以先在 host 用 CPU 算好 `scatter/bucket_routes` 做单测；设备端热路径最终用设备 kernel，避免 host 读回。
  - destination offsets kernel：由 full count matrix 每个 rank 计算 `recv_counts[P,L]`、`expert_offsets[L+1]`、`source_offsets[L,P]`，`total_rows`；同时计算 `send_bucket_base_s[P,L]`（源自己的 count row 前缀）与 `returned_base`（同一前缀）——源 metadata kernel 也可直接对本地 count row 做前缀；所有 rank 得到全局矩阵后各自计算。
  - `expert_counts` 输出给 `cumulative_stats` 和 GMM group_list：`group_list[le+1] = expert_offsets[le+1]`（即 cumsum counts，int64 供 `gmm_swiglu_quant` 风格 kernel；注意 gmm kernel 读 int64 `group_list` 并 `.to(tl.int32)`，若 rows < 2^31 可 int32）。
- **路由排序稳定性/一致性**：源 pack 必须按 `bucket_routes`（`return_pos`）顺序复制行；目标接收区按 `[le][source]` 布局从 `source_offsets` 写入；目标 GMM1/GMM2 行顺序与接收布局一致；目标回传时按同一桶/行顺序写回源 `returned` 对应偏移（见 §4.5），源 finalize 用 `scatter_map` 取值。整条链路不依赖跨 rank 的原子顺序一致，只依赖“源发送行顺序 = 目标处理行顺序 = 目标回传行顺序”。这是实现时最需要保持的不变量，建议写成单元测试断言。

### 4.4 Dispatch（FP8 + scale + 可选路由权重）

#### 4.4.1 数据与布局

- 源本地普通 GM staging：
  - `packed_x [B*K, H]` FP8（或 `uint8`），按 `bucket_routes` 顺序存放；
  - `packed_sf [B*K, H/32]` uint8；
  - 仅 `topk_weights_type==1`：`packed_w [B*K]` FP32；
  - 也可以不显式 pack 全量，而是分块直接从源 `x` gather 到 UDMA 源 ring（参考 `moe-dispatch-udma` packer）；v0 先简单全量 pack，代码清晰；大 B 时 pack 全量 `B*K*H` 也很大，后续用 tile ring 复用。
- 目标对称接收缓冲（v0 全量；v1 ring）：
  - `recv_x [Rmax, H]` FP8
  - `recv_sf [Rmax, H/32]` uint8
  - `recv_w [Rmax]` FP32（type1）
  - 其中 `Rmax = P * max_tokens_capacity * min(K, L)`；如果实际 `recv_rows` 小于 Rmax，使用前 `recv_rows` 行。
- 源 pack kernel：
  - 对每个 `return_pos`（或桶范围），读 `token = bucket_token`, `slot`；从 `x[token]` 复制 H 字节到 `packed_x[return_pos]`，从 `x_sf_u8[token]` 复制 H/32 字节到 `packed_sf[return_pos]`；type1 复制 `topk_weights[token, slot]` 到 `packed_w[return_pos]`。
  - 复制时用 2D block `(BLOCK_ROWS, BLOCK_D)` 并 mask，尾 H 处理；H 是 64 倍数且 32B 对齐；**不要使用浮点加载/转换** FP8/scale（按 uint8/bitwise 加载存储，虽然 FP8 指针 `tl.load` 也可以直接搬运但为字节精确建议用 `uint8` view / 保证不产生数值 cast；在 Triton 中指针类型为 fp8 时 `tl.load`/`tl.store` 同 dtype 通常位拷贝，但显式 uint8 最稳）。
- 发送 kernel / 角色：
  - 最简单 v0：每个远端 peer `d != rank` 由唯一一个 program/核负责（`program p < P-1` 映射 `destination_rank = p + (p >= rank)`，同 `alltoallv-gmm-udma._alltoallv_send_peer`）；该核按桶 `le=0..L-1` 遍历源本地 `C_rank[d,le]` 行：
    - `rows = C_s[d,le]`，源偏移 `src_row = send_bucket_base_s[d,le]`，目标偏移 `dst_row = expert_offsets_d[le] + source_offsets_d[le, s]`；
    - 拆 `UDMA_MAX_BYTES // (H * elem_bytes)` 行一块（`chunk_rows = max(1, max_put_bytes // (H*1))`）；对每块 `libaclshmem_device.putmem_nbi(dest_ptr = recv_x + dst_row*H, src_ptr = packed_x + (src_row+off)*H, bytes, d)`（改用低层显式 UDMA 或高层 `putmem_nbi`；若用 `putmem` 阻塞可省 quiet）；scale 同理 `bytes = chunk_rows*(H/32)`；type1 `recv_w` 同理 `bytes = chunk_rows*4`；
    - 所有块发完后 `quiet_lowlevel(d, transport=UDMA)`（若用 `putmem_nbi`；如果每块 `putmem` 阻塞且返回即到达，按文档可不再 quiet，但为复写源缓冲/顺序保证仍建议在发布前确保完成；若没有复用源缓冲，`putmem` 阻塞返回即可 notify，参考 `moe-combine-udma` 用重复 `putmem` 做 completion）；
    - 发布该 `(source, destination, group)` 就绪信号：`dl.notify(ready_flags + slot*STRIDE, d, epoch[, "set"])`。v0 每个 `(src,dst)` 一个信号即可；若按 `publish_plan` 分组，需要发送 kernel 每完成一组后 `quiet` + notify，接收侧按组 wait。
  - **本地 self（d == rank）**：不能 UDMA；在本地 pack/发送角色中直接把 `packed_x/packed_sf/packed_w` 的桶行 `tl.load` → `tl.store` 到本地对称 `recv_x/recv_sf/recv_w` 对应区间（MTE），然后 `libaclshmem_device.quiet_lowlevel(transport=MTE)` / `fence()`，再 `dl.notify(..., rank, epoch)` 设置 self ready（或者因为 dispatch 与 GMM1 是同一 stream 上分开的 kernel，local copy 完成后下一 kernel 自然可见；但若 GMM1 等待所有源包含 self 信号，仍需 set；统一设置最稳）。
  - 接收侧等待：调试阶段可先在 dispatch kernel 末尾或 GMM1 kernel 开头等待所有源信号（每源 `dl.wait(..., 1, "sys", "acquire", waitValue=epoch)` + `consume_token` 链），但**最终必须收敛在单个融合 kernel 内**按角色/phase 完成等待与消费（`token = dl.wait(ready_flags[rank, src], 1, "sys","acquire", waitValue=epoch)`；消费 token 绑定 `recv_x/recv_sf/recv_w` 基指针；把所有源 token 依次 `consume_token` 到同一依赖链，确保等待所有源后才加载）；注意**必须等待远端 UDMA 到达**，不能只靠本 rank stream 顺序；调试拆 kernel 仅用来验证语义，不是最终交付。
  - 注意：`dl.wait(ptr, numBarriers=P,...)` 要求连续槽按 64B stride；如果布局不连续，逐源循环 wait 更简单；每个 wait 返回 token 并 `consume_token` 到 `recv_x` 基址（用一个 `chain = dl.consume_token(chain, token)` 或 update pointer chain；最终 `ptr = dl.consume_token(recv_x, chain)` 之类；参考 `gmm-combine-udma.single_reduce_tokens` 的 `chain` 写法）。避免只 consume 最后一个 token 导致提前读其他源数据（每个 wait 的 token 都要纳入依赖链：`chain = dl.consume_token(chain, token)`，最后 `source = dl.consume_token(recv_x, chain)`）。
- 发送/接收信号槽布局建议（v0 简化）：
  - `ready_flags`: shape `[P_source, P_dest(或本 rank 接收的 source 列表), STRIDE]`；接收 rank 只需要自己目的列的源槽；为了简单可以分配 `[P, P, STRIDE]` int32（P=128 -> 128*128*16*4=1MB），每个 rank 的对称 `ready_flags` 里接收来源槽（或全分配）；若每个发送者 set 目标 rank 的对称 `ready_flags` 中 `[src, rank]` 槽：发送者使用对端 `dest` 的 `ready_flags` 地址（UDMA 写自己对称 buffer 的远端偏移：`ready_flags + (src*P + dest)*STRIDE` 的本地指针 + pe=dest；或 `dl.notify(ready_flags + ..., dest, epoch)` 会通过客户端 signal 写入远端；`dl.notify` 指针是本 rank 的对称指针，API 负责按 rank 远端设置，tutorial 就是这么用）。设计保持 `flags` 本地对称 buffer 在所有 rank 同形。
  - 如果使用 `putmem_signal_nbi_lowlevel` 把数据和信号绑定，可按 segment/tile 发一个 uint64 signal（`signal = epoch*2^32 + tile+1`），此时信号槽类型必须是 uint64 且 8 元素=64B 步长；v0 用 `putmem_nbi` + `quiet` + `dl.notify` int32 epoch 更简单。
- 异步/流：dispatch kernel 在调用方/runtime stream 上；pack、发送、本地 copy 均同一 kernel 或同 stream 顺序 kernel；`epoch` 每 forward 递增（32-bit 安全范围，必要时重建/清零）；每次 launch 前不要把 host barrier 放入热路径（调用方负责所有 rank 同序调用；必要时使用设备 `barrier_all_vec` 仅调试）。

### 4.5 GMM2 + Combine + 共享专家 + Finalize

#### 4.5.1 Combine 布局与公式

利用 §4.3 的源 `returned` 缓冲：

- 源 `s` 对称 `returned` buffer：`[B_cap*K, H]` BF16（或按有界 batch 流式），布局为桶顺序 `(d,le)` 拼接，桶基偏移 `send_bucket_base_s[d,le]`；每个桶内行顺序 = 源发送行顺序。
- 目标 `r` 的 GMM2 输出本地 workspace：`gmm2_out [total_rows_r, H]` BF16，行序与接收布局 `[le][source]` 一致（GMM2 kernel 直接按 `group_list=expert_offsets` 分组，输出按接收行号存储，BF16 舍入后写入）。
- 目标回传：
  - 对每个 `source s`、每个本地专家 `le`：
    - 行区间 `src_row_start = expert_offsets_r[le] + source_offsets_r[le,s]`，行数 `cnt = C_s[r,le]`；
    - 若 `cnt == 0` 跳过；
    - 目标偏移 `dst_row_start = send_bucket_base_from_counts_for_source_s[r,le]`；目标需要计算源 `s` 的桶前缀：若已在所有 rank 间交换全 count matrix `C[source, dest, le]`，则对源 `s` 的所有桶按固定 `(d,le)` 顺序做前缀即可得到 `send_bucket_base_s`（**与源本地计算一致**，必须确保顺序一致；建议统一按 `d` 主序、`le` 次序，或先在 host/文档中固定）。GMM2 每个桶的行在 `gmm2_out` 中连续（因为接收布局 `[le][source]` 中同一 (`le`,`s`) 段连续），所以可以一次 `putmem`（按 256MB 分块）写到源 `s` 的 `returned + dst_row_start*H`：
      ```python
      libaclshmem_device.putmem_nbi(
          returned_remote_or_local_offset_ptr + dst_row_start * H,
          gmm2_out + src_row_start * H,
          cnt * H * 2, s)
      ```
      注意 `returned` 是对称 buffer：`dest` 传本地 `returned` 基指针 + 偏移（SDK 按 `pe=s` 翻译）；不要传 `dl.symm_at`。源 `s == rank` 的 self 桶不能 UDMA：直接 `tl.load`/`tl.store` 拷贝到本地 `returned`。
  - 每个目标在用 UDMA 向 source s 发完后 `quiet_lowlevel(s, UDMA)`，然后 `dl.notify(done_flags + ..., s, epoch)`；对 `s == rank` 本地拷贝后 `quiet_lowlevel(MTE)` + `dl.notify(..., rank, epoch)`（或同 stream 保证后在 finalize 等待其他源；为统一，所有 destination 包括 self 都向每个 source 发 completion signal；如果某 destination 对某 source 无行也发信号，source 可以等所有 P 个信号，避免依赖 route 判断）。
  - **不要在一个目的 rank 上让多个核同时对同一 source 发 UDMA**：与 dispatch 一样，按 peer/source 分配唯一 issuer 核（程序 `src_peer = program_id` 映射 source rank），每个 issuer 负责所有本地专家桶的发送、在批量行数内做 quiet，避免并发同 QP。v0 最简单可以让每个 `program p < P` 负责一个 source 的所有 le（p=rank 处理 self），但 `gmm2_out` 产物可能还在 GMM2 kernel 完成之后；把 combine 发送放同 stream 的后继 kernel 即可。v1 参考 `gmm-combine-udma`：AIV0 发布本地 GMM 完成，AIV1 每个 peer 一个 sender 与 reduce 并发，`sync_block`/完成计数。
  - 注意 `returned` 的偏移必须按**实际 WS 容量/最大 tokens**分配并保持所有 rank 同大小；v0 使用容量 `B_cap*K`（不是实际 B），避免各 rank 大小不同；实际 B 调用只使用前 B*K 槽（源 layout 桶偏移按实际 `B`/实际 counts 计算，目标 count matrix 也是实际 B 的；不同 BS 切换时重算 metadata，缓冲地址布局可用 capacity 为界但偏移以实际 counts 为准；`returned` 必须所有 rank 同大小）。
- **源 finalize kernel**：
  - 输出 `y [B,H]`，支持 `S=0` 或共享 `shared_out`；
  - 每个 program 处理若干 token 和 hidden block（`BLOCK_H` 为 256/512/1024/2048 视 UB；FP32 accumulator 大，`moe_finalize_routing.py` A5 用 bf16 4096 / fp32 2048 上限；`H` 最大 8192，分列块循环）；
  - 对 token `b`、hidden 列 `h`：
    ```python
    acc = tl.zeros((BLOCK_H,), tl.float32)
    for k in tl.static_range(0, K):  # K<=32，可静态展开或 runtime 循环
        route_pos = tl.load(scatter_map + b * K + k)  # 固定由 metadata 给出
        val = tl.load(returned + route_pos * H + h).to(tl.float32)  # BF16 -> FP32
        if TOPK_WEIGHTS_TYPE == 0:
            w = tl.load(topk_weights + b * K + k).to(tl.float32)
            val = val * w
        acc += val
    for s in tl.static_range(S):  # S 0..8
        sh = tl.load(shared_out + (s * B + b) * H + h).to(tl.float32)
        acc += sh
    tl.store(y + b * H + h, acc.to(tl.bfloat16), mask=...)
    ```
    注意 `returned` 行的 BF16 已经是 GMM2 BF16 舍入值；`shared_out` 也必须是 BF16 舍入后的；`acc` 全 FP32，最后一次 `.to(tl.bfloat16)`（RTNE）；`y` 不覆盖任何输入/权重；`scatter_map` 对每个 `(b,k)` 是一一映射；无效槽不支持（如未来支持 `-1` 应显式 mask/填 0）；`topk_weights` 负值/零照常。
  - 对 `K` 和 `H` 的静态/动态选择：`TOPK` 可作 constexpr（API K≤32，静态展开避免循环开销，但动态 K 也可循环；参考 `moe_finalize_routing` 用 `STATIC_TOPK<=32`）；`H` 为 constexpr 时用固定 stride；`BLOCK_H` 需为 2 的幂；`B` 动态 + `do_not_specialize`；`S`/`TOPK_WEIGHTS_TYPE`/`HAS_SHARED` constexpr 以便去掉分支；`activation_clamp` 不出现在 finalize。
  - 若 `shared_out` 体积/共享专家计算与 routed 并行更优，可在 source 侧与 routed 并行重叠计算共享专家；注意共享专家在每 rank 本地所有 tokens 上计算，不需跨 rank 通信；**最终必须在同一融合 kernel 内完成**，单独 launch 仅调试。
- **共享专家内核（W8A8，v0 优先）**：
  - 输入 `x`（实际 `B` 行 FP8+scale，或 BF16 先量化后的本地结果；**与 routed 共用同一份 `x_fp8/x_sf`（BF16 输入只量化一次）**；若输入 x 是本地对称/普通 GM，直接用本地副本）；
  - v0 用 **W8A8 E4M3 + E8M0** 权重：`shared_w1_data [S,H,2I_s]`、`shared_w1_scale [S,2I_s,H/32]`、`shared_w2_data [S,I_s,H]`、`shared_w2_scale [S,H,I_s/32]`；S=1 的 2D 输入 prepare 时归一化为 `[1,...]`；支持独立 `I_s`。
  - 对每个共享专家 `s=0..S-1`：
    - GMM1：`shared_w1_data[s] [H, 2I_s]`、scale `[2I_s,H/32]`、`group_list=[B]`（dense E=1）；复用 `gmm_swiglu_quant` 的 E=1 dense 分支/同一 e4m3×e4m3 原生 MX helper；前 `I_s` 列 gate、后 `I_s` 列 up；
    - clamp/SwiGLU/quantize 与路由专家相同（但**不乘 route weight**；
      `topk_weights_type` 对共享无影响）；`shared_l1` 输出 `shared_act_fp8 [B,I_s]` + scale；
    - GMM2：`shared_w2_data[s] [I_s,H]` + scale `[H,I_s/32]`；输出 `shared_out[s] [B,H]` BF16；GMM2 输出宽度必须等于 `H`；
    - 写入 BF16 后不再量化；若 `S>1` 每专家输出分别 BF16 舍入后存 `[S,B,H]`，finalize 逐专家 FP32 相加；不要先把多个共享专家在 BF16 中相加（否则多一次舍入，偏离参考）；
    - shared expert 不计入 `cumulative_local_expert_recv_stats`。
  - 调试阶段可用 S 次独立 kernel launch（每次 E=1）或一个 kernel 内对 `E=S` 用同一份 x 复制行验证语义；**最终交付必须把共享专家计算并入同一融合 kernel**（与 routed 并行/分阶段协作，参考 `mega_moe_arch35.hpp`/URMA shared 策略；Triton 可按 `gmm-combine-udma`/`alltoallv-gmm-udma` 角色并行），不能把 S 次 launch 当最终形态。
- **统计**：metadata kernel 已得到 `expert_counts[L]`；增加 `stats_add` 小 kernel：对 `le` 写 `cumulative_stats[le] += count[le]`（int32；可单 program load/add/store；或 `torch.add_` 在原 stream 上；保留现有 `cumulative_stats` 非连续/重叠校验）。若 `cumulative_stats=None` 跳过。注意最后写回 `y` 与 stats 均需在调用方 stream 可见；`record_stream` 保持现有语义（若接入现有 API）。

### 4.6 GMM1 + SwiGLU + MX 量化内核（改造 `gmm_swiglu_quant`）

#### 4.6.1 与 `mojo_opset` `gmm_swiglu_quant` 的逐项差异

`mojo_opset` `npu_kernels_3` 版本（`gmm_swiglu_quant.py`）关键实现：
- 输入：`x [M,K]` float8e4m3fn；`x_scale [M,K//32]` uint8 e8m0；`weight [E,K,N]` float8e4m3fn；`weight_scale [E,N,K//32]` uint8 e8m0；`group_list [E]` int64 cumsum；`y [M,N//2]` fp8 + `y_scale [M,ceil((N//2)/32)]` uint8。
- 双 accumulator：`acc_act` 取 weight 前 `half_n` 列（gate），`acc_lin` 取 `half_n+offs_n` 列（up）；每个 K tile 调两次 `tl.dot_scaled(x_tile, xs_tile, "e4m3", w_tile, ws_tile, "e4m3", acc=acc)`；x tile 加 `compile_hint(x_tile, "dot_pad_only_k")`。
- 尾列 mask：`s = tl.where(n_mask[None,:], s, 0.0)` 在 reshape 做 amax 前，避免 tail 列影响 32-group scale；`y_scale` store mask `g_col * 32 < half_n`。
- tile 选择 `_stage_tiles(rows,n,k)`：decode <=16 rows 用 BM=16、BN cap128；否则 BM=min(rows,128)、BN cap128；`BK` 受 L1/2 预算约束（`per_k=align32(BM)+2*align32(BN)`，`BK_MAX=512`，`BK_MIN=32`，`BN>=128` 时 `BK<=256` 或 K>=6144 时 512）；`BLOCK_K` 取 pow2 floor 并保证整除 K（`k & -k`）；`CHUNK_M=8`（当 `num_pid_n>=cores` 时按 m-block 带宽调度），否则 1；grid `(num_pid_n, cdiv(m_blocks, chunk_m))`。
- 分组遍历：沿 `group_list` 做 cumsum 走到 `b_lo/b_hi` 的 flat m-block，跳过空组；`w_g = weight + g.to(tl.int64)*K*N`（int64 防溢出）；`group_list` 类型 int64。
- 量化：`groups = s.reshape(BM, N_GROUPS,32)`；`amax = max(abs(groups),axis=2)`；`e = where(amax>0, floor(log2(amax))-8, -127)`；`e=max(e,-127)`；`q = groups * exp2(-e)[:,:,None]`；clamp `[-448,448]`；`to(y.dtype)`；scale `(e+127).to(int32).to(uint8)`。
- **MegaMoE 需要改造的四点**：
  1. **BF16 舍入边界**：`acc_act/acc_lin` 是 FP32 `tl.dot_scaled` 结果；本仓要求 `bf16(x @ W1^T)` 后转 FP32 再做 clamp/SwiGLU。因此在 `act/lin` 计算前/后：
     ```python
     gate = acc_act.to(tl.bfloat16).to(tl.float32)
     up   = acc_lin.to(tl.bfloat16).to(tl.float32)
     if HAS_LIMIT / always runtime limit:
         gate = tl.minimum(gate, limit)
         up   = tl.minimum(tl.maximum(up, -limit), limit)
     s = gate * tl.sigmoid(gate) * up
     ```
     `limit` 来自 `activation_clamp`；不要把 `None` 转成 0（`gmm_swiglu_quant` 用 `swiglu_limit=0` 表示禁用的约定不适用于 MegaMoE；MegaMoE 的 `None` 是 `FP32_MAX`，0 是合法 clamp 0）。`limit` 建议作为 runtime `tl.float32` 标量（`do_not_specialize=["limit"]` 或不专门编译），`HAS_LIMIT` 可仅用于优化（例如值 `== FLT_MAX` 时跳过 min/max），但避免不同 clamp 值导致频繁重编译。
  2. **路由权重位置**：若 `topk_weights_type == 1`，在 `s` 计算后、BF16 舍入前乘：
     ```python
     if EARLY_ROUTE_WEIGHT:  # constexpr
         w = tl.load(recv_w + offs_m, mask=m_mask, other=0.0).to(tl.float32)
         s = s * w[:, None]
     ```
     `recv_w` 是按接收行对齐的 FP32 路由权重（dispatch 时随行发送）；`type=0` 不加载/不乘（finalize 处理）。这里的 `offs_m` 是目标本地接收行号；GMM1 内核读的是目标接收 buffer 行；路由权重数组也按相同行序存放。
  3. **权重布局/FP4**：`w_g` 是 `w1_data[E_local,K,N]`（已转置/已展开 FP8）；`w1_scale[E_local,N,K/32]`；`N=2I`、`HALF_N=I`；`K=H`；第一半 gate/第二半 up 与 gmm 一致。对于 FP8×FP8 直接复用；FP4 走 §3.1 方案 A 展开后的 FP8 权重。
  4. **SwiGLU 公式/数值**：`reference.py` 用 `gate / (1 + np.exp(np.clip(-gate,-80,80))) * up`；`gmm_swiglu_quant` 用 `act * tl.sigmoid(act) * lin`。两者数学相同，但极端 gate 时 `tl.sigmoid` 内部实现/溢出可能不同；实现时可写显式：
     ```python
     # gate / (1 + exp(clip(-gate, -80, 80))) * up
     neg_gate = tl.minimum(tl.maximum(-gate, -80.0), 80.0)
     s = (gate / (1.0 + tl.exp(neg_gate))) * up
     ```
     或经验证后使用 `tl.sigmoid`（MOJO 的 `swiglu` 也用 `tl.sigmoid`）；以 `test_reference`/golden 精度为准。`gate` 裁剪仅上界 `min(gate, limit)`，`up` 裁剪 `clip(up, -limit, limit)`，与 `reference.py:104-107` 完全一致。
  - GMM1 输出量化：`s` 在 `route weight` 后 `s = s.to(tl.bfloat16).to(tl.float32)`（MegaMoE 要求量化前 BF16 舍入；gmm 原实现只在 `s` 量化前做 `s.to(bf16).to(fp32)` 也正是这个位置，注意如果加 early weight 要放在 BF16 之前，然后统一 BF16 再量化）；`reshape` 需 `BLOCK_N % 32 == 0` 且 `N_GROUPS=BLOCK_N//32` 为整数（BN 2 的幂≥32）；`y` 输出 FP8 `[total_rows, I]`，`y_scale [total_rows, ceil(I/32)]` uint8；行号是目标接收布局的全局行号；按 group_list 分段写入连续 `total_rows`，不需要按 expert 额外偏移（`group_list` 已给出累计行号；`offs_m` 从 `start + pid_m*BM`；`weight` 按 `g` 取 expert）。若 `total_rows=0` 跳过/返回空。
  - `group_list` 形状/类型：可由 metadata kernel 生成 int64 `[L]` 前缀（`expert_offsets[1:]`）；`NUM_GROUPS=L`；因为 `L≤128`，kernel 内 while/cumsum 遍历 group 与 `gmm_swiglu_quant` 一致；注意如果某些专家 0 行（空组），`group_list` 相邻相等，`blocks_g=0`，跳过，正确。
  - 参数/meta 建议：`@triton.jit(do_not_specialize=["M", "N", "K", "HALF_N", "NUM_GROUPS", "limit", "ROW_BASE"])`（或更少 dynamic）；`BLOCK_M/N/K/CHUNK_M/TOPK_WEIGHTS_TYPE/EARLY_WEIGHT/NO_LIMIT` 等 constexpr；`E_local` 可能需要 int64 weight 偏移 `g * K * N`（K*N*E 可能 > 2^31，用 `g.to(tl.int64)`）；`x` 行 stride `K`；`x_scale` 行 stride `k_blocks`；`w` stride `N`；`w_scale` stride `k_blocks`（固定 layout 可省 stride 参数）。
  - 输出 scale 指针对齐/尾块：`y_scale` 行 stride `i_blocks = cdiv(I,32)`；`n_mask` 同样保护 `y_scale` store；如果 `I` 不是 32 倍数（API 不允许，I%128），仍保留 mask 防越界。

#### 4.6.2 可执行骨架（示意，非完整代码）

```python
@triton.jit(do_not_specialize=["M", "N", "K", "HALF_N", "NUM_GROUPS", "limit"])
def gmm1_swiglu_quant_kernel(
    x, x_scale, w, w_scale, group_list, y, y_scale, route_w,
    M, N, K, HALF_N, NUM_GROUPS, limit,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    CHUNK_M: tl.constexpr, NO_LIMIT: tl.constexpr, EARLY_WEIGHT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    K_GROUPS: tl.constexpr = BLOCK_K // 32
    N_GROUPS: tl.constexpr = BLOCK_N // 32
    half_n = HALF_N
    k_blocks = tl.cdiv(K, 32)
    k_iters = tl.cdiv(K, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, K_GROUPS)
    n_mask = offs_n < half_n
    b_lo = pid_c * CHUNK_M
    b_hi = b_lo + CHUNK_M
    g = 0; start = 0; flat = 0
    while (flat < b_hi) & (g < NUM_GROUPS):
        end = tl.load(group_list + g).to(tl.int32)
        blocks_g = tl.cdiv(end - start, BLOCK_M)
        flat_next = flat + blocks_g
        if flat_next > b_lo:
            w_g = w + g.to(tl.int64) * K * N
            ws_g = w_scale + g.to(tl.int64) * N * k_blocks
            for pid_m in range(tl.maximum(b_lo - flat, 0), tl.minimum(b_hi - flat, blocks_g)):
                offs_m = start + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = offs_m < end
                acc_gate = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
                acc_up   = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
                for k in range(k_iters):
                    k_ofs = k * BLOCK_K
                    kb = k * K_GROUPS + offs_kb
                    x_tile = tl.load(x + offs_m[:, None] * K + (k_ofs + offs_k)[None, :],
                                     mask=m_mask[:, None], other=0.0)
                    wg_tile = tl.load(w_g + (k_ofs + offs_k)[:, None] * N + offs_n[None, :],
                                      mask=n_mask[None, :], other=0.0)
                    wu_tile = tl.load(w_g + (k_ofs + offs_k)[:, None] * N + (half_n + offs_n)[None, :],
                                      mask=n_mask[None, :], other=0.0)
                    xs_tile = tl.load(x_scale + offs_m[:, None] * k_blocks + kb[None, :],
                                      mask=m_mask[:, None], other=0)
                    wsg = tl.load(ws_g + offs_n[:, None] * k_blocks + kb[None, :],
                                  mask=n_mask[:, None], other=0)
                    wsu = tl.load(ws_g + (half_n + offs_n)[:, None] * k_blocks + kb[None, :],
                                  mask=n_mask[:, None], other=0)
                    tl.extra.cann.extension.compile_hint(x_tile, "dot_pad_only_k")
                    acc_gate = tl.dot_scaled(x_tile, xs_tile, "e4m3", wg_tile, wsg, "e4m3", acc=acc_gate)
                    acc_up   = tl.dot_scaled(x_tile, xs_tile, "e4m3", wu_tile, wsu, "e4m3", acc=acc_up)
                # 关键：本仓契约先 BF16 舍入 GMM1 输出
                gate = acc_gate.to(tl.bfloat16).to(tl.float32)
                up   = acc_up.to(tl.bfloat16).to(tl.float32)
                if not NO_LIMIT:
                    gate = tl.minimum(gate, limit)
                    up   = tl.minimum(tl.maximum(up, -limit), limit)
                # 与 reference.py 一致的稳定 sigmoid
                s = (gate / (1.0 + tl.exp(tl.minimum(tl.maximum(-gate, -80.0), 80.0)))) * up
                if EARLY_WEIGHT:
                    w_route = tl.load(route_w + offs_m, mask=m_mask, other=0.0).to(tl.float32)
                    s = s * w_route[:, None]
                s = tl.where(n_mask[None, :], s, 0.0)
                s = s.to(tl.bfloat16).to(tl.float32)
                groups = s.reshape(BLOCK_M, N_GROUPS, 32)
                amax = tl.max(tl.abs(groups), axis=2)
                e = tl.where(amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0)
                e = tl.maximum(e, -127.0)
                q = groups * tl.exp2(-e)[:, :, None]
                q = tl.minimum(tl.maximum(q, -448.0), 448.0)
                tl.store(y + offs_m[:, None] * half_n + offs_n[None, :],
                         q.reshape(BLOCK_M, BLOCK_N).to(y.dtype.element_ty),
                         mask=m_mask[:, None] & n_mask[None, :])
                gp = tl.arange(0, N_GROUPS)
                g_col = pid_n * N_GROUPS + gp
                tl.store(y_scale + offs_m[:, None] * i_blocks + g_col[None, :],
                         (e + 127.0).to(tl.int32).to(tl.uint8),
                         mask=m_mask[:, None] & (g_col[None, :] * 32 < half_n))
        flat = flat_next; start = end; g += 1
```

说明：上式 `NO_LIMIT` 可通过 `limit == FLT_MAX` 在 host 选择 constexpr，或直接总是 min/max（避免 `NO_LIMIT` 导致两套编译）；`i_blocks = tl.cdiv(half_n, 32)`（在 kernel 外/内部计算）；GMM2 内核可仿照此骨架写一个更简单的 `gmm2_bf16_kernel`：单 accumulator、weight `[E,I,H]`、scale `[E,H,I/32]`、group_list 同样、输出 `z = acc.to(tl.bfloat16)` 到 `gmm2_out + offs_m*H + offs_n`；也可把 GMM1/GMM2 合并成通用 grouped scaled GEMM helper（`SINGLE_ACC` bool），但注意 GMM1 的 epilogue 是 Vector 运算，GMM2 仅 BF16 store，拆开便于 UB 和调度。

### 4.7 编译配置、Tile 与核数选择

- **GMM kernel（混合 CV）**：
  - 参考 `gmm_swiglu_quant` 的 tile：`BM` 建议 power-of-two（16/32/64/128），Decode 且 `rows_per_expert` 小用 16/32/64；`BN` 2 的幂 64/128（若 I 很小可 32/64；注意 N=I 最大 4096；gmm_swiglu 默认 BN cap 128；`N_GROUPS=BN//32`）；`BK` 2 的幂且整除 K（默认 128/256；K=H 或 I；K=64*odd 时 BK 至少 64；`BK_MAX=256/512` 需按 L1 预算；可用 `_stage_tiles` 简化版）；
  - `CHUNK_M`：`num_pid_n = cdiv(I, BN)`；当 `num_pid_n >= n_aicore` 时用 8（一个 program 负责 8 个 m-block 的同一 n-block，减少 program 数/提高 L2 复用），否则 1；grid `(num_pid_n, cdiv(m_blocks_upper_bound, CHUNK_M))`，`m_blocks_upper_bound = min(total_rows, cdiv(total_rows, BM) + L - 1)`（考虑空组/每组 round up）；如果 grid 乘积可能远大于 AIC 数，考虑改成持久化 `grid=(num_aicore,)` + 内部遍历 tile（tutorial 建议 grid≤物理核；gmm_swiglu 的 CHUNK_M 是对此的折中，实测调）；
  - Launch options（混合 CV）：`enable_dynamic_cv_pipeline=False, enable_mixed_cv=True, compile_mode="simd", disable_auto_inject_block_sync=True`（若完全用编译器自动 CV 同步，可先按 gmm_swiglu_quant 默认不显式传；若手写 `al.scope/sync_block_*` 必须按教程设置）；UB 紧张时 `multibuffer=False`；`enable_preload` 按实测；避免 `tl.maximum` 的 `propagate_nan=NONE` 额外 UB；
  - 若显式拆 Cube/Vector scope：参考 `alltoallv-gmm-udma.py`（Vector scope local copy/send + Cube scope `tl.dot`）和 `gmm-combine-udma.py`（Cube tile 完成 `sync_block_set`，Vector `sync_block_wait`）；GMM1 的 `tl.dot_scaled`+Vector epilogue 可以先让编译器自动处理（像 gmm_swiglu_quant 不加 `scope`），确认寄存器/UB 足够后再显式 scope 调优。
- **纯 Vector kernel（input_quant / metadata / pack / finalize / stats）**：
  - grid 用 `driver.active.utils.get_aivector_core_num()`（或 `get_device_properties()["num_vectorcore"]`）；每个 program 循环多任务；
  - `BLOCK_H`/列块根据 248KB UB：遵循 `moe_finalize_routing` 的经验（bf16 4096 / fp32 2048 单行块最大，加上 mask/索引/双缓冲要更小；建议从 512/1024/2048 起 autotune）；长 H 分列块循环；`K`/`S` 用 constexpr/静态展开；`tl.arange` 2 的幂；
  - `metadata` 中 `P*L`（最多 16384）做 cumsum 可能大；分块扫描或仅对本地 `L` 和 `P` 小维度做；避免在 UB 放超大 1D block。
- **Dispatch/Combine 通信 kernel**：纯 Vector grid = vector core 数；按 peer 分区、packer/consumer 角色（参考 `moe-dispatch-udma.py` 的 `_sender_config` / `PRODUCERS` / `OWNERS` / `RECEIVERS` 角色计算，必须覆盖 `world_size-1` 个 sender 或允许一个核处理多个 peer 但每个 peer 唯一；确保 roles 之和 = cores 或按 stride 分配；不要只在 `program_id < P-1` 时导致 P 很大核不足——可按 stride `range(pid, peer_count, ncore)` 让一核多 peer，只要每个 peer 单核即可）。
- **参数动态化**：`rank`、`world_size`（若跨 shape 复用）、`epoch`、`activation_clamp`、`B`、`total_rows` 等用 `do_not_specialize`；`E_local`/`L`/`H`/`I`/`K`/`S`/`MMA`/`TOPK_WEIGHTS_TYPE` 等布局/模板参数 constexpr；避免在 forward 中因 `B`/`clamp` 变化触发大量重编译（可用 `triton_dist.tune.autotune` 或磁盘缓存）。

### 4.8 建议的分阶段落地路线（给后续 agent 的执行顺序）

> **2026-12-18/21 更新：本节旧路线已废弃，最新路线见 `megamoe_triton_w8a8_plan.md` §4.3（M0-M4，含 M2.5 单融合 kernel 收敛；W8A8 先行、EP4/8 调试、EP16/32 验收、模块级测试、容量核算）。最终门禁：单次 forward 单融合 kernel，融合范围对齐 AscendC；multi-kernel 只能做调试脚手架。下面保留为 W4A8 后续阶段的历史参考。**

**M0（无 NPU，可立即做）**
1. 在独立 `megamoe_triton` 模块写 `weights.py::prepare_weights_triton`（FP4→E4M3 精确展开 + 转置 + scale 字节 reshape），用 NumPy/PyTorch CPU 与 `reference.py::unpack_weight/expand_fp4_to_fp8` 逐字节比对；覆盖 FP4/FP8、2D/3D shared、不同 `I_s`、packed int16/int32 scale、非法形状拒绝。
2. 写纯 Python 路由/metadata 参考函数：输入 `topk_idx` 生成 `count_matrix`、`send_bucket_base`、`scatter_map`、`expert_offsets`、`source_offsets`；用现有 `benchmark.inputs`/`golden` 路由模式验证 balanced/random/skewed、空专家、B=1、尾块，并生成手工小例子对照 `reference.local_reference`。
3. 用 Host mock/CPU 验证 `input_quant` 公式（含零块 scale=0、RNE 边界）与 `finalize` 公式。

**M1（单卡设备 kernel 正确性；需要 950）**
1. `input_quant` kernel vs CPU `reference.quantize_input`（FP8 码字差≤1 LSB / scale 逐字节；写专门的 dual-reference 比较）。
2. `gmm1_swiglu_quant_kernel`（输入 `group_list`、已准备 FP8/FP4-expanded 权重）vs CPU `reference.expert_forward`/torch 参考；覆盖 E=1/多专家/空组、clamp None/10/0、`topk_weights_type=0/1`、`route weight` 负/零、尾行/尾列（API 形状内 H/I 对齐但测试额外随机小尾块可用非 API smoke 测试 kernel 本身）。
3. `gmm2_bf16_kernel` vs `bf16(dequant @ W2.T)`；检查 BF16 舍入一致。
4. `finalize` + `shared` 单卡模拟：构造 `returned`/`scatter_map` 验证最终 BF16 累加、一次舍入、共享专家加和/不乘权、stats 累加。

**M2（多卡通信正确性；P=2,4,8）**
1. metadata count 交换 + dispatch pack/local copy/UDMA send + wait：对比所有 rank 的 `recv_x/recv_sf/recv_w` 字节级与 `count_matrix/expert_offsets`；在 `moe-dispatch` 路由模式、空桶、B=1、只有本地路由、peer 均有数据等 case 测；确保无死锁、重复调用 epoch 递增。
2. GMM1/GMM2 在接收布局上运行，`returned` 回传 + finalize：先用 smoke 配置 `B=1,17,96; H=1024,I=256,E=8,K=2; P=2,4,8` 与 `golden.py` 生成的 CPU golden 对比；再测 shared1、`activation_clamp=10`、`topk_weights_type=1`、BF16/FP8 输入、negative route weights、skewed 路由、空本地专家（某 rank 0 行仍参与通信）。
3. 与 `CascadeReference` 对照，确认输出精度在 golden 比较阈值内；对照 `cumulative_local_expert_recv_stats` 精确相等；多轮调用（不同 B 切换、epoch、信号未残留）与 `test_repeatability`。

**M3（集成、容量与性能）**
1. 接入/对齐公开 API（独立模块 → 可选 `backend="triton"`；保留现有 native 测试）；实现 `base`/多 view/stream/event/record_stream 行为（若要求兼容现有 `SymmBuffer`；EP32 特殊路径不在 v0）。
2. 实现有界流式 ring/credit 版本替代全量 `Rmax` 接收 buffer；通过 `num_max_tokens_per_rank` 容量上限与 40GB 检查；跑大配置 `deepseek_v4_pro`、shared1、model_1、smoke。
3. 性能：用 `triton_dist.tune.autotune`/`torch.npu.Event` 测各阶段；调 `BLOCK_M/N/K`、`CHUNK_M`、publish group、ring depth、QP 数、packer/consumer 角色；把 Dispatch/Combine 与 GMM1/GMM2 以混合 CV/角色并发融合（参考 `gmm-combine-udma.py`、`alltoallv-gmm-udma.py`、`dispatch-gmm-udma.py`）；验证 graph/replay 前准备与多流生命周期（如要求）。
4. 重跑现有全部 CPU 测试 + 新增 Triton 模块测试 + 950 精度/性能验收脚本。

---

## 5. Mermaid 逻辑图

### 5.1 v0 调试流程（多 kernel，仅模块测试/正确性脚手架，**非最终交付形态**）

> 最终必须把下列阶段收敛到单个 Triton 融合 kernel（与 AscendC 融合范围一致）；
> 下图仅用于解释数据依赖与模块级调试。

```mermaid
flowchart TB
    subgraph HOST["Host / Python (TritonSymmBuffer)"]
        INIT["shmem.aclshmem_init(UDMA)<br/>QP config, 2MiB 对齐对称堆 <=40GB"]
        W["prepare_weights_triton<br/>FP4→E4M3 精确展开 / 转置<br/>w1[L,H,2I], w2[L,I,H]<br/>scales[L,N,K/32] uint8"]
        XQ["input_quant kernel (若 x 为 BF16)<br/>BF16→MXFP8 block32"]
        META["metadata kernel<br/>route histogram / count exchange<br/>bucket prefix / scatter_map<br/>expert_offsets / source_offsets"]
        DISP["dispatch kernel<br/>pack FP8+scale(+weight)<br/>UDMA send to peers + local MTE copy<br/>ready signals (epoch)"]
        G1["gmm1_swiglu_quant kernel<br/>dot_scaled gate/up (FP32)<br/>→ BF16 round → clamp → SwiGLU<br/>→ (type1 ×route weight) → BF16 → MX quant"]
        G2["gmm2_bf16 kernel<br/>dot_scaled → BF16 gmm2_out"]
        CMB["combine send kernel<br/>bucket UDMA put → source returned<br/>local self copy / quiet / done signals"]
        FIN["finalize kernel<br/>Σ_k (type0: w_k·BF16 returned)<br/>+ shared BF16 sum in FP32<br/>→ once BF16 cast y; stats"]
    end

    INIT --> META
    W --> G1
    XQ --> DISP
    META --> DISP
    DISP --> G1
    G1 --> G2
    G2 --> CMB
    CMB --> FIN
    XQ --> FIN
    W --> G2
```

### 5.2 路由、桶布局与数据不变量

```mermaid
flowchart LR
    subgraph SRC["源 rank s 的 B*K 路由槽 (b,k)"]
        R["topk_idx[b,k] = e<br/>d = e//L, le = e%L<br/>C_s[d,le]++"]
    end
    subgraph PLAN["源本地桶布局 (按 (d,le) 固定顺序)"]
        B1["send_bucket_base_s[d,le]<br/>= 前缀和 C_s"]
        B2["bucket_routes[return_pos]<br/>= (b,k)<br/>scatter_map[b*K+k] = return_pos"]
    end
    subgraph DST["目标 rank r 接收布局 [le][source][row]"]
        D1["recv_counts[s,le] = C_s[r,le]<br/>expert_count[le] = Σ_s C_s[r,le]<br/>expert_offsets[le] = 前缀"]
        D2["源 s 写入行基址:<br/>expert_offsets[le] + Σ_{s'<s} C_{s'}[r,le]"]
        D3["GMM1/GMM2 按 group_list=expert_offsets<br/>行序 = 接收行序"]
    end
    subgraph RET["源 rank s 的 returned 对称缓冲 [B*K,H] BF16"]
        R1["桶 (d,le) 偏移 = send_bucket_base_s[d,le]<br/>目标 r 回传 bucket (s,le) 到该偏移<br/>行序 = 源发送顺序"]
        R2["finalize: returned[scatter_map[b*K+k]]"]
    end
    R --> B1 --> B2 --> D1 --> D2 --> D3 --> R1 --> R2
```

> **实现不变量**：源打包顺序 = 目标接收布局内 `[le][source]` 行顺序 = 目标 GMM2 输出行顺序 = 目标回传源 `returned` 的桶内顺序；源仅需 `scatter_map` 即可按原始 `(b,k)` 取值。目标计算源 `send_bucket_base_s` 依赖**所有 rank 交换完整的 `C[source,dest,le]` 矩阵**（或额外发送桶基址元数据），且所有 rank 使用统一桶顺序 `(d,le)`。

### 5.3 UDMA / 信号时序（单轮 forward）

```mermaid
sequenceDiagram
    participant S as 源 rank s
    participant D as 目标 rank d
    participant F as 对称信号/缓冲

    Note over S,D: epoch = generation++（workspace 创建时清零一次，之后单调 set）

    S->>S: metadata: 计算 send_bucket_base / scatter_map；交换 count matrix
    S->>S: pack: gather x[row], x_sf[row], (route_weight[row])
    S->>F: putmem_nbi(dest=recv_x/recv_sf/recv_w + offset, src=packed + offset, pe=d)
    S->>S: quiet_lowlevel(d, transport=UDMA)
    S->>F: dl.notify(ready_flags[src=s, dst=d], d, epoch)
    Note over S: s==d 时改走本地 MTE tl.store + quiet_lowlevel(MTE) + notify(self)

    D->>F: wait(ready_flags[src, dst=d], 1, "sys", "acquire", waitValue=epoch)
    D->>D: consume_token(recv_x, token) → GMM1 → act/quant → GMM2 (BF16 gmm2_out)
    D->>D: finish round ack (可选，防止复用信号/缓冲)
    D->>F: putmem_nbi(dest=source_returned + bucket_offset, src=gmm2_out + row_offset, pe=s)
    D->>D: quiet_lowlevel(s, UDMA)
    D->>F: dl.notify(done_flags[dst=d, src=s], s, epoch)
    S->>F: wait(done_flags[src, dst], ..., waitValue=epoch) for all D
    S->>S: finalize: load returned[scatter_map[b*K+k]] × w_k + shared → BF16 y
```

### 5.4 内存分区（v0 简化；v1 将 recv_* 改 ring）

```mermaid
flowchart TB
    subgraph LOCAL["每 rank 普通 GM workspace（非对称）"]
        L1["packed_x [B*K,H] FP8<br/>packed_sf [B*K,H/32] u8<br/>packed_w [B*K] f32(type1)"]
        L2["scatter_map [B*K] int32<br/>bucket_routes [B*K] int32<br/>expert/source offsets / group_list"]
        L3["act_fp8 [R,H/32? 实际 I] + act_sf [R,I/32]<br/>gmm2_out [R,H] BF16<br/>shared_out [S,B,H] BF16"]
    end
    subgraph SYM["每 rank 对称内存（所有 rank 同大小，2MiB 对齐）"]
        S1["recv_x [Rmax,H] FP8<br/>recv_sf [Rmax,H/32] u8<br/>recv_w [Rmax] f32 (type1)"]
        S2["returned [B_cap*K,H] BF16"]
        S3["count_matrix [P, P*L] int32<br/>ready_flags / done_flags (每槽 64B/256B 对齐)"]
        S4["可选：shared 输入/输出若需跨卡访问则对称；否则放本地"]
    end
    L1 -->|"UDMA src(本地 GM 可作源)"| S1
    S1 --> L3
    L3 -->|"UDMA src"| S2
    S2 --> L3
```

---

## 6. 验证与测试计划

### 6.1 本机（无 NPU）可做

1. **现有 CPU 测试回归**：
   ```bash
   cd /home/shenzhaofeng/DeepEP
   python -m pytest experiments/megamoe/tests/test_reference.py \
     experiments/megamoe/tests/test_golden.py \
     experiments/megamoe/tests/test_public_api.py -q
   ```
   新 Triton 模块的纯 Python/CPU 单元测试（权重展开字节、metadata/桶偏移/scatter map/参考实现）也应可本机跑。
2. **权重布局/字节测试（W8A8 优先）**：对 `reference.make_weights(native_fp8=True)` 生成的随机 routed+shared FP8 权重及 int16/int32/uint8 E8M0 scale，断言 `prepare_weights_triton` 输出的 `[L,K,N]`/`[S,K,N]` 转置与 N-major scale `[...,N,K/32]` 字节正确，`unpack_weight(fp8=True)` 数值一致；覆盖 S=1 2D、S>1、独立 `I_s`、非法形状。W4A8 的 FP4→E4M3 展开逐字节测试作为后续接口预留（`expand_fp4_to_fp8` oracle），不阻塞 v0。
3. **Metadata 数学单测**：用 Python 实现桶/前缀/scatter map，构造小例子手工校验：
   - `C_s[d,le]` 计数、`expert_offsets/source_offsets`、目标行位置；
   - 路由 `scatter_map` 是一一映射，`returned[scatter_map]` 与按 `reference.local_reference` 计算的值一致；
   - 空专家、B=1、K=1、skewed、负/零权重、单源全本地、跨源混合等。
4. **输入/激活/量化数值单测**：在 CPU 上以 Python/NumPy 计算 `gate/up/clamp/SwiGLU/type1 weight/MX quant` 与 `reference.py` 逐项对比；边界：零块、极大/极小有限值（注意 E8M0 范围）、clamp=0、clamp=FLT_MAX、negative gate。
5. **接口/权重契约测试**：参考现有 `test_public_api.py` 模式，为新模块写 fake/mock 测试（不启动 kernel）：对齐参数校验、重叠/别名拒绝、0 长度/空 expert、共享专家尺寸、非连续权重拒绝或 densify 行为（明确契约）。

### 6.2 950 设备侧（后续在有卡环境执行）

1. **通信层分离测试**（对应 `docs_ascend/zh/developer-guide/kernel-debugging/precision.md` 分层方法）：
   - 单 kernel 只做 metadata + count exchange，检查所有 rank 的 `count_matrix/expert_offsets` 与 CPU oracle 逐字节/逐元素相等；
   - Dispatch-only：比较每 rank 的 `recv_x/recv_sf/recv_w` 与 CPU 参考按 `(expert,source)` 布局完全一致（FP8/scale 按字节相等）；
   - Combine-only：构造已知 `gmm2_out` 行，验证 `returned` 布局和 `scatter_map` 归约与 CPU 参考一致。
2. **计算内核测试**（单卡或 P=1 本地模拟）：
   - `gmm1_swiglu_quant` 输出 `(y_fp8, y_scale)` vs CPU `torch` 参考/`_golden_silu_half`；参考 `mojo_opset` 的 dual-reference 标准（dequant 值峰值/RMSE/bias ratio + codeword ≤1 LSB + scale ratio）；
   - 测试 `activation_clamp ∈ {None, 0.25, 10.0}`、`topk_weights_type ∈ {0,1}`、`K/H/I` 尾块（即使 API 对齐，也测试 kernel 对非整除 block 的 mask）、空组/稀疏 decode、重复调用 bitwise/repeatable；
   - `gmm2` 输出 BF16 与 `reference.expert_forward` 最后一步一致（注意 GMM1 输出 BF16 后再 activation 的差异必须已修正）。
   - **W8A8 shared**：对照 native_fp8 shared weights 的 `reference.expert_forward` 路径；覆盖 S=1/S>1、独立 I_s、不乘路由权、每专家单独 BF16 后在 finalize FP32 相加、不计入 stats、与 routed 共用同一输入量化。
3. **全链路精度**：
   - `smoke`（`B=1,17,96; H=1024,I=256,E=8,K=2,S=0`）P=2/4/8；`model_1`（`H=4096,I=1536,E=352,K=8,S=1`，可按硬件显存缩小 B）；`deepseek_v4_pro`（`B=96,4096`，需要流式/足够显存）；`deepseek_v4_pro_shared1`；
   - 覆盖 `input_kind ∈ {bf16, fp8}`、`routing ∈ {balanced, random, skewed, random-balanced}`、`activation_clamp=None/10`、`topk_weights_type=0/1`、共享专家 `shared_fixture`/`shared_intermediate`；
   - 与 `golden.py::compare`（`diff_thd=0.01,pct_thd=0.05,max_diff=0.1`）和 `CascadeReference`/`accuracy.py` 对比；`counts`/`cumulative_stats` 精确相等；检查 `y` 全 finite。
4. **并发/生命周期/压力**：
   - 同一 Buffer 连续多次调用（B 变化、不同 clamp/权重类型固定、epoch 递增），验证信号不残留、输出不污染、无挂死；
   - 多 stream 调用、`record_stream`/事件依赖（若接入现有 API）；`destroy`/`finalize` 前同步、重复 destroy 幂等；
   - 异常路径：某 rank 输入非法（重叠、shape 错、未知 backend、SHMEM 容量超 40GB）在所有 rank 一致报错（参考 `validation.collective_check`）；不要让部分 rank 卡死。
5. **性能**：
   - 关闭 timer/打开 timer 分别测；用 `torch.npu.Event`/`trition_dist.tune.autotune` 比较各阶段；与现有 native `deepseek_v4_pro`/shared1 基线对比（注意当前本地无设备，留待有卡 CI）；重点观察 Dispatch/Combine 带宽、GMM1/GMM2 吞吐、publish group/ring depth/QP/role 平衡、UB 占用（`ENABLE_PRINT_UB_BITS=1`）。

### 6.3 模块级测试（2026-12-18 增补）

模块级测试可行，分为三层，详细设计见 `megamoe_triton_w8a8_plan.md` §5：

1. **CPU 单测（低复杂度，必做）**：`layout.py` 路由/桶/偏移/scatter_map、`weights.py` W8A8 routed+shared 布局与字节视图、参考数值 oracle、接口/fake metadata；无需 NPU。
2. **单卡 kernel 单测（低-中，必做）**：`input_quant`、`gmm_swiglu_quant`、`gmm2`、**`shared`（W8A8 dense，S=1/多 S、独立 I_s）**、`finalize` 独立进程直接调用模块 `run`，不初始化 SHMEM；与 `reference.py` 对齐并做 repeatability bitwise。
3. **模块级分布式测试（中，必做）**：`metadata`/`dispatch`/`combine` 各一个独立 `torchrun` 脚本（EP4/EP8），真实 SHMEM UDMA、一次 init/finalize、注入 CPU 预计算 metadata、与 CPU golden 做字节级比对；不自行 mock SHMEM runtime。  
   可选 L3 编译/IR/ABI 单测可参考 `triton_dist/test/ascend/api` 的 ASTSource/MLIR/monkeypatch 方式，不作为 v0 阻塞项。测试进程必须与 `deep_ep._native` 活跃 SHMEM 会话隔离。
4. **最终单融合 kernel 门禁（不可省略）**：profiler/trace 检查单次 forward 设备 kernel 数 == 1、无隐藏 torch 算子/同步读回；单 kernel 覆盖与 AscendC `Process()` 相同的融合范围；单 kernel 输出与模块级 golden/golden.py 一致；multi-kernel pipeline 只能作为调试对照，不能通过最终验收。

---

## 7. 风险、坑与待后续确认事项

| 风险/待确认 | 说明与建议 |
|---|---|
| **mojo 残留开发过程风险** | `~/mojo_opset_x` dev4 最终文件仍带 `@libentry()`（与 v9 摘除结论相反）、`rows==0` 的 `gmm_swiglu_quant` 输出 scale 形状错误、`group_list` 值未校验、cast 饱和记录矛盾。复用骨架前逐条核对 `megamoe_triton_w8a8_plan.md` §1.3，默认不加 `@libentry`、保留显式 ±448 clamp、补齐 2D 空输出与 metadata 值校验 |
| **Triton 混合 MX 支持（W4A8 后续）** | 当前先做 W8A8（e4m3×e4m3 原生 MX），W4A8 等底层支持；后续若做，可先离线 FP4→E4M3 展开复用 W8A8 内核，或等 triton-ascend 增加原生混合 MX lowering；方案 B/C 的性能与 scale code0/255/fast_math 边界需在 950 实测 |
| **`tl.dot_scaled` 细节** | 确认目标 950 构建的 Triton 版本满足 e4m3×e4m3 原生路径、scale uint8 `[M,K/32]`/`[N,K/32]`、`BLOCK_K` 整除 K、K%64 文档约束、`fast_math` 行为、`compile_hint("dot_pad_only_k")` 是否必需；用 `TRITON_KERNEL_DUMP=1` 检查生成的 IR 是否落到 `MatMulMxOp` 而非 BF16 分解 |
| **SHMEM 库/会话冲突** | DeepEP `_native` 内置 SHMEM revision `b41a8fa`（v1.8.0）vs Triton 子模块 `246d038`；同一进程不能同时加载两份 `libshmem.so` 或两次 init；需确认目标环境 Python `shmem` wheel 与 Triton/Triton-distributed-ascend 构建版本一致，优先独立进程/独立模块 v0，或扩展 native runtime 暴露对称 tensor 视图 |
| **UDMA 信号/竞争** | 单 `(peer,qp)` 单核；UDMA 不能 self；`putmem_nbi` 必须 quiet；`putmem_signal_nbi_lowlevel` 仅 UDMA+SET+uint64；信号槽 64B/256B 对齐；`dl.wait` 非消耗 + `consume_token`；epoch 单调 set 免 reset；不要在多核/多 peer 共用未对齐槽；barrier/sync 不排空 UDMA；`returned`/对称基址不能传 rank-local subview |
| **大容量/40GB 限制** | 全量 `recv_x [P*B_cap*min(K,L),H]` 在大配置下超 40GB；v0 必须做容量校验/拒绝，v1 必须实现 ring staging+credit 或降低容量；对称分配全部 rank 等大、2MiB 对齐、集体创建释放 |
| **数值舍入差异** | GMM1 输出 BF16 舍入、GMM2 BF16 舍入、SwiGLU 前 clamp、type1 乘权位置、量化前 BF16 舍入、零块 scale=0、最终单次 BF16 舍入；`tl.cast` 到 FP8 的 RNE/饱和/NaN 行为要在 950 上实测；`tl.sigmoid` vs `exp` clip；建议保留现有 `reference.py` 单测并新增 Triton dual-reference 检查 |
| **Triton-Ascend UB/编译器限制** | 248KB UB；CV 尾轴 512B 对齐；非 2 的幂 BM/BN/BK 可能 UB overflow/cube fault；`tl.maximum` NaN 处理增加 UB；指针别名假设；grid 过大性能差；显式 `scope/sync_block` 必须配合 `disable_auto_inject_block_sync=True`；动态标量需 `do_not_specialize`；int64 偏移防溢出；`tl.dot_scaled` 输出仅 FP32 |
| **共享专家与 `topk_weights_type`** | **W8A8 共享专家 v0 优先支持**（不再后置）；共享 `I_s` 可与路由 `I` 不同；共享输入与 routed 共用同一份量化 x；共享不乘权、输出各自 BF16 舍入后 FP32 加、不计入 stats；需 2D/3D shared 权重和 native_fp8 shared golden；type1 需额外 dispatch `route_w` 并在 GMM1 激活后/量化前乘；type0 在 finalize 乘；两者不可交换；所有 rank buffer 配置/模式一致 |
| **API/测试兼容** | 现有 native 路径测试 mock NZ `format_cast`/Plan；现有 native `SymmBuffer` 拒绝 `fp8xfp8`+shared 是 native 门禁，Triton 独立模块 v0 需绕过并支持 W8A8 shared；后续 `SymmBuffer(backend="triton")` 只为 triton 分支放宽 W8A8+shared 校验并同步 `backend.py/_runtime.py/weights.py/validation/package` 和 `test_public_api`，不要破坏 native 测试；golden 需新增 native_fp8 routed+shared fixture/oracle |
| **最终产品形态 / 多 kernel 误交付** | 必须保持最终成品为**单个 Triton 融合算子、单次 forward 仅 1 个 device kernel，融合范围对齐 AscendC MegaMoE 单 kernel `Process()`**；模块级独立 kernel/multi-kernel pipeline 仅作 M1/M2 调试和模块测试，不能作为最终交付或性能对比路径。M2.5/M3 必须做 kernel launch count == 1 门禁；单 kernel 内用角色分工/`sync_block_*`/整数 flags/credits/UDMA 信号同步，禁止普通 store 跨核自旋 barrier、`atomic_xchg` 和 float atomics |
| **性能预期管理** | W8A8 先走原生 e4m3×e4m3；W4A8 后续若用 FP4→FP8 展开会权重 2× 带宽/显存；v0 多 kernel（仅调试）有 launch/同步开销；最终单融合 kernel 需按教程角色并行/混合 CV/流式 ring 重叠通信与计算；用现有 native 性能配置（BS 96/4096）对比；不要在没有 950 实测前宣称达标 |
| **输入/路由边界** | `topk_idx` 无 `-1`、同 token 不重复、专家 ID 合法；`activation_clamp=None→FLT_MAX`；`topk_weights` 可负/零；空本地专家仍参与通信；`x` FP8 时不可重新量化；`x_sf`/weight scale 只做字节 view；H/I 对齐；`cumulative_stats` 精确累加且不与输入重叠 |

---

## 8. 关键源码/文档索引

### 8.1 本仓 MegaMoE

| 主题 | 位置 |
|---|---|
| 公开 API / `SymmBuffer` / `transform_weights_for_mega_moe` | `experiments/megamoe/python/deep_ep_experimental/megamoe/api.py:75`、`:358`、`:498`、`:534`、`:546`、`:748` |
| 数值参考（量化、FP4、expert_forward、local_reference） | `.../megamoe/reference.py:45`、`:58`、`:72`、`:101`、`:115` |
| CPU Golden / 比较阈值 | `.../megamoe/golden.py:27`、`:128`、`:249` |
| NPU Cascade 参考 | `.../megamoe/cascade.py:266`、`:287`、`:312` |
| 路由/权重更新准备 | `.../megamoe/weights.py:139`、`:611`；`numerics.py`；`validation.py` |
| 数值/边界锚点测试 | `experiments/megamoe/tests/test_reference.py`、`test_golden.py`、`test_public_api.py` |
| 原生 MTE/URMA/EP32 流程与配置 | `experiments/megamoe/README.md`；`csrc/kernels/mega_moe/mega_moe_arch35.hpp`；`mega_moe_common/common/mega_moe_workspace.hpp:60-360`；`mega_moe_peermem.hpp:520-820`；`csrc/forward.cpp:975` |
| 既有本仓调研报告 | `megamoe_operator_report.md`、`moe_dispatch_combine_report.md`、`comm_terminology.md` |

### 8.2 Triton-distributed-ascend

| 主题 | 位置 |
|---|---|
| API 中文总览、阻塞性/约束表 | `Triton-distributed-ascend/API_REFERENCE_zh.md` |
| `dl.*` 原语 | `python/triton_dist/language/distributed_ops.py:56-151` |
| Ascend 设备端 SHMEM 封装 | `python/triton_dist/language/extra/ascend/libaclshmem_device.py`（RMA `:779-895`、signal `:944-1086`、quiet/fence `:1090-1164`）；`aclshmem_constants.py` |
| 分布式语义/运行时机制 | `docs_ascend/zh/api/triton_dist_semantics.rst`；`docs_ascend/zh/DistributedOps.md`；`docs_ascend/zh/architecture.md` |
| 单算子开发/性能/UB | `docs_ascend/zh/developer-guide/kernel-development/td_kernel_dev.md`；`docs_ascend/zh/developer-guide/kernel-performance/performance_optimization.md` |
| Host 初始化/QP/常量 | `tutorials/ascend/utils.py`；`docs_ascend/zh/api/shmem_host.rst` |
| Dispatch 教程 | `tutorials/ascend/moe-dispatch-udma.py`（`_segment_plan:214`、`build_receive_tasks:281`、`kernel_dispatch_tile_pipeline:506`、`launch_dispatch:869`） |
| Combine 教程 | `tutorials/ascend/moe-combine-udma.py`（`kernel_prepare_combine_metadata:86`、`kernel_udma_combine_direct:135`、`kernel_scatter_sum:235`） |
| AllToAllV-GMM / GMM-AllToAllV | `tutorials/ascend/alltoallv-gmm-udma.py`（`_alltoallv_copy_local:329`、`_alltoallv_send_peer:398`、`_alltoallv_gemm_cube:466`、`_alltoallv_gmm_single_kernel:567`、`_build_dispatch_routes:1015`）；`gmm-alltoallv-udma.py`（`_gmm_alltoallv_oneshot_kernel:539`、`_oneshot_plan_lists:1002`） |
| Dispatch+GMM 元数据/融合 | `tutorials/ascend/dispatch-gmm-udma.py`（`kernel_dispatch_gmm_metadata:113`、`kernel_dispatch_gmm_fused:269`、`DispatchGmmWorkspace:544`） |
| GMM+Combine 融合 | `tutorials/ascend/gmm-combine-udma.py`（`prepare_scan:738`、`prepare_tiles:765`、`batch_send:839`、`single_reduce_tokens:867`、`single_batch_gmm_cube:919`、`single_gmm_send_reduce:981`） |
| UDMA/MTE 双链路与约束 | `docs_ascend/zh/tutorial/reverse_all2all.md`；`tutorials/ascend/reverse-all2all-udma.py`；`allgather-gemm-udma.py` |
| 编译选项/Autotune | `docs_ascend/zh/developer-guide/kernel-performance/operator_performance_testing_and_tuning_autotune_guide.md`；`docs_ascend/zh/api/autotune_api.md` |

### 8.3 triton-ascend

| 主题 | 位置 |
|---|---|
| `tl.dot_scaled` 约束/示例 | `docs/zh/python-api/_ascend_constraints.py:776-795`；`docs/zh/python-api/_examples/triton.language.dot_scaled.py`；`python/triton/language/core.py:2064`；`python/triton/language/semantic.py:1653-1727` |
| `tl.dot_scaled` lowering（原生 vs 分解） | `third_party/ascend/lib/TritonToLinalg/TritonOpConverter.cpp:3114-3245`（`isFP8Input/isFP4Input/useNativeMx` 在 `:3132-3145`；fallback 在 `:3230+`） |
| `tl.dot_scaled` 测试（FP8/FP4/scale） | `third_party/ascend/unittest/pytest_ut/test_dot_scaled_fp4_fp8.py`、`test_dot_scaled_optional_scale.py`、`test_dot_scaled_operand_types.py`、`test_dot_scaled_scales.py`、`test_dot_scaled.py` |
| 扩展接口/约束 | `docs/zh/python-api/triton.language.extra.cann.extension.rst`；`_ascend_constraints.py:953-1073`、`:2628-2666`；`build/lib.linux-x86_64-cpython-311/triton/language/extra/cann/extension/` |
| 算子开发/UB/核数/对齐 | `docs/zh/programming_guide/index.md`（248KB UB、核数查询、multi-buffer、UB overflow `:321-448`）；`vector_operator.md`；`cube_operator.md`；`cv_fusion_operator.md` |
| 编译选项/环境变量 | `docs/zh/environment_variable_and_compiler_options_reference.md:255-430` |
| FAQ（指针别名/UB 等） | `docs/zh/FAQ.md:70-95`；`docs/zh/debug_guide/ub_overflow.md`；`docs/zh/debug_guide/precision.md` |
| 精度测试方法论 | `docs/zh/developer-guide/kernel-debugging/precision.md` |

### 8.4 mojo_opset 参考（`npu_kernels_3` 分支）

| 主题 | 位置 |
|---|---|
| `gmm_swiglu_quant` NPU Triton 内核（最接近 GMM1） | `npu_kernels_3:mojo_opset/kernels/npu_a5_triton/gmm_swiglu_quant.py`（当前可在 `~/mojo_opset_x/mojo_opset/kernels/npu_a5_triton/gmm_swiglu_quant.py` 找到；或用 `git -C ~/mojo_opset show npu_kernels_3:...`） |
| 函数契约/文档 | `npu_kernels_3:mojo_opset/functions/gmm_swiglu_quant.py`；`.../kernels/torch/gmm_swiglu_quant.py` |
| 精度验证/测试 | `npu_kernels_3:tests/functions/test_gmm_swiglu_quant.py`（dual-reference、1-LSB、stride、empty/tail/limit/bitwise） |
| MoE finalize routing（最终归约模板） | `mojo_opset/kernels/npu_a5_triton/moe_finalize_routing.py` |
| Grouped GEMM / 量化 / SwiGLU | `mojo_opset/kernels/npu_a5_triton/group_gemm.py`、`quant.py`、`swiglu.py` |
| FP8 NaN/E8M0 打包注意 | `mojo_opset/kernels/npu_a5_triton/indexer_k_norm_rope_store.py`、`rope_quant_insert.py` |

---

### 附：给后续 agent 的最小行动清单

- [ ] 先决定并记录：独立 Triton 模块 vs 接入现有 `SymmBuffer` backend；确认目标机器 `shmem`/Triton-distributed-ascend/DeepEP SHMEM 版本一致。
- [ ] 写 `prepare_weights_triton`（方案 A：FP4→E4M3 精确展开 + `[E,K,N]` 转置 + uint8 scale reshape），并用 `reference.expand_fp4_to_fp8` 做 CPU 逐字节单测。
- [ ] 移植/改造 `gmm_swiglu_quant`：加 GMM1 输出 BF16 舍入、MegaMoE clamp 语义、`topk_weights_type=1` 乘权位置、GMM2 BF16 内核；先单卡/单测验证。
- [ ] 写 metadata（count matrix 交换、桶前缀、scatter_map、expert/source offsets），再写 dispatch（pack+UDMA+self copy+epoch signals）和 combine（bucket UDMA 回源+self copy+completion）+ finalize/shared/stats。
- [ ] 先用 `smoke` 配置 P=2/4 对比 `golden.py`/`CascadeReference`，逐步加 shared/clamp/type1/BF16/FP8/随机路由/重复调用；同时记录所有 64B/256B 信号槽、int64 offset、`consume_token`、`quiet_lowlevel` 检查项。
- [ ] 最后做流式 ring/credit、大配置内存校验、混合 CV/角色并发融合和性能调优；在 950 有卡环境跑完整 `tests/` 与现有 native 基线对比。
