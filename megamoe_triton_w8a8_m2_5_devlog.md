# MegaMoE Triton W8A8 M2.5 开发日志与踩坑记录（2026-12-21）

> 对应实施计划：`megamoe_triton_w8a8_plan.md` M2.5 阶段。
> 目标：把已验证的 M2 模块逻辑收敛为**单次 forward 只发射一个混合 CV Triton kernel**。
> 当前实现文件：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/modules/fused.py`
> 测试文件：`experiments/megamoe/tests/test_megamoe_triton_fused.py`

---

## 1. 本阶段完成内容

| 项 | 内容 |
|---|---|
| 单融合 kernel | 新增 `_fused_megamoe_kernel`，一次 launch 覆盖：BF16 input quant（可选）、metadata/count exchange、dispatch pack + UDMA/MTE、routed GMM1、SwiGLU + BF16 + MXFP8 quant、routed GMM2、shared GMM1/SwiGLU/quant/GMM2、combine、finalize/unpermute、stats |
| 入口 | 新增 `FusedMegaMoEPlan` / `FusedMegaMoE`；`TritonMegaMoEPlan(..., buffer=..., single_kernel=True)` 也走单融合 kernel；原 M2 多 kernel 调试 pipeline 保留为默认兼容路径 |
| 同步 | 单 kernel 内使用 `ext.sync_block_all("all", event_id)` 做 per-rank 阶段屏障（共 12 个事件，0..11）；`ext.scope(core_mode="cube"/"vector")` 显式切分 AIC/AIV；跨 rank 仍用 64B epoch 信号 + UDMA `putmem_nbi`/`quiet_lowlevel` + `dl.notify`/`dl.wait`/`consume_token` |
| Host 热路径 | `forward` 内无 `.item()`/`.cpu()`/torch 计算/同步读回；仅做 host shape/dtype/device 校验、`torch.empty` 输出分配（若未传 `out`）、epoch+1 和单次 kernel launch |
| 数值/协议 | 支持 S=0/1/2、独立 `I_s`（含 `%64 !=0` 的 `I_s=96` 尾块）、BF16/FP8 输入、clamp None/0/10、type0/type1、空 batch、skewed/local/remote 路由、重复调用 bitwise 一致、stats 累加；shared 不计入 stats |
| 单 kernel 门禁 | `torch_npu.profiler` 的 `kernel_details*.csv` 统计：EP4 每个 rank 单次 forward 只有 1 行 kernel，名字为 `_fused_megamoe_kernel` |

### 1.1 单 kernel 内部阶段（顺序阶段 + 全核 barrier）

```text
[Vector] phase 0: optional BF16 -> MXFP8 input_quant
barrier 0
[Vector] phase 1: metadata (pid0/sub0: histogram + UDMA count exchange + tables)
barrier 1
[Vector] phase 2: dispatch pack (bucket order)
barrier 2
[Vector] phase 3: dispatch send (UDMA remote / MTE self + notify)
barrier 3
[Cube]   phase 4: wait dispatch signals + consume_tokens(recv_x/recv_sf)
                  routed GMM1 gate/up -> gate_up BF16 workspace
barrier 4
[Vector] phase 5: SwiGLU + clamp + optional type1 route_w + BF16 + MXFP8 quant -> act_fp8/sf
barrier 5
[Cube]   phase 6: routed GMM2 -> gmm2_out BF16
barrier 6
[Cube]   phase 7: shared dense GMM1 gate/up -> shared_gate_up BF16
barrier 7
[Vector] phase 8: shared SwiGLU + BF16 + MXFP8 quant -> shared_act_fp8/sf
barrier 8
[Cube]   phase 9: shared dense GMM2 -> shared_out BF16
barrier 9
[Vector] phase 10: combine send (UDMA remote / MTE self + notify)
barrier 10
[Vector] phase 11: each program dl.wait combine peer flags + consume returned,
                   FP32 accumulate returned*(type0 weight) + shared_out,
                   BF16 output y; pid0/sub0 updates cumulative_stats
barrier 11
```

> 说明：为先用单 kernel 打通正确性，当前内部阶段顺序执行并通过本地 GM workspace 交接（gate/up、act、gmm2_out、shared 中间值），没有做 Cube/Vector 阶段重叠、ring/credit 或 metadata 并行化；这些留给后续性能优化。

---

## 2. M2.5 新踩坑

### 2.1 混合 CV kernel 的全局屏障必须配合显式 scope/关闭自动注入同步

- 只写一个含 `tl.dot` 和向量/通信代码的 kernel，并在默认选项下随手插 `sync_block_all("all", id)`，实测会出现间歇性读到旧值（例如部分 program 读到的 dot 输出为 0），尤其多个 AIV subcore/自动注入 block sync 混在一起时。
- 本阶段验证可用的结构：
  - kernel 用 `grid=(num_aicore,)`（本机 32）；
  - 计算/搬运用 `with ext.scope(core_mode="cube"):` / `with ext.scope(core_mode="vector"):` 显式区分角色；
  - 编译选项使用：

```python
enable_mixed_cv=True,
compile_mode="simd",
disable_auto_inject_block_sync=True,
```

  - 每个阶段之间用顶层（scope 外）`ext.sync_block_all("all", event_id)`；每次 barrier 必须由所有 program 的所有 Cube/Vector subcore 无条件到达；
  - 每个 AIV 角色子阶段在 `if ext.sub_vec_id() == 0:` 内执行实际工作，避免两个 Vector subcore 重复 UDMA/notify/写同一位置；`sync_block_all` 留在该 guard 外面。
- `sync_block_all` 的 event_id 范围 [0,15]，本 kernel 用了 12 个（0..11），不要与自动注入的同步 ID 混用；关闭自动注入后全部手动控制。

### 2.2 `@triton.jit` helper 内不能访问非 constexpr 的 Python 全局变量

- 报错：

```text
NameError("Cannot access global variable SIGNAL_STRIDE from within @jit'ed function...")
```

- 解决：把常量作为 `tl.constexpr` 参数传给 helper，或在 kernel 内写局部 `STRIDE: tl.constexpr = 16`、`MAX_X: tl.constexpr = 256 * 1024 * 1024`，不要直接引用 module 级 `SIGNAL_STRIDE`/`UDMA_MAX_BYTES`。
- 这一限制在把模块逻辑拆成多个 `@triton.jit` helper 内联到融合 kernel 时很容易触发。

### 2.3 `tl.dot_scaled` 带 K 轴 mask 的尾块会算错；`BLOCK_K=32` 会产生 NaN

- M2.5 为支持 `I_s=96`（`%32==0` 但非 64 倍数）在 shared GMM2 的最后一组 K tile 上用了 `mask = (k_ofs+offs_k) < I_S` 并对 scale 的 `kb < i_blocks` 做 mask，结果输出 `rel_rmse ~0.45`（错误很大但仍有限）。
- 最小探针（K=96, 两个 BK=64 tile，所有输入随机 FP8）：
  - 直接 mask K 轴：`rel_rmse ~0.64`；
  - 只 mask weight 的 K 轴、activation 补零：仍 `rel_rmse ~0.47`；
  - **把 activation 和 weight 都按 K 补齐到 128、尾块数据/scale 补 0、不做任何 K mask：`rel_rmse = 0.0`（逐元素精确）**。
- 另外单独测试 `BLOCK_K=32`（scale tile `[M,1]`）时 `dot_scaled` 输出 NaN；不要使用 `BLOCK_K=32`，最小安全 tile 用 64。
- 当前处理：
  - routed 的 H/I 本来 64/128 对齐，`BLOCK_K=64` 无尾块；
  - shared GMM2 当 `I_s % 64 != 0` 时，在 `FusedMegaMoEPlan.__init__`（prepare 阶段，不在 forward 热路径）把 `shared_w2_data/shared_w2_scale` 补零到 `I_S_PAD = ceil(I_s/64)*64`；
  - kernel 内 shared epilogue 把 `shared_act_fp8/sf` 也按 `I_S_PAD` 补零写出（无效列先置 0 再量化，scale 写 0 字节），shared GMM2 不再做 K mask；
  - 实测 `I_s=96` 用例 `rel_rmse=0.000039` 通过。
- 注意：未来接入动态权重更新时，这个 padding 副本需要在权重更新路径同步刷新。

### 2.4 跨 rank 数据的 acquire 必须覆盖真正读取它的 core

- dispatch 的 `recv_x/recv_sf` 在 GMM1 Cube phase 读取，所以在 Cube scope 内每个 program 都 `dl.wait` 所有 peer 的 dispatch slot，并将 token chain attach 到 `recv_x`（cast 成 uint8 做 `consume_token` 后再 cast 回 fp8e4nv）和 `recv_sf`；
- type1 的 `recv_w` 在后续 Vector epilogue 读取，所以 Vector epilogue 里再 `dl.wait` + `consume_token(recv_w)`；
- combine 后 `returned` 由 finalize 的每个 Vector program 读取，因此每个 finalize program 各自 wait combine peer flags 并 `consume_token(returned)`；wait 不清除 slot，多 program 等待同一 slot 是可行的；
- self 的本地 MTE copy / 本地 cube/vector GM 交接靠前后 `sync_block_all` 保证可见性。

### 2.5 单 kernel launch 统计方法（torch_npu profiler）

- 用 `torch_npu.profiler.profile(activities=[CPU, NPU], ExportType.Text, data_simplification=False)` 对**已 warmup、构造好 plan 的单次 forward** 采样，导出目录下 `kernel_details*.csv` 逐行统计即可；
- EP4 四个 rank 实测均只有 1 行，name 列为 `_fused_megamoe_kernel _fused_megamoe_kernel`（Name/Kernel Name 拼接），非法额外 kernel 会直接让测试失败；
- 注意 profiler 必须在 `forward` 前完成 plan 构造；`FusedMegaMoEPlan.__init__` 中的 weight padding 是一次性 prepare（仅在 `I_s%64 !=0` 时触发），不属于 forward launch。
- 测试脚本默认只在第一个用例的第二次 forward 上开 profiler，可用 `TRITON_FUSED_PROFILE=0` 关闭；其余用例循环覆盖精度/golden/重复调用/stats。

### 2.6 本机 SHMEM init 仍会受其他任务/卡占用影响

- 本阶段多次遇到 `initialize shmem failed, ret: -3`，尤其在卡刚被其他进程（`atk`、临时 python 任务）占用或并行跑过多个分布式作业后；表现为某 rank `aclshmem_init` 失败或极少数卡正常/多数失败。
- 最终成功运行使用升序空闲集合 `ASCEND_RT_VISIBLE_DEVICES=3,5,6,7`（2/4 卡被 `vLLM-Omni` 长期占用，0/1 曾出现间歇 contention），且每次换新的 `ASH_MASTER_PORT`、单个分布式作业串行运行。
- 复现时先 `npu-smi info` 确认 4 张实际空闲卡并按升序传入。最新一次复测时机器 8 张卡均被外部 `VLLM::Worker_DP` 占用，因此本轮不再追加实机复跑；上述 EP4 结果均来自有效运行记录。

### 2.7 补充：plan/设计 agent 记录的编译器/布局坑对照

> 参考仓：`/home/shenzhaofeng/mojo_opset`（重点参考了
> `mojo_opset/kernels/npu_a5_triton/gmm_swiglu_quant.py` 及对应 tests）。

| 注意事项 | 当前 M2.5 实现/状态 |
|---|---|
| scale 必须 **N-major `[N, K/32]`**，禁止 forward 内 transpose/gather | `prepare_weights_triton` 已输出 `[E,N,K/32]` uint8 N-major；fused kernel 的 `ws_tile` 直接按 `[BN, BK/32]` 加载，forward 内无 transpose/gather；CPU 测试已逐字节校验 |
| `BLOCK_N/BLOCK_K` 必须 2 的幂，`BM` 也建议 2 的幂（否则 UB overflow/AIC fault） | fused 固定 tile 全部为 2 的幂：routed `BM=BN=BK=64`；shared GMM1 `32/64/64`；shared GMM2 `32/64/64`；epilogue/pack 等也是 2 的幂；M1 `stage_tiles` 同样遵守 |
| `K % 32 == 0`，避免 K 轴/动态 3D mask 导致 AIV 逐元素退化 | routed 的 H/I 精确整除 64，无 K mask；shared GMM1 K=H 整除 64；shared GMM2 `I_s%64!=0` 时改为 **K 轴零 padding 到 64 倍数**（见 §2.3，实测带 K mask 的 `dot_scaled` 会算错）；dot 路径不使用动态 3D mask，只保留 M/N 行/列 mask |
| `compile_hint(x_tile, "dot_pad_only_k")` 实测 1.04–1.25× 收益 | 参考仓 `gmm_swiglu_quant.py:154` 已使用；本轮 M2.5 是单 kernel 正确性门禁，**尚未在本仓 fused kernel 启用**，列为 M3/性能阶段 A/B 候选（当前 4 处 `dot_scaled` 的 `x_tile/a_tile` 位置已明确） |
| MegaMoE 与 mojo gmm_swiglu 的数值/clamp 差异显式处理：GMM1/GMM2 输出 BF16 舍入；`None→FLT_MAX` 而 `0` 是合法 clamp；type1 乘权在量化前 | fused 中已有 gate/up 先 BF16 舍入再 clamp/SwiGLU、GMM2 BF16 输出；clamp 统一用 `normalize_clamp`（`None` 映射 `FLT_MAX`，不采用 mojo 的 `swiglu_limit=0` 禁用语义），保证 `activation_clamp=0.0` 走 clamp 分支；type1 route weight 在 SwiGLU 后、BF16 舍入/MXFP8 quant 前乘；type0 权在 finalize FP32 阶段乘；shared 不乘路由权、不计入 stats |

**mojo 仓参考价值**：其 grouped GMM1 的 group_list 走查、N-major scale 加载、双 `tl.dot_scaled` + SwiGLU/MX quant epilogue 写法与我们的 M1/M2.5 实现一致；但不要直接复用其 `swiglu_limit=0` 语义或旧的 `rows==0` shape 分支。本仓已独立修复并测试了这些问题。

---

## 3. 测试结果

### 3.1 EP4 单融合 kernel（`test_megamoe_triton_fused.py`）

运行命令：

```bash
ASCEND_RT_VISIBLE_DEVICES=3,5,6,7 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=29720 \
PYTHONPATH=/home/shenzhaofeng/DeepEP:/home/shenzhaofeng/DeepEP/experiments/megamoe/python \
torchrun --standalone --nproc_per_node=4 \
  experiments/megamoe/tests/test_megamoe_triton_fused.py
```

结果：

```text
[M2.5] world=4 local_experts=2 heap=10485760 dev=npu:0
[M2.5 profile rank 0..3] kernels=1 names=['_fused_megamoe_kernel _fused_megamoe_kernel']
[M2.5 fused s0_bf16_b17] rank0 rel_rmse=0.006845 PASS
[M2.5 fused s1_fp8_b1_clamp0] rank0 rel_rmse=0.000000 PASS
[M2.5 fused s2_fp8_b96_clamp10_is384] rank0 rel_rmse=0.007078 PASS
[M2.5 fused s1_fp8_b5_type1_is128] rank0 rel_rmse=0.005429 PASS
[M2.5 fused s0_fp8_b0_empty] rank0 rel_rmse=0.000000 PASS
[M2.5 fused s1_skewed_b17] rank0 rel_rmse=0.008081 PASS
[M2.5 fused s1_local_b5] rank0 rel_rmse=0.006227 PASS
[M2.5 fused s2_remote_b5] rank0 rel_rmse=0.007467 PASS
[M2.5 fused s1_fp8_b5_is96_tail] rank0 rel_rmse=0.000039 PASS
[M2.5 fused] PASS
[M2.5] ALL PASS world=4
```

覆盖点：
- S=0/1/2，独立 `I_s=96/128/256/384`（含 K 尾块 padding 路径）；
- BF16 输入与 FP8 输入，clamp None/0/10，type0/type1；
- B=0/1/5/17/96；
- random / skewed / local-only / remote-only 路由（空桶、self-only、UDMA-only）；
- 每次 forward 后三项 stage signal peer slot == epoch、self slot == 0；
- 重复 forward 输出 bitwise 一致；
- `cumulative_stats` 精确等于本地专家接收计数（shared 不计入）；
- EP4 四 rank profiler kernel 事件数均 == 1。

### 3.2 回归结果

- CPU 单测：`13 passed`
- M1 单卡 NPU 单测：`11 passed`
- M2 多 kernel 调试 pipeline/模块回归：`[M2] ALL PASS world=4 stage=all`（metadata/dispatch/combine/pipeline 全部 PASS）
- `ruff check`：通过

---

## 4. 已知限制与下一步（M3 前）

1. **EP8 未实机跑**：当前机器 2/4 卡被 `vLLM-Omni` 占用，最多只有 6 张空闲卡（0/1/3/5/6/7 且间歇有其他作业），无法凑齐 8 卡；EP4 已通过。后续有空闲 EP8 环境可直接用同命令 `torchrun --nproc_per_node=8 experiments/megamoe/tests/test_megamoe_triton_fused.py`。
2. **单 kernel 当前是顺序阶段 + 本地 GM workspace**：还没有 Cube/Vector 阶段重叠、Dispatch-GMM/GMM-Combine 流水、ring/credit、多 QP；这是正确性门禁版本，不是性能版本。
3. **metadata 仍是 pid0/sub0 串行**：覆盖 smoke 正确性；大 L/EP32 需并行化并保证设备侧不依赖 host `.item()`/`.cpu()`（当前 fused forward 已无这些同步读取）。
4. **shared GMM2 尾块 padding**：`I_s%64 !=0` 时在 plan init 一次性拷贝 padding 权重；动态权重更新场景需同步刷新，或后续让 `prepare_weights` 提供 padded shared provider。
5. **EP16/32（M3）**：需在单融合 kernel 基础上跑 `ep32_bs96` 派生 W8A8+S=1 和 `deepseek_v4_pro` 配置，检查容量/HBM、编译变体、性能与单 kernel 门禁；当前尚未开始。
