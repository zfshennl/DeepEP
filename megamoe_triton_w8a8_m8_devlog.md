# MegaMoE Triton W8A8 M8 优化日志（重构 + EP4 已验证）

> 本轮将融合 kernel 按 AscendC MegaMoE URMA 的 phase/actor 视角重构，保留单 kernel 启动、
> 既有 kernel ABI 与公开 `FusedMegaMoEPlan` API；DSV4.1 EP4 规格已完成正确性、单 kernel profiler
> 门禁与延迟基准验证。

## 1. 背景与目标

- 参考 `megamoe_ascendc_urma_phase_event_report.md` 的 phase/event 划分，将原先单文件内交错的
  metadata / scatter / pack / dispatch / GMM1 / activation / GMM2 / combine / finalize 逻辑按
  `P0..P10` 重新组织，提升可读性与流水关系。
- 目标配置：DSV4.1 EP4，`H=5120, I=2304, E=384, L=96, K=6, S=1, I_s=2304,
  activation_clamp=10, topk_weights_type=0, routed_scaling_factor=1.5`，
  routed `fp4_expanded_fp8` + shared `fp8` 混合权重，FP8 输入。
- 约束：单次 `_fused_megamoe_kernel` launch；profiler kernel 名包含 `fusedmegamoe`；
  不改变 `FusedMegaMoEPlan` 公开接口。

## 2. 本轮优化点

### 2.1 Phase / Actor 重构与 helper 抽取

- kernel 入口按阶段顺序组织，并在注释中标注 `P0..P10`：
  - `P0/P1` 可选 BF16→MXFP8 input quant、route histogram；
  - `P2/P3` count exchange、route tables、stable bucket scatter；
  - `P4/P5` Pack + DispatchSend；
  - `P6/P7` Shared/Routed GMM1 → BF16 fixpipe → 激活/MX 量化，routed/shared GMM2；
  - `P8/P9` SharedGmm2、CombineSend、Finalize/Reduce；
  - `P10` 本地汇合与分布式 counter 清零。
- 抽取公共 helper：`_mxfp8_quantize_rows`、`_clamped_swiglu`、`_gated_gmm1_accumulate`、
  `_fixpipe_f322bf16`、`_signal_epoch_set`、`_wait_epoch`、`_wait_counter_eq`、
  `_fused_drain_routed_ub_free`、`_fused_drain_shared_ub_free` 等。

### 2.2 Route scatter：标量 bucket-parallel stable scatter + 正确性修复

- 所有 plan 统一使用按 bucket 并行的标量稳定扫描 `_fused_route_scatter`：
  - 每个 vector worker 负责若干 bucket，按 `(dst, local_expert)` 扫描 `topk_idx`；
  - 通过 `send_counts` 跳过空 bucket，避免无效 slot 扫描；
  - 保持 slot 升序稳定顺序，不使用 atomics，也不需要 `scratch`。
- 去除大容量路径的 `tl.cumsum` scatter。实测该路径在 mixed/simd 编译下有两个问题：
  1. **性能**：DSV4.1 BS=4096 下 `scatter` 阶段约 76 ms，阻塞后续 `shared_gmm1` UB 槽释放；
  2. **正确性**：稀疏 bucket 模式（如 DSV4.1 balanced routing 的每个 bucket count=1）下，
     `tl.cumsum` 路径的 `scatter_map` 部分条目未写入（保持为 0），导致 routed 输出明显偏离
     参考结果；标量 bucket 扫描与 CPU golden 一致。
- 改进后 rank 0 `scatter` mean 从 `76048.23 us` 降至 `1930.02 us`（-97.5%）。

### 2.3 GMM1 → Activation UB 直连流水重构

- GMM1 Cube 输出改用 `F322BF16` fixpipe pre-quant 直接写入 BF16 UB，替代原先写入 FP32 UB
  再由 vector 做 BF16 round 的方式；激活端直接读取 BF16 并提升到 FP32 计算 SwiGLU / MXFP8 量化。
- UB 槽位与预算：
  - routed GMM1：双缓冲 2 个 slot，每 slot 含 gate/up 两个 `[32,128] bf16` buffer，
    共 4×8 KiB = 32 KiB；
  - shared GMM1：单 slot，含 gate/up 两个 `[16,128] bf16` buffer，共 2×4 KiB = 8 KiB；
  - 合计 40 KiB，低于 ACLSHMEM 内部 staging 起始地址（188 KiB），避免 UB 重叠风险。
- 流水调整：
  - routed Cube 在写第 3 个及以后 tile 时等待上一轮 `UB_FREE` credit，vector 端消费完 slot 后
    立即归还 credit；
  - Cube 不再在每个 GMM1 作用域末尾等待最后一个 tile 的 UB 消费，而是在终端 join 前由
    `_fused_drain_routed_ub_free` / `_fused_drain_shared_ub_free` 一次性回收剩余 credit。
- 由于 scatter 不再长期占用 AIV，`shared_gmm1` Cube 区间由基线约 `78830.97 us`
  （大部分为等待 AIV 释放 UB 的阻塞）降至 `4218.28 us`。

### 2.4 DispatchSend 按 bucket 流式发送

- `_fused_dispatch_send` 由“先等待某 destination 的所有 bucket Pack 完成再发送”改为：
  - 按 `(dst, local_expert)` 逐个等待该 bucket 的 `PACK_H_TILES` 个 ready epoch；
  - 该 bucket ready 后立即发起对应行的 UDMA `putmem_nbi_lowlevel` 发送；
  - 每个 destination 全部 bucket 发送完后再 `quiet_lowlevel + dl.notify`；
  - self destination 继续走 Pack 直写 `recv_*` + `LOCAL_DISPATCH_SLOT` 信号。
- `wait_dispatch`（AIC）由基线 mean `793.16 us` 降至 `0.95 us`；`pack`（AIV0）
  由 `1422.29 us` 降至 `245.08 us`。

### 2.5 GMM2 完成计数发布：保留 AIV0 中继（负结果记录）

- 本轮尝试过让 Cube 在每个 GMM2 tile 后直接 `quiet_lowlevel(MTE) + sh.signal_op ADD`
  发布 per-mblock / per-(s,mt) 完成计数，以取消 AIV0 serialize 中继；但在完整 mixed kernel 中
  该路径会挂起（Cube 侧直接 update 与 ACLSHMEM UB staging/MTE3 event 分配冲突，参考已知问题 1.5）。
- 最终保留已验证可靠的路径：
  - Cube 通过 block-local event（routed GMM2 `G2_EVENT=13`，shared GMM2 `SHARED_G2_EVENT=10`）
    通知配对的 AIV0；
  - AIV0 在 `_fused_routed_gmm2_serialize` / `_fused_shared_gmm2_serialize` 中
    `quiet_lowlevel(MTE) + sh.signal_op ADD` 发布计数。
- 该部分结构上仍然移除了 AIV0 上原先串行混合的 activation/GMM2 逻辑，改为 AIV0 专责中继、
  AIV1 专责 CombineSend，职责更清晰。

### 2.6 其他

- `PARALLEL_HISTOGRAM` 路径的 histogram 后同步改为 `sync_block_all("all_vector", 2)`；
  M4 中 `B_cap=512, K=6` 会启用该路径，已通过回归。
- 保留原 kernel ABI 中的 legacy `shared_gate_up`、`scratch`、`PARALLEL_SCATTER` 参数以便兼容；
  `PARALLEL_SCATTER` 仅作为 legacy constexpr 保留，scatter 统一走标量 bucket 实现。
- host 侧 `FusedMegaMoEPlan` 接口与校验逻辑保持不变。

## 3. 验证结果（EP4）

| 验证项 | 结果 |
|---|---|
| CPU 单元测试 (`test_megamoe_triton_cpu.py`) | 20 passed |
| EP4 融合正确性 (`test_megamoe_triton_fused.py`) | 9/9 ALL PASS |
| EP4 单 kernel profiler 门禁 | 每个 rank 仅 1 个 `_fused_megamoe_kernel` event |
| EP4 M4 回归 (`test_megamoe_triton_m4.py`) | 6/6 ALL PASS（含 parallel histogram/scatter、混合 FP4/FP8、BF16、type1） |
| DSV4.1 EP4 BS=16 对 CPU Golden（完整配置） | v2 `rel_rmse=0.0104–0.0115`，`max_abs=0.00049–0.00060` |
| 同配置旧 `tl.cumsum` scatter 路径对 Golden | `rel_rmse=0.57–0.70`（稀疏路由 scatter_map 缺失，确认本轮标量 scatter 修复正确性） |

说明：DSV4.1 稀疏 balanced routing（每个专家 count=1）下旧 `fused.py` 的 `scatter_map`
存在未写入条目，因此与旧实现逐 bit 对比会误判；以上结论以 CPU Golden 为准。

## 4. 性能结果（DSV4.1 EP4 BS=4096）

Benchmark 配置：`--config deepseek_v4_1 --mode perf --input fp8 --bs-values 4096 --timer`，
4 ranks 均开启 timer，10 轮采样取后 5 轮（`tail_half_ceil`）。

| 指标 | 重构前基线 | M8 重构后 | 变化 |
|---|---:|---:|---:|
| profiler E2E mean | 90979.670 us (90.980 ms) | 14178.166 us (14.178 ms) | -84.4%，6.42× |
| profiler median | 90770.533 us | 14180.072 us | -84.4% |
| profiler range | 90699.608–91842.986 us | 14155.830–14201.675 us | — |
| rank-max mean | 91243.277 us | 14221.109 us | -84.4% |
| NPU Event mean (ranks) | 91148.044–91212.449 us | 14185.150–14204.604 us | -84.4% |
| rank 0 SYS_CNT envelope | 90267.385 us | 14122.678 us | -84.4% |

rank 0 主要阶段 mean（us）：

| 阶段 | 引擎 | 基线 | M8 | 变化 |
|---|---|---:|---:|---:|
| scatter | AIV0 | 76048.23 | 1930.02 | -97.5% |
| shared_gmm1 | AIC | 78830.97 | 4218.28 | -94.7% |
| pack | AIV0 | 1422.29 | 245.08 | -82.8% |
| routed_gmm1 | AIC | 5632.19 | 4875.20 | -13.4% |
| routed_activation | AIV0 | 5637.93 | 4881.01 | -13.4% |
| routed_gmm2 | AIC | 3165.07 | 3186.51 | 基本持平 |
| shared_gmm2 | AIC | 677.96 | 690.50 | 基本持平 |
| shared_activation | AIV0 | 1034.55 | 1096.55 | 基本持平（max 降至 1604.42） |
| finalize | AIV0 | 1266.21 | 666.69 | -47.3% |
| wait_dispatch | AIC | 793.16 | 0.95 | 基本消除 |
| local_sync | AIC | 1276.37 | 1148.30 | -10.0% |
| route_exchange | AIV0 | 330.11 | 270.33 | -18.1% |
| histogram | AIV0 | 678.57 | 678.75 | 持平 |

当前主要耗时集中在 `routed_gmm1` / `routed_activation`（约 4.88 ms）、`shared_gmm1`
（约 4.22 ms）与 `routed_gmm2`（约 3.19 ms），`scatter` 与 `shared_gmm1` 的级联阻塞已消除。

## 5. 复现与产物

- 实现：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/modules/fused.py`
- 阶段打点与解析：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/timing.py`
- Benchmark：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/benchmark.py`
- 本轮 timing 数据与报告：`dsv41_ep4_bs4096_timing_v2/`
  （含 `report.md`、`bs_4096/timer/phase_summary.json`、`phase_summary` 与 profiler 原始产物）
- 基线 timing 数据：`dsv41_ep4_bs4096_timing/`
- 复现命令（在空闲 4 卡上）：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=30247 \
PYTHONPATH=/home/shenzhaofeng/DeepEP:/home/shenzhaofeng/DeepEP/experiments/megamoe/python \
torchrun --standalone --nproc_per_node=4 -m deep_ep_experimental.megamoe_triton.benchmark \
  --config deepseek_v4_1 --mode perf --input fp8 --bs-values 4096 --timer \
  --output-dir dsv41_ep4_bs4096_timing_v2
```

## 6. 已知问题与后续方向

- Cube 直接 `sh.signal_op ADD` 发布 GMM2 计数在完整 kernel 中不可用（ACLSHMEM UB staging /
  MTE3 event 冲突）；后续如需去掉 AIV0 中继，需要绕开 UB staging 的底层 RDMA/MTE 信号实现。
- 当前剩余瓶颈在 routed GMM1 / activation 与 shared GMM1；继续优化可考虑：
  - 提高 Cube/Vector 间 GMM1 activation tile 的流水深度或优化 K 方向权重加载；
  - 进一步压缩 `routed_activation` 的 MXFP8 量化/访存开销；
  - 针对 BS=4096 的负载评估按源/按 mblock 更细粒度的 combine/finalize 重叠。
