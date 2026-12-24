# MegaMoE Triton 阶段打点报告（M8 重构优化后）

## 1. 实现概述

- 打点方式：仿照参考 Triton MegaMoE 的 `_sys_cnt_tick`（`MOV $0, SYS_CNT;`），在单个融合 kernel 内把 NPU `SYS_CNT` 写入 GM 时间戳表。
- 引擎布局：每个逻辑核记录 3 行（`AIC`、`AIV0`、`AIV1`），行步长 512B（64 个 int64 slot，仅前 40 个 slot 使用）。
- 打点位置：参考 AscendC MegaMoE URMA Timer 的 phase/event 位置，覆盖 input quant、histogram、route exchange/tables/scatter/pack、dispatch、shared/routed GMM1、shared/routed activation、routed/shared GMM2、combine、wait combine/finalize、local sync。
- API：`FusedMegaMoEPlan.allocate_timer()` 分配零初始化时间戳表，`forward(..., timer=timer)` 开启诊断打点；默认 TIMING 关闭。
- 离线解析：`deep_ep_experimental.megamoe_triton.timing.decode_timing()` / `summarize_timing()`。
- Benchmark：`--timer` 在原 NPU Event 计时之外增加 SYS_CNT 诊断调用，并输出 `phase_summary.json`、`rank_{r}_phase.json`、`rank_{r}_phase_ticks.bin`。
- 本轮被测代码：M8 重构优化后的 `experiments/megamoe/python/deep_ep_experimental/megamoe_triton/modules/fused.py`。
- 配置：`deepseek_v4_1`，EP4，BS=4096，FP8 输入，`--mode perf --timer`；4 个 rank 均开启 timer，10 轮采样，取后 5 轮（`tail_half_ceil`）。

## 2. 验证结果汇总

| 验证项 | 结果 |
|---|---|
| CPU 单元测试 (`test_megamoe_triton_cpu.py`) | 20 passed |
| EP4 融合正确性 (`test_megamoe_triton_fused.py`) | 9/9 ALL PASS |
| EP4 单 kernel profiler 门禁 | 每个 rank 仅 1 个 `_fused_megamoe_kernel` event |
| EP4 M4 回归 (`test_megamoe_triton_m4.py`) | 6/6 ALL PASS |
| DSV4.1 EP4 BS=16 对 CPU Golden（完整配置） | v2 rel_rmse 0.0104–0.0115（旧版 `tl.cumsum` scatter 路径 rel_rmse 0.57–0.70） |
| DSV4.1 EP4 BS=4096 profiler E2E mean | 14178.166 us (14.178 ms) |
| DSV4.1 EP4 BS=4096 profiler median | 14180.072 us |
| DSV4.1 EP4 BS=4096 profiler range | 14155.830–14201.675 us |
| DSV4.1 EP4 BS=4096 rank-max mean | 14221.109 us |
| DSV4.1 EP4 BS=4096 NPU Event mean (ranks) | 14185.150–14204.604 us |

## 3. DSV4.1 EP4 BS=4096 SYS_CNT 阶段汇总

各 rank 的 SYS_CNT envelope 与引擎 span：

| rank | envelope (us) | AIC max span (us) | AIV0 max span (us) | AIV1 max span (us) |
|---:|---:|---:|---:|---:|
| 0 | 14122.678 | 14120.673 | 14121.281 | 14121.210 |
| 1 | 14117.646 | 14115.242 | 14117.177 | 14116.388 |
| 2 | 13954.252 | 13952.336 | 13953.745 | 13953.662 |
| 3 | 14075.471 | 14073.753 | 14075.220 | 14074.520 |

rank 0 各引擎 interval 统计（us，仅列出非空阶段）：

### AIC

| 阶段 | max (us) | mean (us) | count |
|---|---:|---:|---:|
| routed_gmm1 | 4943.66 | 4875.20 | 32 |
| shared_gmm1 | 4729.91 | 4218.28 | 32 |
| routed_gmm2 | 3353.98 | 3186.51 | 32 |
| local_sync | 1228.16 | 1148.30 | 32 |
| shared_gmm2 | 707.08 | 690.50 | 32 |
| wait_dispatch | 1.56 | 0.95 | 32 |

### AIV0

| 阶段 | max (us) | mean (us) | count |
|---|---:|---:|---:|
| routed_activation | 4950.00 | 4881.01 | 32 |
| scatter | 1951.64 | 1930.02 | 32 |
| shared_activation | 1604.42 | 1096.55 | 32 |
| histogram | 679.57 | 678.75 | 32 |
| finalize | 681.56 | 666.69 | 32 |
| local_sync | 566.43 | 512.39 | 32 |
| route_exchange | 270.96 | 270.33 | 32 |
| pack | 262.53 | 245.08 | 32 |
| wait_combine | 65.42 | 55.35 | 32 |
| route_tables | 44.90 | 3.57 | 32 |
| histogram_sync | 2.52 | 1.54 | 32 |

### AIV1

| 阶段 | max (us) | mean (us) | count |
|---|---:|---:|---:|
| routed_activation | 4950.02 | 4881.09 | 32 |
| finalize | 4515.57 | 4037.61 | 32 |
| wait_combine | 3899.01 | 3421.38 | 32 |
| scatter | 1951.37 | 1930.34 | 32 |
| shared_activation | 1055.90 | 1031.52 | 32 |
| histogram | 679.24 | 678.68 | 32 |
| local_sync | 566.26 | 565.09 | 32 |
| combine | 3371.97 | 407.89 | 32 |
| route_exchange | 270.90 | 270.31 | 32 |
| pack | 262.46 | 244.89 | 32 |
| dispatch | 655.73 | 65.03 | 32 |
| route_tables | 43.41 | 3.37 | 32 |
| histogram_sync | 2.45 | 1.52 | 32 |

## 4. 与重构前基线对比

### 4.1 端到端延迟

| 指标 | 重构前基线 (`dsv41_ep4_bs4096_timing`) | M8 优化后 (`dsv41_ep4_bs4096_timing_v2`) | 变化 |
|---|---:|---:|---:|
| profiler E2E mean | 90979.670 us (90.980 ms) | 14178.166 us (14.178 ms) | -84.4%，6.42× |
| profiler median | 90770.533 us | 14180.072 us | -84.4% |
| profiler range | 90699.608–91842.986 us | 14155.830–14201.675 us | — |
| rank-max mean | 91243.277 us | 14221.109 us | -84.4% |
| NPU Event mean (ranks) | 91148.044–91212.449 us | 14185.150–14204.604 us | -84.4% |
| rank 0 SYS_CNT envelope | 90267.385 us | 14122.678 us | -84.4% |

### 4.2 rank 0 主要阶段对比（mean / max，us）

| 阶段 | 引擎 | 基线 mean / max | M8 mean / max | 主要变化 |
|---|---|---:|---:|---|
| scatter | AIV0 | 76048.23 / 77517.12 | 1930.02 / 1951.64 | -97.5%，标量 bucket scatter 替代 `tl.cumsum` |
| shared_gmm1 | AIC | 78830.97 / 79655.03 | 4218.28 / 4729.91 | -94.7%，解除对 scatter 释放 UB 的等待 |
| pack | AIV0 | 1422.29 / 4052.54 | 245.08 / 262.53 | -82.8% |
| routed_gmm1 | AIC | 5632.19 / 5796.20 | 4875.20 / 4943.66 | -13.4% |
| routed_activation | AIV0 | 5637.93 / 5801.82 | 4881.01 / 4950.00 | -13.4% |
| routed_gmm2 | AIC | 3165.07 / 3177.95 | 3186.51 / 3353.98 | 基本持平 |
| shared_gmm2 | AIC | 677.96 / 683.24 | 690.50 / 707.08 | 基本持平 |
| shared_activation | AIV0 | 1034.55 / 1936.16 | 1096.55 / 1604.42 | mean 略升，max 下降 |
| finalize | AIV0 | 1266.21 / 1271.16 | 666.69 / 681.56 | -47.3% |
| wait_dispatch | AIC | 793.16 / 953.29 | 0.95 / 1.56 | 基本消除 |
| local_sync | AIC | 1276.37 / 1279.48 | 1148.30 / 1228.16 | -10.0% |
| route_exchange | AIV0 | 330.11 / 331.00 | 270.33 / 270.96 | -18.1% |
| histogram | AIV0 | 678.57 / 679.73 | 678.75 / 679.57 | 持平 |

## 5. 关键结论

- 重构后最显著的瓶颈 `scatter` 从约 76 ms 降至约 1.93 ms，`shared_gmm1` 因不再被 scatter 阻塞，从约 78.8 ms 降至约 4.22 ms；端到端由 90.980 ms 降至 14.178 ms（6.42×）。
- 当前主要阶段已变为 `routed_gmm1` / `routed_activation`（约 4.88 ms）、`shared_gmm1`（约 4.22 ms）、`routed_gmm2`（约 3.19 ms），且各引擎 envelope 与 profiler E2E/Event 计时一致（偏差约 1% 内）。
- `TIMING=True` 诊断路径与正常 profiler 路径分别编译；正常路径仍为单 kernel `_fused_megamoe_kernel`，DSV4.1 EP4 BS=4096 的 timer 诊断调用与正式性能采样一致。

## 6. 相关文件与产物

- 实现：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/modules/fused.py`（M8）
- 时间戳定义与解析：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/timing.py`
- Benchmark：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/benchmark.py`
- 优化日志：`megamoe_triton_w8a8_m8_devlog.md`
- 基线 timing 目录：`dsv41_ep4_bs4096_timing/`
- 本轮 timing 输出目录：`dsv41_ep4_bs4096_timing_v2/`
