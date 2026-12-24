# MegaMoE Triton 阶段打点报告

## 1. 实现概述

- 打点方式：仿照参考 Triton MegaMoE 的 `_sys_cnt_tick`（`MOV $0, SYS_CNT;`），在单个融合 kernel 内把 NPU `SYS_CNT` 写入 GM 时间戳表。
- 引擎布局：每个逻辑核记录 3 行（`AIC`、`AIV0`、`AIV1`），行步长 512B（64 个 int64 slot，仅前 40 个 slot 使用）。
- 打点位置：参考 AscendC MegaMoE URMA Timer 的 phase/event 位置，覆盖 input quant、histogram、route exchange/tables/scatter/pack、dispatch、shared/routed GMM1、shared/routed activation、routed/shared GMM2、combine、wait combine/finalize、local sync。
- API：`FusedMegaMoEPlan.allocate_timer()` 分配零初始化时间戳表，`forward(..., timer=timer)` 开启诊断打点；默认 TIMING 关闭。
- 离线解析：`deep_ep_experimental.megamoe_triton.timing.decode_timing()` / `summarize_timing()`。
- Benchmark：`--timer` 在原 NPU Event 计时之外增加 SYS_CNT 诊断调用，并输出 `phase_summary.json`、`rank_{r}_phase.json`、`rank_{r}_phase_ticks.bin`。

## 2. 验证结果汇总

| 验证项 | 结果 |
|---|---|
| CPU 单元测试 (`test_megamoe_triton_cpu.py`) | 20 passed |
| EP4 融合正确性 (`test_megamoe_triton_fused.py`) | 9/9 ALL PASS |
| EP4 单 kernel profiler 门禁 | 每个 rank 仅 1 个 `_fused_megamoe_kernel` event |
| Smoke EP4 BS=17 profiler E2E | 80.849 us |
| DSV4.1 EP4 BS=4096 profiler E2E mean | 90979.670 us (90.980 ms) |
| DSV4.1 EP4 BS=4096 profiler median | 90770.533 us |
| DSV4.1 EP4 BS=4096 profiler range | 90699.608–91842.986 us |
| DSV4.1 EP4 BS=4096 rank-max mean | 91243.277 us |
| DSV4.1 EP4 BS=4096 NPU Event mean (ranks) | 91148.044–91212.449 us |

## 3. DSV4.1 EP4 BS=4096 SYS_CNT 阶段汇总

各 rank 的 SYS_CNT envelope 与引擎 span：

| rank | envelope (us) | AIC max span (us) | AIV0 max span (us) | AIV1 max span (us) |
|---:|---:|---:|---:|---:|
| 0 | 90267.38 | 90264.88 | 90266.20 | 90265.94 |
| 1 | 90788.62 | 90786.56 | 90788.25 | 90788.35 |
| 2 | 90272.43 | 90270.16 | 90271.14 | 90271.15 |
| 3 | 90567.46 | 90565.21 | 90566.11 | 90566.24 |

rank 0 各引擎 interval 最大值（us，仅列出非空阶段）：

### AIC

| 阶段 | max (us) | mean (us) | count |
|---|---:|---:|---:|
| shared_gmm1 | 79655.03 | 78830.97 | 32 |
| routed_gmm1 | 5796.20 | 5632.19 | 32 |
| routed_gmm2 | 3177.95 | 3165.07 | 32 |
| local_sync | 1279.48 | 1276.37 | 32 |
| wait_dispatch | 953.29 | 793.16 | 32 |
| shared_gmm2 | 683.24 | 677.96 | 32 |

### AIV0

| 阶段 | max (us) | mean (us) | count |
|---|---:|---:|---:|
| scatter | 77517.12 | 76048.23 | 32 |
| routed_activation | 5801.82 | 5637.93 | 32 |
| pack | 4052.54 | 1422.29 | 32 |
| shared_activation | 1936.16 | 1034.55 | 32 |
| finalize | 1271.16 | 1266.21 | 32 |
| wait_combine | 685.00 | 681.48 | 32 |
| histogram | 679.73 | 678.57 | 32 |
| route_exchange | 331.00 | 330.11 | 32 |
| route_tables | 39.57 | 3.31 | 32 |
| local_sync | 12.36 | 8.52 | 32 |
| histogram_sync | 3.26 | 1.75 | 32 |

### AIV1

| 阶段 | max (us) | mean (us) | count |
|---|---:|---:|---:|
| scatter | 77578.58 | 76151.60 | 32 |
| routed_activation | 5801.98 | 5637.89 | 32 |
| finalize | 5113.32 | 4693.02 | 32 |
| wait_combine | 4527.49 | 4108.99 | 32 |
| pack | 3829.51 | 1331.92 | 32 |
| combine | 3223.90 | 402.66 | 32 |
| dispatch | 1067.84 | 104.26 | 32 |
| shared_activation | 1044.54 | 916.97 | 32 |
| histogram | 679.02 | 678.57 | 32 |
| route_exchange | 330.96 | 330.11 | 32 |
| route_tables | 45.73 | 3.62 | 32 |
| local_sync | 12.12 | 9.42 | 32 |
| histogram_sync | 2.97 | 1.69 | 32 |

## 4. 关键结论

- 打点开启路径（TIMING=True）与正常路径单独编译；正常 profiler 路径保持单 kernel，且 DSV4.1 E2E 与改动前基线（91.229 ms）一致。
- DSV4.1 BS=4096 下，SYS_CNT envelope（约 90.27–90.57 ms）与 profiler E2E（90.980 ms）一致，验证 `SYS_CNT` 按 1 GHz（1000 ticks/us）解释符合现有 MegaMoE timer 协议。
- 阶段分布中最显著的是 `scatter`（约 73–75 ms）；`shared_gmm1` 的 ~79 ms 区间包含 Cube 等待 AIV 消费 UB 的阻塞时间，不应视为纯计算时间。
- 其余主要阶段：`pack` ~4 ms、`routed_activation` ~5–6 ms、`routed_gmm2` ~3.2 ms、`finalize`/`combine` ~3–5 ms。

## 5. 相关文件与产物

- 实现：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/modules/fused.py`
- 时间戳定义与解析：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/timing.py`
- Benchmark：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/benchmark.py`
- 测试：`experiments/megamoe/tests/test_megamoe_triton_cpu.py`
- DSV4.1 输出目录：`/tmp/opencode/dsv41_ep4_bs4096_timing`
