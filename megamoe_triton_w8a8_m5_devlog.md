# MegaMoE Triton W8A8 M5 优化日志（EP4 已验证）

> 按照 `megamoe_triton_vs_ascendc_phase_diff.md` 第 11 节的优先级 **2 → 1 → 3** 继续优化。
> 代码保持单个 `_fused_megamoe_kernel` launch；第 2 → 1 → 3 项及 DSV4.1 需求均已在 EP4 上完成正确性、单 kernel profiler 与延迟基准验证。

## 1. 本轮实现（按 2 → 1 → 3 顺序）

### 1.1 第 2 项：GMM1 / Activation / GMM2 融合与 tile 流水

- **block-local GMM1→Activation 流水**：
  - `_fused_gmm1_cube` 每个 GMM1 tile 写回 `gate_up` 后调用
    `ext.sync_block_set("cube", "vector", 14, PIPE_FIX, PIPE_MTE2)`；
  - AIV0 的 `_fused_gmm1_epilogue_pipe` 按完全相同的 task 顺序
    `sync_block_wait`，对 64×128 的 GMM1 tile 拆成 32×64 子块完成 clamp/SwiGLU/
    BF16 round/MXFP8 量化，写回 `act_fp8/act_sf` 后对每个 mblock 的
    activation 计数器做 `signal_op ADD`。
- **mblock activation 计数器**：新增对称 `pipe_flags` 区域（64B slot）；
  新增 `mblock_offsets[L+1]`（metadata 中按 `ceil(expert_count/64)` 生成前缀），
  `_fused_gmm2_cube` 在执行 GMM2 tile 前等待对应 mblock 的 activation 计数达到
  `ceil(I_R/TILE_BN)`，不再使用 GMM1→Activation→GMM2 之间的全局 phase barrier。
- **按 GEMM 选择 BK**：GMM1 的 K 轴为 `H`，在目标形状下使用 `BK_G1=512`；
  GMM2 的 K 轴为 `I`，使用 `BK_G2=256`；shared GMM2 独立选择 `BK_S2`。
  这样在保持 128 列权重 MTE2 对齐的前提下减少 `dot_scaled` 调用/标量开销。
- 共享专家 epilogue 走 AIV1，与 routed AIV0/AIC 流水并行；shared GMM2 也改为
  等待 shared epilogue 的 per-mblock 计数（见 1.3），不再需要独立 Phase G barrier。

### 1.2 第 1 项：Route / Metadata / Dispatch 并行与异步化

- **metadata 后并行 scatter + 本地 metadata-ready 信号**：
  - `_fused_metadata` 只负责 count 交换和非 scatter 表（含 `mblock_offsets`），
    写完后 `quiet MTE + signal_op SET` 发布 metadata-ready epoch 信号；
  - 所有 vector worker 等待该信号后并行执行 scatter：小容量（`B_cap*K <= 256`）
    走按 bucket 的标量扫描 `_fused_metadata_scatter_bucket`，大容量继续走
    分块 `tl.cumsum` 的 `_fused_metadata_scatter`；
  - 去掉了原先 metadata 与 scatter 之间的独立 phase barrier。
- **count 广播重叠**：先向所有 peer 发起 `putmem_nbi`，再逐 peer `quiet_lowlevel`
  + `dl.notify`，避免 P-1 次串行等待。
- **pack 向量 tile 加宽**：`_fused_dispatch_pack` 列块从 256 提高到 1024，
  在同样的 `B*K` 行数下把 pack task 数量从 ~120 降到 ~30，减少 task/scalar 开销。
- 保持 dispatch send 按 peer 分布在 `pid<P` 的 vector subcore 上并发，Cube 侧
  shared GMM1 与其重叠。

### 1.3 第 3 项：Combine 流式化

- **GMM2 tile 完成发布**：
  - `_fused_gmm2_cube` 每个 tile 写回 `gmm2_out` 后向 AIV0 发 block-local
    event 13；
  - AIV0 在 activation 循环之后执行 `_fused_gmm2_serialize`，按相同 task 顺序
    `sync_block_wait`，`quiet MTE` 后对 g2 mblock 计数器 `signal_op ADD`。
- **AIV1 按源 rank / mblock 流式回传**：
  - `_fused_combine_send` 改为在 subcore1 上按 `src in range(pid,P,GRID)` 等待
    g2 mblock 计数达到 `ceil(H/TILE_BN)`；
  - 对每个 `(src, local_expert)` 只等待其行所属的 mblock，mblock 就绪后立即
    `putmem_nbi` 发送对应行区间（self 走本地 vector copy），全部发送后
    `quiet + dl.notify`；
  - 使用现有 `dl.wait(..., acquire)` + `consume_token` 链路等待 g2 计数，
    以覆盖 AIV 子核对 `gmm2_out` 的读取顺序。
- **shared 流式化**：
  - `_fused_shared_epilogue` 在 AIV0 上完成 routed GMM2 计数后执行，每个
    tile 完成后对 shared mblock 计数 `signal_op ADD`（AIV0 侧 ADD 路径有效）；
  - `_fused_shared_gmm2_cube` 在 Cube 上按 shared mblock 等待该计数达到
    `ceil(I_S/64)`，与 routed GMM2 在 Cube 内顺序执行，并和 AIV1 的 combine
    流式重叠；
  - 删除原 Phase G 的 combine/shared-GMM2 全局 barrier；仅保留 Phase D 后
    一个全局 barrier 5，然后进入 finalize；
  - `TritonSymmBuffer` 的 shared 计数槽按最大支持 `S=8` 预留，使 `S=0`
    几何构造的 buffer 也可复用给 `S>0` 的 plan，避免 shared 计数槽与
    metadata 槽重叠/越界。

## 2. 饱和前已测结果（EP4，`test_megamoe_triton_m4_bench.py`）

环境：`ASCEND_RT_VISIBLE_DEVICES=1,2,3,4`，`target` 形状
`H=5120, I=2304, K=6, B_cap=16, P=4, L=2`，`iters=20`。

| 阶段 | `s1_fp8_b16_clamp10` | `s0_fp8_b16` |
|---|---:|---:|
| M4 基线复测 | 0.248 ms | 0.223 ms |
| 第 2 项（block-local GMM1/Act/GMM2 + BK 拆分） | 0.240 ms | 0.220 ms |
| 第 1 项（并行 scatter + count 广播 + BH1024 pack） | 0.191 ms | 0.170 ms |

（第 1 项中的 `HAS_SHARED`/self-dispatch 免 barrier 实验未保留，最终代码保留无条件
barrier 4 以降低未验证路径风险。以下是 M5 最终代码在 EP4 上的复测结果，
`ASCEND_RT_VISIBLE_DEVICES=0,1,3,5`，`iters=20`，event 中位数。）

| 形状/用例 | wall | event |
|---|---:|---:|
| target `s1_fp8_b16_clamp10` | 0.199 ms | 0.191 ms |
| target `s0_fp8_b16` | 0.174 ms | 0.166 ms |
| smoke `s0_fp8_b96` | 0.121 ms | 0.112 ms |
| smoke `s1_fp8_b96_clamp10_is256` | 0.124 ms | 0.117 ms |
| smoke `s1_fp8_b17_type1_is128` | 0.107 ms | 0.097 ms |
| smoke `s1_fp8_b1` | 0.094 ms | 0.086 ms |

## 3. 阶段定位（饱和前 profiler 消融摘录）

在 `target s0_fp8_b16` 上按 Phase 逐步截断 profile（rank0，空 kernel ~3us）：

| Phase 前缀 | kernel duration 约 |
|---|---:|
| 空 kernel | 3 us |
| metadata 交换 + 表 | 53 us（优化前） |
| + pack / zero counters | 70 us |
| + dispatch send | 85 us |
| + routed GMM1/Activation/GMM2 | 195 us |
| + combine / shared GMM2 | 214 us |
| + finalize | 220 us |

优化后第 1 项在 metadata/scatter/pack 侧已带来约 40–50 us 的设备时间下降；后续恢复卡资源后应重新做同口径 profiler 确认第 3 项流式 combine 的增量收益。

## 4. 最终验证状态

- `python -m py_compile` / `ruff check`：通过。
- CPU 契约测试：`19 passed`（含 DSV4.1 配置、目标容量、`routed_scaling_factor`、
  混合 FP4/FP8 provider 与 `pipe_flags` 容量核对）。
- M2.5 fused 回归：全部 9 例 PASS（覆盖 S=0/1/2、BF16、type1、tail `I_s`、B=0），
  profiler gate 仅 1 个 `_fused_megamoe_kernel`。
- M2 调试链路回归：metadata/dispatch/combine/pipeline 全部 PASS。
- M3 目标形状：`ep32_bs96`（H=5120 I=2304 clamp10）与 `deepseek_v4_pro` 全部 PASS。
- M4 回归：并行 scatter、W4A8 provider、DSV4.1 混合 routed-FP4/shared-FP8、
  折权/外部 `routed_scaling_factor=1.5` 与 BF16 输入共 6 例 PASS。
- 单卡 NPU 测试：`13 passed`（含 finalize routed-only 缩放与 shared 不缩放验证）。
- `test_megamoe_triton_m4_bench.py`：target 与 smoke 基准均退出 0（见第 2 节）。

## 5. S1 卡死根因记录

- `TritonSymmBuffer` 早期按构造时的 `cfg.S` 计算 shared mblock 计数槽数量；
  M2.5/M3/M4/bench 使用 `S=0` 的 buffer 跑 `S>0` 用例时，shared 计数槽数量为 0，
  shared 计数落到 metadata 槽上。现按最大支持 `S=8` 固定预留。
- 探针确认 AIV subcore1 上的 `signal_op ADD` 不产生计数更新，因此 shared epilogue
  改由 AIV0 在 routed GMM2 计数发布后执行 `signal_op ADD`，Cube shared GMM2 等待
  该计数；S=1/2 全部用例现已通过。

## 6. DSV4.1 需求接入（代码、CPU 与 EP4 NPU 验证已完成）

按 `dsv41_megamoe_requirements.md` 补齐以下内容：

- **`activation_clamp` 配置修正**：`configs/deepseek_v4_1.json` 显式加入 `"activation_clamp": 10`，避免 DSV4.1 Golden/benchmark 默认落入无 clamp。
- **`routed_scaling_factor`（只缩放 routed）**：
  - `TritonPlanConfig` 新增 `routed_scaling_factor=1.0`（有限非负 FP32）与 `normalize_routed_scaling_factor`；
  - fused `_fused_megamoe_kernel/_fused_finalize` 以及模块化 `_finalize_kernel/FinalizeModule` 在 routed 求和后、shared 累加前应用缩放；`SCALE_ROUTED` constexpr 在因子为 1.0 时跳过乘法，不增加默认路径开销；
  - `FusedMegaMoEPlan` 支持构造和 `forward` 覆盖；支持两种等价放置：调用方把 1.5 折进 `topk_weights`（因子保持 1.0），或由 finalize 只对 routed 乘 1.5、shared 不缩放。
- **routed/shared 混合权重格式**：
  - `prepare_weights_triton` 新增 `routed_format`/`shared_format` 独立覆盖，`PreparedWeights` 记录 `routed_format`/`shared_format`/`is_mixed`；
  - 支持 DSV4.1 官方组合：routed `fp4_expanded_fp8`（离线 E2M1→E4M3 展开）+ shared `fp8`，两者共用现有 W8A8 GMM 内核；scale 仍按 raw E8M0 字节 N-major `[E,N,K/32]`。
- **测试补充**：
  - CPU 契约：`deepseek_v4_1.json` 内容、EP32 L12 / EP16 L24 / DSpark E128 K3 目标容量、`routed_scaling_factor` 校验、混合 FP4/FP8 provider 字节布局、H=5120/I=2304 下 `H/32=160`/`I/32=72` scale 形状；`test_megamoe_triton_cpu.py` 现为 **19 passed**；
  - NPU 已验证：`test_megamoe_triton_npu.py` finalize routed-only 缩放用例通过；`test_megamoe_triton_m4.py` 混合权重、折权/外部缩放两种放置及 BF16 输入用例全部通过。
- NPU 设备状态：使用空闲卡 `ASCEND_RT_VISIBLE_DEVICES=0,1,3,5` 串行运行，未运行其他非空闲卡任务。
