# MegaMoE Triton W8A8 M5 优化日志（开发中，NPU 验证暂停）

> 按照 `megamoe_triton_vs_ascendc_phase_diff.md` 第 11 节的优先级 **2 → 1 → 3** 继续优化。
> 代码仍保持单个 `_fused_megamoe_kernel` launch；本章节记录代码改动和饱和前已完成的 EP4 基准，新增的第 3 项（Combine 流式化）以及第 1/2 项的最后调整尚待在空闲卡上完成 NPU 正确性/回归验证。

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

### 1.3 第 3 项：Combine 流式化（代码已实现，NPU 验证待恢复）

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
  - `_fused_shared_epilogue` 每个 tile 完成后对 shared mblock 计数
    `signal_op ADD`；
  - `_fused_shared_gmm2_cube` 在 Cube 上按 shared mblock 等待该计数达到
    `ceil(I_S/64)`，与 routed GMM2 在 Cube 内顺序执行，但和 AIV1 的 combine
    流式重叠；
  - 删除原 Phase G 的 combine/shared-GMM2 全局 barrier；仅保留 Phase D 后
    一个全局 barrier 5，然后进入 finalize。

## 2. 饱和前已测结果（EP4，`test_megamoe_triton_m4_bench.py`）

环境：`ASCEND_RT_VISIBLE_DEVICES=1,2,3,4`，`target` 形状
`H=5120, I=2304, K=6, B_cap=16, P=4, L=2`，`iters=20`。

| 阶段 | `s1_fp8_b16_clamp10` | `s0_fp8_b16` |
|---|---:|---:|
| M4 基线复测 | 0.248 ms | 0.223 ms |
| 第 2 项（block-local GMM1/Act/GMM2 + BK 拆分） | 0.240 ms | 0.220 ms |
| 第 1 项（并行 scatter + count 广播 + BH1024 pack） | 0.191 ms | 0.170 ms |

（第 1 项中的 `HAS_SHARED`/self-dispatch 免 barrier 实验未保留，最终代码保留无条件
barrier 4 以降低未验证路径风险；上表 0.191/0.170 是恢复 barrier 4 之前的紧邻配置，
后续需要在空闲卡上复测最终版本。第 3 项仅完成静态检查，上述数字不包含第 3 项收益。）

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

## 4. 当前静态检查状态

- `python -m py_compile`：通过（`fused.py` / `config.py` / `buffer.py`）。
- `ruff check`：通过。
- CPU 契约测试：`15 passed`（含 `pipe_flags` / `mblock_offsets` 容量核对）。
- NPU 测试（M2.5/M3/M4 与第 3 项回归）未运行：`npu-smi info` 显示卡上已有
  `VLLM::Worker_DP` 任务占满显存/算力，等待用户通知空闲后再跑。

## 5. 恢复 NPU 后的验证清单

1. 跑 `test_megamoe_triton_fused.py` 全部 9 例（覆盖 S=0/1/2、BF16、type1、tail `I_s`、B=0）；
2. 跑 `test_megamoe_triton_m4.py`（并行 cumsum scatter 大 B_cap 路径、W4A8 provider）；
3. 跑 `test_megamoe_triton_m3.py`（目标 H/I deepseek_v4_pro 与 ep32_bs96）；
4. 跑 `test_megamoe_triton_m4_bench.py`（target `s1/s0`）并复测 smoke；
5. 若第 3 项 `dl.wait`/共享计数器或 shared epilogue AIV1 信号路径有偏差，优先检查
   block-local event 13/14 配对、shared mblock 计数重置、以及 AIV 子核等待内存可见性。
