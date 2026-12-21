# MegaMoE Triton W8A8 M3 部分验证日志（2026-12-21）

> 对应实施计划：`megamoe_triton_w8a8_plan.md` M3 阶段。
> 环境限制：当前只有 **EP4** 可用，因此 M3 只完成了可在 EP4 上完成的容量/目标形状部分验证；EP16/EP32 实机、跨节点 UDMA、HBM 峰值监控留待有集群资源时补跑。

## 1. 本阶段改动

| 文件 | 改动 |
|---|---|
| `megamoe_triton/config.py` | 新增 `capacity_report()` / `validate_capacity()`：按精确 `Rmax = P*B_cap*min(K,L)` 计算对称区（count_matrix/recv_x/recv_sf/recv_w/returned/flags，2MiB 页对齐到 `symmetric_heap_bytes`）与本地区（packed_*、gate_up、act、gmm2_out、shared 中间缓冲、metadata 表、routed/shared 权重及 shared W2 K-padding 副本）；默认对称上限 40GiB、本地预算 40GiB，超限在分配/launch 前抛 `ValueError` 并给出需要 ring/streaming 的提示 |
| `megamoe_triton/buffer.py` | 复用 `capacity_report()` 作为对称堆大小与 40GiB 上限的单一来源，并断言 buffer 形状字节数与报告一致 |
| `megamoe_triton/modules/fused.py` | `FusedMegaMoEPlan.__init__` 在分配任何 workspace 前调用 `validate_capacity(B_cap)`；`S=0` 时不再分配 `[B_cap,H]` 的 shared workspace（改为 1 元素类型化 dummy），与容量报告一致 |
| `tests/test_megamoe_triton_cpu.py` | 新增 `test_capacity_reports_and_target_shape_limits`，覆盖 `ep32_bs96`、`deepseek_v4_pro` P16/P32 B4096、`deepseek_v4_pro_shared1`、`deepseek_v4_1`/`deepseek_v4_pro` P32 B16384 拒绝、对称超限拒绝和预算覆盖诊断 |
| `tests/test_megamoe_triton_m3.py` | 新增 EP4 目标形状（缩减 EP/L）单融合 kernel 验证脚本，支持 `TRITON_M3_SHAPE=deepseek_v4_pro|ep32_bs96`、`TRITON_M3_B_CAP`、`TRITON_M3_CASES`；含 profiler 单 kernel 门禁、golden、flags、stats、epoch、重复调用 bitwise、空 batch |

## 2. 容量核算结果（CPU，与实际分配一致）

默认 `local_budget_bytes = 40GiB`（保守留出 HBM 余量；对称堆上限 40GiB 与 ACLSHMEM 保持一致）：

| 配置 | symmetric heap | local total | 结果 |
|---|---:|---:|---|
| `ep32_bs96` P32 L13 B96 S1 (H5120,I2304,E416,K6,clamp10) | 0.11 GiB | 0.86 GiB | PASS |
| `deepseek_v4_pro` P16 L24 B4096 S0 (H7168,I3072,E384,K6) | 3.04 GiB | 12.63 GiB | PASS |
| `deepseek_v4_pro` P32 L12 B4096 S0 | 5.75 GiB | 22.78 GiB | PASS |
| `deepseek_v4_pro_shared1` P32 L12 B4096 S1 | 5.75 GiB | 22.96 GiB | PASS |
| `deepseek_v4_1` P32 L12 B16384 S1 (H5120,I2304) | 16.43 GiB | 65.30 GiB | 拒绝：local 超 40GiB |
| `deepseek_v4_pro` P32 L12 B16384 S0 (H7168,I3072) | 22.99 GiB | 88.83 GiB | 拒绝：local 超 40GiB（仅 `gmm2_out` 42GiB） |
| 人工超大对称配置 P128 L12 B8192 | >40GiB | — | 拒绝：symmetric heap 超限 |

结论：常用目标 B=4096 及 `ep32_bs96` 在 full-buffer + 严格容量校验下可行；B=16384 需要后续 ring/streaming 或降低 B，当前会在 plan 构造期明确报错，不会静默 OOM。

## 3. EP4 目标形状部分验证

由于只有 4 卡，无法直接构造 EP16/EP32 的完整 `E=384/416` 权重；验证保持目标模型的 **H/I/K/S/I_s/activation_clamp**，缩减为 `P=4, L=2, E=8, B_cap=8`，运行小 batch 并逐项与 CPU golden 对比。这覆盖了单融合 kernel 在目标隐藏维/中间维/独立 shared 宽度上的 tile、K 分块、shared 权重 padding 与单 kernel 门禁。

### 3.1 `deepseek_v4_pro` 形状（H=7168, I=3072, K=6）

命令：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,4 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=29842 \
TRITON_M3_SHAPE=deepseek_v4_pro \
PYTHONPATH=/home/shenzhaofeng/DeepEP:/home/shenzhaofeng/DeepEP/experiments/megamoe/python \
torchrun --standalone --nproc_per_node=4 \
  experiments/megamoe/tests/test_megamoe_triton_m3.py
```

结果：

```text
[M3] shape=deepseek_v4_pro world=4 local_experts=2 H=7168 I=3072 K=6 B_cap=8 heap=10485760 local=138572008 dev=npu:0
[M3 profile deepseek_s0_fp8_b4 rank 0..3] kernels=1 names=['_fused_megamoe_kernel _fused_megamoe_kernel']
[M3 deepseek_v4_pro deepseek_s0_fp8_b4] rank0 rel_rmse=0.013562 PASS
[M3 deepseek_v4_pro deepseek_s1_fp8_b4_clamp10] rank0 rel_rmse=0.013777 PASS
[M3 deepseek_v4_pro deepseek_s1_bf16_b1] rank0 rel_rmse=0.011086 PASS
[M3 deepseek_v4_pro deepseek_s1_fp8_b0_empty] rank0 rel_rmse=0.000000 PASS
[M3 deepseek_v4_pro] PASS
[M3] ALL PASS shape=deepseek_v4_pro world=4
```

覆盖：S=0/S=1、FP8/BF16 输入、clamp None/10、type0/type1（BF16 case 用 int32 topk 和 type1）、B=4/1/0、stats 精确、epoch/flags、重复调用 bitwise、单 kernel profiler 门禁。

### 3.2 `ep32_bs96` 派生形状（H=5120, I=2304, K=6, S=1, clamp=10）

命令：同上升级 `TRITON_M3_SHAPE=ep32_bs96`、端口 `29843`。结果：

```text
[M3] shape=ep32_bs96 world=4 local_experts=2 H=5120 I=2304 K=6 B_cap=8 heap=10485760 local=74685672 dev=npu:0
[M3 profile ep32_s1_fp8_b4_clamp10 rank 0..3] kernels=1 names=['_fused_megamoe_kernel _fused_megamoe_kernel']
[M3 ep32_bs96 ep32_s1_fp8_b4_clamp10] rank0 rel_rmse=0.011804 PASS
[M3 ep32_bs96 ep32_s0_fp8_b4] rank0 rel_rmse=0.010321 PASS
[M3 ep32_bs96] PASS
[M3] ALL PASS shape=ep32_bs96 world=4
```

## 4. 回归与检查

- CPU 单测：`15 passed`（最终 M4 变更后含 W4A8 与容量测试）
- M1 单卡 NPU 单测：`12 passed`（含新增 fp4_expanded provider 用例）
- M2 通信模块/调试 pipeline：`[M2] ALL PASS world=4 stage=all`（metadata/dispatch/combine/pipeline 全部 PASS）
- M2.5 单融合 kernel EP4：9 个用例全部 PASS，四 rank profiler 仍为 `kernels=1`
- `ruff check`：通过

## 5. M3 未完成项（受环境限制）

1. EP16/EP32 实机目标形状（完整 E=384/416、P16/P32）与跨节点 UDMA 连通性验证未跑。
2. 真实 EP16/32 下的峰值 HBM 设备监控未跑；当前以 `validate_capacity()` 精确估算 + 40GiB 预算前置拒绝替代。
3. EP8 验证未跑（按当前要求只用 EP4）。
4. 需 ring/streaming 的大 B 阈值已由容量校验明确记录（B=16384 P32 拒绝），ring staging + credit 实现留待后续大 B/集群阶段。
