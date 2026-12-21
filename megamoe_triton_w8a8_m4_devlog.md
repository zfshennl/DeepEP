# MegaMoE Triton W8A8 M4 优化日志（2026-12-21）

> 对应实施计划：`megamoe_triton_w8a8_plan.md` M4 阶段。当前仍只能做 EP4 实机验证，因此性能数据来自 EP4 的 `test_megamoe_triton_m4_bench.py`；所有优化都保持在单个 `_fused_megamoe_kernel` launch 内，未回退多 kernel。

## 1. M4 完成内容

### 1.1 W4A8 权重 provider（方案 A：离线 E2M1 -> E4M3 精确展开）

- `megamoe_triton/weights.py`：
  - `IMPLEMENTED_FORMATS = ("fp8", "fp4_expanded_fp8")`；
  - 新增 16 码 E2M1→E4M3 码表（低 nibble 为偶数 K 元素，直接码表映射，不经过 FP32 数值 cast，字节级等价 `reference.expand_fp4_to_fp8`）；
  - `prepare_weights_triton(..., format="fp4_expanded_fp8")` 接受 packed uint8 `[..., N, K/2]`，离线展开后按原 `[E,K,N]` 转置和 N-major `[E,N,K/32]` scale 字节 view 输出；routed/shared、2D shared 归一化都支持；
  - scale 仍只做字节 reinterpret，forward/通信/GMM kernel 完全复用现有 W8A8 路径（无额外 kernel/协议变化）。
- CPU 测试 `test_prepare_fp4_expanded_fp8_provider_matches_reference_bytes`：对 routed w1/w2、shared w1/w2 逐字节对比 `expand_fp4_to_fp8` 转置结果，并验证 `unpack_weight(fp8=True)` 与原 FP4 权重数值逐元素一致；2D shared 与错误 dtype 拒绝也覆盖。
- NPU M1 测试 `test_fp4_expanded_fp8_weights_run_existing_w8a8_kernel`：用展开权重运行既有 shared W8A8 单融合 kernel，与 FP4 reference 对比通过。
- EP4 融合测试 `pc_fp4exp_b17_s1`：完整 routed+shared 单融合 kernel 跑 `format="fp4_expanded_fp8"`，`rel_rmse=0.011102` PASS。

### 1.2 融合 kernel 优化

| 优化 | 说明 |
|---|---|
| `compile_hint(..., "dot_pad_only_k")` | routed GMM1/GMM2、shared GMM1/GMM2 四处 `tl.dot_scaled` 的 lhs tile (`x_tile`/`a_tile`) 启用；与 mojo 参考一致 |
| 双 Vector subcore 并行 | 纯本地数据并行阶段（BF16 quant、dispatch pack、routed/shared SwiGLU+quant epilogue、finalize）使用 `vpid = pid*2 + sub_vec_id()`、`GRID_V = 2*GRID`；metadata、UDMA/MTE dispatch send、combine send 仍只在 subcore 0 上做唯一 issuer；stats 仅 `vpid==0` 写；每个 finalize subcore 各自 `dl.wait`/`consume_token(returned)` 保证 acquire 覆盖实际读者 |
| Cube tile 自适应 | Cube BN 固定 128（权重行 128B 对齐，减少 tile 数与 MTE2 浪费）；BK 按形状与 K 可除性选 256/128/64：`H*I>=1M` 且 H/I/shared padded K 均能被 256 整除时用 256，否则能被 128 整除用 128，最小 64（保留对 H%64 的兼容）；epilogue 维持 32x64 |
| 阶段重叠 + 减少 barrier | 取消 FP8 输入时空的 phase0 barrier；将 12 个串行 phase barrier 收敛为 8 个（仅 BF16 输入多 1 个 id0）：dispatch send 与 shared GMM1 重叠、shared epilogue 与 routed GMM1 重叠、combine 与 shared GMM2 重叠；去除 finalize 之后无必要的末尾 barrier |
| metadata 并行 scatter | 大容量 plan（`B_cap*K >= 1024`）在 metadata 表生成后启用 `_fused_metadata_scatter`：按 bucket 分给 vector workers，每 worker 对 chunked slots 用 `tl.cumsum` 做稳定前缀计数，保持与串行 slot 顺序完全一致的 `scatter_map/route_pos/bucket_routes`，无需跨核归约；小容量 plan（含 smoke/M3 默认 B_cap）仍走原串行路径避免额外 phase 开销 |
| S=0 workspace | `S=0` 不分配 `[B_cap,H]` shared 缓冲（dummy 1 元素），降低 routed-only 配置本地占用并与容量报告一致 |
| 启动路径 | host 仍只做校验/`torch.empty`/`epoch+=1`/单次 launch；无 `.cpu()`/`.item()`/辅助 torch kernel |

## 2. EP4 基准结果（`test_megamoe_triton_m4_bench.py`）

基准方法：每 case warmup 5 次，之后分 3 批、每批连续 20/30 次 forward（同 stream 排队）测量 NPU Event 时间并取中位数；`event_median` 为单次 forward 设备时间。运行环境 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,4`。

### 2.1 目标风格形状 `target`：H=5120, I=2304, K=6, B_cap=16, P=4, L=2, E=8

| 配置 | M2.5 基线 | compile_hint+双subcore | +BN128/BK128 | +重叠/去末尾barrier | 最终（+BK256 for large） | 相对基线 |
|---|---:|---:|---:|---:|---:|---:|
| `s1_fp8_b16_clamp10` (B16,S1) | 0.677 ms | 0.623 ms | 0.341 ms | 0.274~0.284 ms | **0.249 ms** | **2.72×** |
| `s0_fp8_b16` (B16,S0) | 0.482 ms | 0.457 ms | 0.261 ms | 0.254~0.256 ms | **0.231 ms** | **2.09×** |

说明：`target` 的 `H*I=11.8M >= 1M` 且 H/I/shared K 均 256 对齐，最终选 `BN=128,BK=256`；`event_all` 波动约 ±0.01ms。

### 2.2 Smoke 形状 `smoke`：H=1024, I=256, K=2, B_cap=96, P=4, L=2, E=8

| 配置 | M2.5 基线 | 最终 | 说明 |
|---|---:|---:|---|
| `s0_fp8_b96` | 0.193 ms | ~0.18–0.19 ms | 小形状 latency 主导，变化小 |
| `s1_fp8_b96_clamp10_is256` | 0.225 ms | ~0.19 ms | 重叠 shared 路径 + tile 调整 |
| `s1_fp8_b17_type1_is128` | 0.131 ms | ~0.10–0.11 ms | 双 subcore + 去末尾 barrier |
| `s1_fp8_b1` | 0.097 ms | ~0.075–0.087 ms | 小 B 延迟下降 |

说明：smoke 的 `H*I=262k < 1M`，BK 选 128，避免大 tile 在极小 workload 上并行度不足；`all_vector` 局部 barrier 实测比 global barrier 慢很多（曾导致 B=1 回归约 0.05ms），所以最终方案只用 `sync_block_all("all", id)` 全局 barrier，并通过调整 phase 把 vector 内部串行依赖放到同一 global phase 之间完成。

## 3. 正确性与回归结果

- EP4 M4 专项测试 `test_megamoe_triton_m4.py`（B_cap=512,K=6 强制 parallel scatter，B=96 跨 512-slot chunk 多轮 cumsum）：
  ```text
  [M4 pc_fp8_b96_s1] rank0 rel_rmse=0.007354 PASS
  [M4 pc_fp8_b17_s1_type1] rank0 rel_rmse=0.005978 PASS
  [M4 pc_fp4exp_b17_s1] rank0 rel_rmse=0.011102 PASS
  [M4] ALL PASS world=4
  ```
  每 case 同时校验 flags、epoch、stats 精确、重复调用 bitwise 一致。
- M2.5 单融合 EP4：9 用例全 PASS，profile 四 rank 均 `kernels=1`。
- M3 EP4 目标形状：`deepseek_v4_pro` 4 用例全 PASS、`ep32_bs96` 2 用例全 PASS，profile 均 `kernels=1`。
- M2 通信/调试 pipeline：`ALL PASS world=4 stage=all`。
- CPU：`15 passed`；M1 NPU：`12 passed`；`ruff check` 通过。

## 4. 后续可继续优化项（未在本次完成）

1. **EP16/32 真实大 B 验证**：目前无法实机跑 P16/P32，也无法测真实集群 HBM/跨节点 UDMA；capacity 中已明确 B=16384 P32 本地 40GiB 超限阈值。
2. **ring staging + credit**：大 B full-buffer 超限时使用；当前接口/容量校验已能明确拒绝并记录阈值。
3. **多 QP/分层 UDMA、GMM-Combine 更细粒度流水**：当前仍单 QP + 每 peer 唯一 issuer；可参考教程按 role/QP 扩展，但需在 EP16/32 上做收益评估。
4. **metadata 其余表并行化**：scatter 已并行；count 交换后的偏移表仍 pid0/sub0 计算（EP4 量级下很小），大规模 E/L 时可继续拆分。
5. **动态权重更新/timer/公开 `SymmBuffer(backend="triton")` 集成**：按计划后置；shared W2 padding 副本刷新需随动态权重更新一起处理。
