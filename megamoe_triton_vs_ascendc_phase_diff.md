# MegaMoE Triton W8A8 共享专家实现 vs AscendC 差异分析

> 对象：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/modules/fused.py`
>
> 主参考：AscendC URMA W8A8 共享专家路径（`experiments/megamoe/csrc/kernels/mega_moe_urma/stage/mega_moe_shared_expert.hpp` + `mega_moe_urma/mega_moe_urma.hpp::ProcessShared`）；同时标注 MTE A8W8 wave 路径（`mega_moe/mega_moe_wave_a8w8.hpp` / `mega_moe/mega_moe_arch35.hpp`）的差别。
>
> 术语统一：
> `SharedGmm1` → `SharedActivation` → `SharedGmm2` → `SharedAdd`（Triton 中在 `Finalize` 内；AscendC 中融合进 `Reduce`/`Unpermute`）
> `RoutedGmm1` → `RoutedActivation` → `RoutedGmm2` → `Combine` → `Reduce/Finalize`
> `gate/up`、`BF16 round`、`MXFP8 quant`、`E8M0 scale`、`M256 group / MBlock`、`TileM/TileN/TileK`、`L1/L0 double buffer`、`UnitFlag`、`FIX drain`。
>
> **2026-12-23 状态**：本文已按当前有 `scope` 的 **direct-UB / fixpipe 版本**
> （`HEAD 8fff1d8`，包含 `9413401 [DEV] archi` 与 `0e55b2e [DEV] ext. gmm_swiglu_quant`）
> 更新。当前 `fused.py` 的关键变化：
> - Routed/Shared GMM1 均不再写 GM `gate_up`；Cube 在一条 K-loop 内双 `tl.dot_scaled`
>   得到 FP32 gate/up 后，经 `_fixpipe_f322f32`（NO_QUANT + `ROW_SPLIT`）直接写入
>   paired AIV0/AIV1 的 UB，两个 AIV 子核各处理一半行，完成 SwiGLU + BF16 round +
>   MXFP8 quant；AIV1 通过 `SET` 序列号、AIV0 通过 `ADD` 中继发布 activation counter
>   （平台 AIV1 的 `signal_op ADD` 无效）。
> - AIV1 负责 `DispatchSend` 与 `CombineSend`；AIV0 负责 `Gmm2 serialize`
>   （routed 后接 shared）；AIV0/AIV1 都参与 activation 与 finalize。
> - Finalize 前不再有全核 barrier：Finalize 通过 `SELF_COMBINE_SLOT`、peer combine
>    flag 与 `SHARED_OUT_BASE` 完成计数等待，并与 Cube 的 RoutedGmm2/SharedGmm2 并发；
>   `sync_block_all("all", 5)` 改为所有 finalize/Cube 消费者结束后的 terminal local
>   join，随后分布式 reset `pipe_flags`。
> - metadata → tables/scatter → Pack → Dispatch 保持事件驱动（`META_SLOT` 已改为
>   `dl.wait` + `consume_token`），barrier 1/3 仍不存在。
>
> §1–§5 与 §9 按当前代码更新；§6 为演进目标/待办；§7 WAVE 结论不变；§8 给出
> SyncAll 与 `sync_block_all` 的当前对应关系。

---

## 1. 结论先行

当前 `fused.py` 与 AscendC 在**数学语义**上基本一致（W8A8 E4M3×E4M3、E8M0、BF16 round、SwiGLU、MXFP8 quant、每共享专家 BF16 输出后 FP32 相加、一次 BF16 写出），但剩余差异主要集中在：

1. **分块粒度仍差一个量级**：AscendC 共享路径以 `M256 group`、`TileN=256` 为基本单位；`fused.py` 共享路径仍是 `M32`、`TileN=128` 的小 tile，routed 路径是 `M64 × N128`。direct-UB 改变的是 GMM1→Activation 的数据交接方式，没有改变 tile 粒度。
2. **Phase 边界已明显收敛，但剩余 barrier 仍偏粗**：当前 `fused.py` 只保留 `sync_block_all("all", 0)`（BF16 input quant）、`sync_block_all("all", 2)`（可选 parallel histogram）和 `sync_block_all("all", 5)`（**terminal local join**，位于 Finalize 与 Cube GMM2/SharedGmm2 之后、reset 之前）。barrier 1/3 已移除，Finalize 前已无全核 barrier；但 barrier 0/2 仍同步全核，AscendC URMA 主循环内部没有这类 barrier。
3. **GMM1→Activation 已改为 direct fixpipe → UB，但仍是单 slot 交接**：
   - 当前 routed/shared GMM1 都在 Cube 内做 dual `tl.dot_scaled`（gate/up 共用 x tile），再通过 `ext.fixpipe` 的 `ROW_SPLIT` 把 FP32 L0C 直接写入 paired AIV0/AIV1 的 UB；两个 AIV 子核各处理一半行，完成 BF16 round → SwiGLU → MXFP8 quant，不再经过 GM `gate_up` 读写。
   - AscendC URMA routed GMM1/GMM2 也使用 paired-UB FIX（`StoreUb`，但为 `QF322BF16_PRE` 写 paired AIV1 UB），shared GMM1 仍写 GM 后由 AIV1 低优先级轮询；Triton shared/routed 共用同一对 `[32,128]` UB slot，并且 shared GMM1 Cube scope 末尾要等 shared epilogue 消费完最后一个 tile 才能退出，存在 `SharedGmm1 → SharedActivation → RoutedGmm1` 的 UB slot 串行耦合。
   - GMM2 仍是 GM 输出：Cube 每 tile `sync_block_set`，AIV0 serialize 后发布 per-mblock/per-(s,mt) counter；AscendC URMA GMM2 直接进 paired AIV1 UB。
4. **角色分工仍与 AscendC 的 cooperative AIV1 不同**：
   - 当前 AIV1：`DispatchSend`、activation 的一半行、`CombineSend`；AIV0：metadata leader、activation 的一半行并做 relay `ADD` 聚合、`RoutedGmm2 serialize → SharedGmm2 serialize`；AIV1 只通过 per-tile `SET` 序列号 + `ack` 与 AIV0 同步，不能直接 `ADD` counter。
   - AscendC URMA 中 `RunCooperativeAiv1` 把 Pack/Dispatch/Reorder/Combine 与低优先级 `SharedActivationState.TryOne` 放在单循环中，routed activation 由 AIV1 的 `RunActivation` 协作推进；当前 Triton 仍是按 scope/阶段分段，shared activation epilogue 紧跟在 dispatch send scope 之后，且 AIV1 必须先完成 dispatch 才能进入 shared activation。
5. **仍未对齐的调度/协议项**：Cube 仍是“全部 RoutedGmm1 → 全部 RoutedGmm2 → 全部 SharedGmm2”，没有 AscendC host 规划的 `ComputeBatchTask` GMM1/GMM2 交错；SharedGmm2 完成计数要经 AIV0 serialize 转发而非 Cube 直接 per-group atomic；Finalize 仍先等所有 self/peer combine flag 再逐 task 处理，不是 per-token 依赖扫描；Pack/Dispatch/Combine 仍是按整 bucket/整 dst 粗粒度；tile ownership 仍是 `task_id % GRID` 而非 group phase/反向 residue 旋转。
6. **AscendC 特性范围更大**：URMA `ProcessShared` 为独立编译入口且只支持 `S≤1`（MTE 主路径支持 `S>1` 循环）；`fused.py` 单 kernel 内支持 `S≤8`、独立 `I_s`、`I_s%32==0`（不足 64 生成 pad_w2）、`routed_scaling_factor` 等；但 `fused.py` 仅 W8A8，不覆盖 AscendC 的 BF16 shared / W4A8 shared 变体。

---

## 2. 分块逻辑对比

| 阶段 | `fused.py`（当前 direct-UB 版） | AscendC URMA W8A8 共享路径 | AscendC MTE A8W8 共享路径（补充） |
|---|---|---|---|
| **SharedGmm1** | `BM=32`，`BN=TILE_BN=128`，`BK=TILE_BK_G1`（512/256/128/64 按 host 选择）；任务循环 `(s, nt=ceil(I_s/128), mt=ceil(B/32))`；每个 tile 一次 K-loop 内对 gate/up 做两个 `tl.dot_scaled`（共用 x tile/scale）；**不写 GM `shared_gate_up`**：K-loop 后 `_fixpipe_f322f32` 以 `ROW_SPLIT` 把 FP32 `[32,128]` 直接拆成两个 16-row half 写入 paired AIV0/AIV1 的 `shared_ub_gate/up`，通过 `SHARED_UB_READY_EVENT=12` / `SHARED_UB_FREE_EVENT=14` 和 `SHARED_HALF_M=16` 子块消费；single shared UB slot，Cube 在写下一个 tile 前和 scope 末尾都等 vector free；Phase A Cube 可与 metadata/pack 重叠，但退出 shared scope 前要等最后一个 shared tile 被 shared activation 消费完 | `M = SharedFragment` rows，单 group 最多 `kComputeTileM=256` 行；N 分两个 `TileN=256` 投影（gate `tile*256`、up `tile*256 + I_s`）；CATLASS `MegaMoeBlockMmadMx` 内按 `L1_TILE_K=256`/`L0_TILE_K=128` 做 L1/L0 double buffer + UnitFlag，输出 BF16 经 FIX 写 GM `sharedGmm1`；每个 tile 经 `SharedOutputBackend<First>` 在 `WaitFlag<FIX_S>` 后写 `sharedGmm1Done[groupTile]=1`；要求 `I_s % 256 == 0` | `GMM1_TILE_M=256`、`L1_TILE_N=256`；`SharedFp8Projection` 按 plan 对 `2I_s` 线性 N 方向切 256 tile；同样走 CATLASS 内部 K pipeline |
| **SharedActivation** | 两个 AIV 子核都执行，task 顺序 `(s,nt=ceil(I_s/128),mt=ceil(B/32))`；`ROW_SPLIT` 后每子核处理 `SHARED_HALF_M=16` 行（`SHARED_VEC_ROWS=16`）；从 UB 读 FP32 gate/up，做 `.to(bf16).to(fp32)` → clamp → SwiGLU → BF16 round → MXFP8 quant；写 `shared_act_fp8 [S,B,pad_k]`、`shared_act_sf [S,B,pad_blocks]`（`pad_blocks=ceil64(I_s)*2`、`pad_k=pad_blocks*32`）；每个 tile 由 AIV1 `SET` `SHARED_RELAY_BASE` 序列号，AIV0 `dl.wait` 后 `ADD` `SHARED_BASE+s*m_tiles+mt` 一次并向 AIV1 `SET` ack，随后双方释放 UB slot；shared activation epilogue 在 Phase C dispatch send scope 之后运行（两个 AIV 均参与，`disable_auto_sync=True`）；计数器期望值 `cdiv(I_s,TILE_BN=128)` | 逻辑 task 为 `M256 group` 的 **2 个 M128 slice**，`SharedTaskAt` 得 `(group,tile,slice)`，内部按 `64×N256` 子块循环；读 GM `sharedGmm1` 的 gate/up；输出紧凑 FP8 `[B,I_s]` 与 E8M0 `[B,I_s/32]`；每个 slice 完成后 `AtomicAdd(sharedActivationDone[group],1)`；GMM1→Activation 依赖 `sharedGmm1Done[groupTile]`；在 AIV1 的 `RunCooperativeAiv1` 中作为低优先级 `SharedActivationState.TryOne` 轮询 | `SharedBlockEpilogue = BlockEpilogueActivationMxQuant<..., TileM=256, TileN=256>`，共享 GMM1 activation 作为 AIC/AIV0 的 shared expert stage；Routed 期间可在 AIV1 上通过 `TryRunSharedExpertActivation` 抢占插入 |
| **SharedGmm2** | `BM=32`、`BN=128`、`BK=TILE_BK_S2`（256/128/64，基于 `I_s_pad` 选择）；K 轴按 `pad_blocks/pad_k` 走；每个 `(s,mt)` tile 前 raw `sh.signal_wait_until` 等 `SHARED_BASE+s*m_tiles+mt` 达到 `cdiv(I_s,TILE_BN=128)`；输出 `shared_out [S,B,H]` BF16；每个 tile 完成 `sync_block_set("cube","vector", SHARED_G2_EVENT=10, PIPE_FIX, PIPE_MTE2)`；AIV0 `_fused_shared_gmm2_serialize` 按 `(s,mt,nt)` 等该事件，quiet MTE 后 `ADD` `SHARED_OUT_BASE+s*m_tiles+mt`；Finalize 对 `(s,b//32)` 等该计数达到 `n_tiles_h=cdiv(H,128)`；Cube 先做完 RoutedGmm2 再做 SharedGmm2 | `M=group rows≤256`，`TileN=256`；K=`I_s` 完整在 block 内流水；每个 group 发 N tile 前等 `sharedActivationDone[group] >= (I_s/256)*ceil(rows/128)`；每个 N256 tile 完成经 `SharedOutputBackend<false>::Complete` 在 FIX drain 后 `AtomicAdd(sharedRoutedOutput[group],1)`；`Reduce` 按 token 所属 group 等 `sharedRoutedOutput[group] == H/256` | `gmm2TileN=sharedPolicy.gmm2TileN`（W8A8 Prefill 通常 256；Decode A8W4 才是 224）；每个 group 的 shared GMM2 tile 写 `sharedExpertGmm2TileCounterPtr`，`Unpermute` 对每个 token 等 `ceil(H/gmm2TileN)` |
| **RoutedGmm1 / RoutedActivation / RoutedGmm2**（对照影响） | GMM1 `BM=64, BN=128, BK_G1`：先 `dl.wait acquire` local dispatch slot + peer dispatch flags 并 consume `recv_x/recv_sf`，双 `tl.dot_scaled` 后 `_fixpipe_f322f32(...ROW_SPLIT)` 直接把 FP32 gate/up 写到两个 AIV 的 `ub_gate/up`（`UB_HALF_M=32`），每 tile `UB_READY_EVENT=8` cube→vector；Activation 两个子核各处理 32 行，type1 先 consume `recv_w` 并将 route weight 乘进 `s`，BF16 round + MX quant 写 `act_fp8/act_sf`；AIV1 `SET` `ROUTED_RELAY_BASE` 序列号，AIV0 `dl.wait` 后 `ADD` `mblock_offsets` counter 并 `SET` ack；GMM1 scope 末尾等 `UB_FREE_EVENT=9`（vector→cube）；GMM2 `BM=64, BN=128, BK_G2` 等 raw `pipe_flags[mb] == cdiv(I_R,128)`，每 tile `G2_EVENT=13` 给 AIV0 serialize，serialize quiet MTE 后 ADD G2 counter；AIV1 combine 等 per-mblock G2 counter | `kComputeTileM=256`、`kComputeTileN=256`，GMM1 逻辑列 `kGmm1LogicalTileN=128` 与物理 N256 的 gate/up 配对；AIC 与 paired AIV1 通过 paired-UB FIX（`StoreUb`：`QF322BF16_PRE`、`subBlockId=1U`）和 `RoutedFixChannel` / `RoutedCompletionConsumer` 直接交接；AIV1 `RunActivation` 从 paired UB 读 BF16，先 gather scale 发布 `inputScaleDone`，再逐 tile activation 发布 `activationDone`；GMM2 同样走 paired UB + Reorder；host `ComputeBatchTask` 交错 GMM1/GMM2 batch | 走 wave 流水：`ProcessGmm1Wave` → `ProcessGmm2Wave` → `ProcessCombineExperts`，由 `mGroupsPerWave` 控制长流水；Dispatch/Combine 与 GMM 交错 |
| **SharedAdd / Finalize** | Finalize 前无全核 barrier。Phase H vector scope：所有 `vpid` 先 `dl.wait acquire` + consume `SELF_COMBINE_SLOT`（AIV1 self combine 完成）与所有 peer `FLAG_COMBINE`，再 consume `returned`；`pid==0` 更新 `stats`；每 task 处理 `B*ceil(H/1024)` 行块：按 `k=0..K-1` 从 `scatter_map` 读 `returned`，type0 乘 `topk_weights`（type1 在 routed activation 已乘），按需乘 `routed_scaling_factor`，再 `for s in 0..S-1`: `dl.wait acquire` `SHARED_OUT_BASE+s*m_tiles_s+(b//32)` 达到 `n_tiles_h`、consume `shared_out` 后 FP32 累加，一次 BF16 写出；与 Cube GMM2/SharedGmm2 并发；`sync_block_all("all",5)` 在 Finalize 与 Cube 全部完成后才执行 | `ReduceGeneric<S, FuseShared=true>` 将 SharedAdd 融进 Reduce：每个 token 先等自己的 routed 依赖；对 token 所属 M256 group 等 `sharedRoutedOutput[group] == H/256`，然后 BF16→FP32 累加 routed，再 `AccumulateSharedBf16` 加 shared，最后一次 `CAST_RINT` BF16 写 y；无全局 finalize barrier | Unpermute 中 `AccumulateSharedExpertForToken` 按 `(token,sharedExpertIdx)` 等 per-group GMM2 counter 后累加；循环 `sharedExpertIdx in [0,S)`；末次 BF16 输出 |
| **任务分配 / 负载均衡** | `task_id % GRID == pid`（或 `for task in range(pid,total,GRID)`）的简单 round-robin；SharedGmm1/Activation 顺序 `(s,nt,mt)`，SharedGmm2/Serialize 顺序 `(s,mt,nt)`；RoutedGmm1/Activation/G2/Serialize 顺序 `(g,nt,mt)`；没有 group phase/反向 core residue 旋转 | `FirstOwnedComputeTile(group*count, RoutedOwnerResidue(First, core, cubeCores))`：SharedGmm1 反向 residue、SharedGmm2 正向 residue，避免 `gcd(tilesPerGroup, cubeCores)` 共振；每个 shared tile 经 `TileCompletion`/`pending.AfterSubmit` 延迟发布 FIX drain | Wave 路径用 `PlanNextExpertTokenRangeInWave` / `startBlockIdx_` / `advanceStartBlockIdxForSkippedGmm1` 做 wave 级切分 |
| **S / I_s / pad / layout / workspace** | 单 kernel 支持 `S≤8`；共享权重已预处理成 `[S,K,N]`、N-major scale `[S,N,K/32]`，`I_s` 不足 64 时 host 生成 `pad_w2/pad_w2_scale`，kernel 按 `pad_k/pad_blocks` 计算（`I_s` 只需 32 对齐）；`shared_gate_up` 仍分配并作为 kernel 参数传入但当前 direct-UB 路径不再读写；`routed_out` 与旧 `gate_up/gmm2_out` alias，host 保留行 stride `ROUTED_STRIDE=max(2*I,H)`，GMM2 输出/combine 按该 stride 访问；`shared_act_fp8/sf` 按 `pad_k/pad_blocks` 分配 | URMA `ProcessShared` 对应 `S≤1`；权重原始 ND `[N,K]` 直接 column-major `[K,N]` 加载，scale `[N,ceil(K/64),2]` 匹配 SB layout；要求 `H%256==0`、`I_s%256==0`；GMM1 输出 GM BF16，GMM2 输出 GM BF16，shared activation/GMM2 各自 buffer | MTE 主路径可循环 `sharedExpertIdx < sharedExpertNum_`（支持多 S）；准备阶段 `PrepareSharedExpertInput` 将 token data+scale 从通信记录拆到独立连续 buffer（双 buffer MTE2/MTE3）；有 `sharedFp8` 专用投影路径 |

---

## 3. 各 Phase 计算过程对比（伪代码）

### 3.1 当前 `fused.py`

```python
# 一个 block = 1 AIC + 2 AIV（AIV0=sub0, AIV1=sub1），共 GRID 个 block。
# UB 中只有一对 ub_gate/ub_up [32,128] FP32；shared 使用 [16,128] 视图。
# direct-UB 交接：Cube fixpipe ROW_SPLIT -> 每个 AIV 各收到一半行；
#                   AIV1 通过 per-tile SET 序列号 + AIV0 ADD + ack 中继发布 counter。

# Phase 0: BF16 input
if BF16_INPUT:
    all AIV: quantize x[B,H] per (8 rows x 64 cols) task -> x_fp8_ws / x_sf_ws
    sync_block_all("all", 0)

# Phase A: SharedGmm1 (Cube) overlaps metadata / scatter / Pack (all AIV)
if PARALLEL_HISTOGRAM:
    all AIV: partial histogram -> hist_partial
    sync_block_all("all", 2)

parallel by core mode:
  Cube (if S>0, disable_auto_sync):
    for task in (s, nt=ceil(I_s/128), mt=ceil(B/32)), task_id%GRID==pid:
      acc_gate, acc_up = dual_dot_scaled(x_rows, x_sfs, sw1_data, sw1_scale,
                                         BK_G1)     # 同一 K-loop、共用 x tile
      if tiles_done > 0:
        sync_block_wait("vector", "cube", SHARED_UB_FREE_EVENT=14,
                        PIPE_MTE3, PIPE_FIX)
      _fixpipe_f322f32(acc_gate, shared_ub_gate, ROW_SPLIT)  # AIV0/AIV1 各 16 行
      _fixpipe_f322f32(acc_up,   shared_ub_up,   ROW_SPLIT)
      sync_block_set("cube", "vector", SHARED_UB_READY_EVENT=12,
                     PIPE_FIX, PIPE_V)
      tiles_done += 1
    if tiles_done > 0:
      sync_block_wait("vector", "cube", SHARED_UB_FREE_EVENT=14,
                      PIPE_MTE3, PIPE_FIX)   # 等最后一个 shared tile 被消费

  Vector (all vpid = pid*2 + sub, GRID_V):
    if pid==0 & sub==0:
      count exchange: putmem_nbi_lowlevel(UDMA) count rows
                      quiet_lowlevel + dl.notify(FLAG_META)
                      dl.wait acquire peer FLAG_META + consume_token
      build recv_counts / expert_offsets / source_offsets / send_counts /
            bucket_offsets / mblock_offsets / scratch ...
      quiet MTE; signal_op(META_SLOT, SET, epoch)
    all AIV:
      tok_meta = dl.wait(META_SLOT == epoch, acquire); consume count_matrix
      _fused_metadata_tables -> TABLE_SRC_READY / TABLE_DST_READY epoch
      scatter (PARALLEL_SCATTER= B*K>256 时 chunked cumsum，否则 per-bucket scalar)
        -> SCATTER_READY[b] epoch
      _fused_pack_ready_tiles:
        for task in E*PACK_H_TILES, task%GRID_V==vpid:
          b = task//PACK_H_TILES; ht = task%PACK_H_TILES
          tok_scatter = dl.wait(SCATTER_READY[b] == epoch, acquire)
          consume bucket_routes
          for r0 in 0..send_counts[b] step 16:
            load x/x_sf by bucket_routes; if dst==RANK:
              store directly to recv_x/recv_sf(/recv_w if ht==0)
            else:
              store packed_x/packed_sf(/packed_w if ht==0)
          quiet MTE; signal_op(PACK_READY[b,ht], SET, epoch)

# Phase C: DispatchSend on AIV1 only (AIV0 skips this scope)
AIV1:
  for dst in range(pid, P, GRID):
    if dst != RANK:
      tok_table = dl.wait(TABLE_DST_READY[dst] == epoch, acquire)
      consume send_dest_offsets
    for le in 0..L-1, ht in 0..PACK_H_TILES-1:
      tok_pack = dl.wait(PACK_READY[dst*L+le, ht] == epoch, acquire)
      consume packed_x/packed_sf/packed_w/send_counts/bucket_offsets
    if dst != RANK:
      for le:
        putmem_nbi_lowlevel(UDMA) packed_x/packed_sf(/packed_w) -> dst recv_*
      quiet_lowlevel(dst, UDMA); dl.notify(FLAG_DISPATCH)
    else:
      # self 行已是 Pack 直写 recv_*，只需在 pack 排空后发布本地 ready
      quiet_lowlevel(MTE); signal_op(LOCAL_DISPATCH_SLOT, SET, epoch)

# SharedActivation epilogue (S>0): both AIV sub-blocks, after Phase C scope
# （AIV1 须先完成自己的 DispatchSend 才进入；AIV0 跳过 DispatchSend 后直接进入，
#   但 relay ack 仍等待 AIV1 的 shared half 完成）
Vector (both AIV, disable_auto_sync):
  for task in (s, nt, mt), task_id%GRID==pid:
    sync_block_wait("cube", "vector", SHARED_UB_READY_EVENT=12, PIPE_FIX, PIPE_V)
    sub = sub_vec_id(); relay_seq_s += 1
    for row_chunk in 0..16 step 16:
      gate = shared_ub_gate[row_chunk:row_chunk+16, 0:128].to(bf16).to(fp32)
      up   = shared_ub_up[row_chunk:row_chunk+16, 0:128].to(bf16).to(fp32)
      gate = min(gate, limit); up = clip(up, -limit, limit)
      neg_gate = clip(-gate, -80, 80)
      a = gate / (1 + exp(neg_gate)) * up; mask; a = bf16_round(a)
      MXFP8 quant per 32 elems (amax -> floor(log2)-8 -> q*2^-e -> clamp ±448)
      store shared_act_fp8[s, s64*B + row, pad_k], shared_act_sf[..., pad_blocks]
    quiet_lowlevel(MTE)
    if sub == 0:
      dl.wait(SHARED_RELAY_DONE[pid] == relay_seq_s, acquire)
      pf = consume_token(pipe_flags)
      signal_op(pf[SHARED_BASE + s*m_tiles + mt], ADD, 1)
      signal_op(SHARED_RELAY_ACK[pid], SET, relay_seq_s)
    else:
      signal_op(SHARED_RELAY_DONE[pid], SET, relay_seq_s)
      dl.wait(SHARED_RELAY_ACK[pid] == relay_seq_s, acquire)
    sync_block_set("vector", "cube", SHARED_UB_FREE_EVENT=14,
                   PIPE_MTE3, PIPE_FIX)

# Phase D: Routed GMM1 -> direct-UB RoutedActivation -> Routed GMM2 / combine
Cube (disable_auto_sync):
  tok_local = dl.wait(LOCAL_DISPATCH_SLOT == epoch, acquire)
  for peer != RANK: tok_peer = dl.wait(FLAG_DISPATCH[peer] == epoch, acquire)
  consume recv_x (uint8->fp8) / recv_sf
  for task in (g, nt=ceil(I_R/128), mt=ceil(rows_g/64)), task_id%GRID==pid:
    acc_gate, acc_up = dual_dot_scaled(recv_x, recv_sf, w1_data, w1_scale, BK_G1)
    if tiles_done > 0:
      sync_block_wait("vector", "cube", UB_FREE_EVENT=9, PIPE_MTE3, PIPE_FIX)
    _fixpipe_f322f32(acc_gate, ub_gate, ROW_SPLIT)  # AIV0/AIV1 各 32 行
    _fixpipe_f322f32(acc_up,   ub_up,   ROW_SPLIT)
    sync_block_set("cube", "vector", UB_READY_EVENT=8, PIPE_FIX, PIPE_V)
    tiles_done += 1
  if tiles_done > 0:
    sync_block_wait("vector", "cube", UB_FREE_EVENT=9, PIPE_MTE3, PIPE_FIX)

# Phase D vector: RoutedActivation epilogue (both AIV sub-blocks)
Vector:
  if TOPK_WEIGHTS_TYPE == 1:
    dl.wait(LOCAL_DISPATCH_SLOT + peer FLAG_DISPATCH == epoch, acquire)
    rw5 = consume_token(recv_w)
  else:
    rw5 = recv_w
  for task in (g, nt, mt), task_id%GRID==pid:
    sync_block_wait("cube", "vector", UB_READY_EVENT=8, PIPE_FIX, PIPE_V)
    sub = sub_vec_id(); relay_seq += 1
    for row_chunk in 0..32 step 32:
      gate = ub_gate[0:32, 0:128].to(bf16).to(fp32)
      up   = ub_up[0:32, 0:128].to(bf16).to(fp32)
      clamp; SwiGLU (与上同); if type1: s *= rw5[row]; mask; BF16 round
      MXFP8 quant per 32 elems -> act_fp8[rows64, I_R], act_sf[rows64, I_R/32]
    quiet_lowlevel(MTE)
    if sub == 0:
      dl.wait(ROUTED_RELAY_DONE[pid] == relay_seq, acquire)
      pf = consume_token(pipe_flags)
      signal_op(pf[mblock_offsets[g] + mt], ADD, 1)
      signal_op(ROUTED_RELAY_ACK[pid], SET, relay_seq)
    else:
      signal_op(ROUTED_RELAY_DONE[pid], SET, relay_seq)
      dl.wait(ROUTED_RELAY_ACK[pid] == relay_seq, acquire)
    sync_block_set("vector", "cube", UB_FREE_EVENT=9, PIPE_MTE3, PIPE_FIX)

# Phase D vector role work: AIV0 serialize (routed then shared); AIV1 combine
Vector:
  if sub == 0:
    _fused_gmm2_serialize:
      for task in (g, nt=ceil(H/128), mt), task_id%GRID==pid:
        sync_block_wait("cube", "vector", G2_EVENT=13, PIPE_FIX, PIPE_MTE2)
        quiet_lowlevel(MTE); signal_op(G2_BASE + mb, ADD, 1)
    if S > 0:
      _fused_shared_gmm2_serialize:
        for task in range(pid, S*m_tiles*n_tiles, GRID):
          (s, mt, nt) = ...
          sync_block_wait("cube", "vector", SHARED_G2_EVENT=10,
                          PIPE_FIX, PIPE_MTE2)
          quiet_lowlevel(MTE)
          signal_op(SHARED_OUT_BASE + s*m_tiles + mt, ADD, 1)
  else:
    _fused_combine_send:
      for src in range(pid, P, GRID):
        tok_src = dl.wait(TABLE_SRC_READY[src] == epoch, acquire)
        consume all_bucket_offsets
        for le:
          remap src/dst row offsets; first_mt..last_mt
          for mt:
            tok_g2 = dl.wait(G2_BASE + mb == n_tiles_h=cdiv(H,128), acquire)
            consume gmm2_out
            if src != RANK:
              putmem_nbi_lowlevel(UDMA) routed_out -> returned(src)
            else:
              vector copy routed_out -> returned (ROW_CHUNK=16, BH=256)
        if src != RANK:
          quiet_lowlevel(src, UDMA); dl.notify(FLAG_COMBINE)
        else:
          quiet_lowlevel(MTE); signal_op(SELF_COMBINE_SLOT, SET, epoch)

# Phase H Finalize (both AIV sub-blocks, concurrent with Cube GMM2/SharedGmm2 below)
Vector:
  tok_self = dl.wait(SELF_COMBINE_SLOT == epoch, acquire)
  for peer != RANK: tok_peer = dl.wait(FLAG_COMBINE[peer] == epoch, acquire)
  consume returned
  if pid==0 & ADD_STATS: stats += expert_counts
  for task in range(vpid, B*ceil(H/1024), GRID_V):
    acc = Σ_k returned[scatter_map[b,k]]  # type0 乘 topk_weight；type1 权重已进 activation
    if SCALE_ROUTED: acc *= routed_scale
    for s in 0..S-1:
      dl.wait(SHARED_OUT_BASE + s*m_tiles_s + (b//32) == n_tiles_h, acquire)
      consume shared_out; acc += shared_out[s, b]
    store BF16 out_y[b]

# Cube GMM2 / SharedGmm2 runs concurrently with Finalize/Combine above
Cube:
  _fused_gmm2_cube:
    for task in (g, nt=ceil(H/128), mt), task_id%GRID==pid:
      raw sh.signal_wait_until(pipe_flags[mblock_offsets[g]+mt] == ceil(I_R/128))
      acc = dot_scaled(act_fp8/sf, w2_data/scale, BK_G2)
      store routed_out[row, ROUTED_STRIDE]; sync_block_set(G2_EVENT=13,
                                                        PIPE_FIX, PIPE_MTE2)
  if S > 0:
    _fused_shared_gmm2_cube:
      for task in range(pid, S*m_tiles_s*n_tiles_h, GRID):
        (s, mt, nt) = ...
        raw sh.signal_wait_until(SHARED_BASE+s*m_tiles_s+mt == ceil(I_S/128))
        acc = dot_scaled(shared_act_fp8/sf, sw2_data/scale, BK_S2)
        store shared_out[s,B,H]
        sync_block_set(SHARED_G2_EVENT=10, PIPE_FIX, PIPE_MTE2)

# Terminal local join + reset（不在 finalize 之前）
sync_block_all("all", 5)
all AIV: _fused_zero_pipe_flags(pipe_flags, PIPE_SLOT_COUNT)
```

### 3.2 AscendC URMA W8A8 共享路径（`ProcessShared`）

```cuda
// PrepareDeviceRoutes / AivOnly:
//   AIV: reset flags (sharedGmm1Done/sharedActivationDone/sharedRoutedOutput...)
//        quant BF16 input if needed; route counts/prefix/exchange
//   SyncAll #1/#2（仅路由/输入准备边界，不是 SharedGmm1 完成边界）

parallel engines:

AIC:
  WaitRouteSummary()                     // non-decoupled 情况
  RunSharedGmm<S, First=true>:
    for group in ceil(bs/256):
      rows = min(256, bs - group*256)
      gmm.UpdateProblem(problem{m=rows, n=2*I_s, k=H}, addr)
      gmm.Begin()
      for tile owned by core (FirstOwnedComputeTile, GMM1 reverse residue):
        gmm.Compute(0, tile*256, rows, 256)    // gate 投影 N256
        gmm.Compute(0, tile*256 + I_s, rows, 256) // up 投影 N256
        pending.AfterSubmit(First=true, tileId=groupTile)  // FIX 异步，下一次 flush 时 Complete
      // Complete: Wait FIX_S -> sharedGmm1Done[groupTile]=1
    gmm.End()  // FIX_S drain
  MarkCubeComplete()
  wait AIV0 RoutedPrologueReleased
  RunSharedGmm<S, First=false>:
    for group in ceil(bs/256):
      WaitComputeFlag(sharedActivationDone[group],
                      (I_s/256) * ceil(rows/128))
      for tile owned (FirstOwned, GMM2 forward residue):
        gmm.Compute(0, tile*256, rows, 256)    // K=I_s
        pending.AfterSubmit(First=false, tileId=group)
        // Complete: AtomicAdd(sharedRoutedOutput[group], 1)
  // 之后进入 Reduce 或与其它 engine 收尾

AIV1:
  RunCooperativeAiv1:
    SharedActivationState shared(a, core)
    loop:
      Pack/Dispatch/Reorder/Combine 轮询（高优先级）
      if no progress && !shared.Done():
        shared.TryOne():
          for owned tasks (group, tile, slice) in shared task table:
            if slice*128 >= rows: Mark(skip)
            if sharedGmm1Done[groupTile] == 0: continue
            // M128 slice x N256，内部按 64 行子块循环
            for sub in range(0, rows, 64):
              Load gate/up BF16 from sharedGmm1
              clamp -> SwiGLU(SeparateSigmoid) -> BF16 round -> MXFP8 quant
              Store sharedActivation FP8 + scale
            AtomicAdd(sharedActivationDone[group], 1)
            Mark(task)
            return true
      // AIV0 还并行处理 route summary / prologue / Reduce

AIV0 / AIV1 Reduce:
  ReduceGeneric<FuseShared=true>:
    for each token in owned rows:
      wait route dependency flags
      for its M256 group:
        if sharedRoutedOutput[group] < H/256: continue/等待
      FP32 sum routed weighted BF16 rows
      if FuseShared: add sharedOutput BF16 as FP32
      CAST_RINT -> BF16 y
```

> 注意：URMA S1 的 `SharedActivation` 在 AIV1 的 `RunCooperativeAiv1` 中属于**低优先级、非阻塞轮询任务**；MTE A8W8 路径则在 routed wave 中由 `TryRunSharedExpertActivation` 抢空插入，且通过 `SharedTask` / `flagSharedGmm1Done` 等做更细粒度调度。
>
> 对照当前 Triton 的 direct-UB 路径：AscendC routed GMM1/GMM2 的 paired-UB FIX（`StoreUb`）使用 `QF322BF16_PRE` 把 BF16 输出写到 paired AIV1 的 UB，AIV1 的 `RunActivation` 从 UB 消费并先 gather scale 发布 `inputScaleDone`、再发布 `activationDone`；shared GMM1 仍按 `SharedOutputBackend<First>` 写 GM `sharedGmm1`，由 AIV1 轮询 `sharedGmm1Done` 后读取。当前 Triton 则把 shared 和 routed GMM1 都通过 `_fixpipe_f322f32`（NO_QUANT + `ROW_SPLIT`）以 FP32 写到 **AIV0/AIV1 两个**子核的 UB，在 vector 侧再做 BF16 round + SwiGLU + MX quant，并通过 AIV1→AIV0 relay 发布 counter。

---

## 4. Mermaid：当前 `fused.py` 与 AscendC 流水排布

### 4.1 当前 `fused.py`

```mermaid
flowchart TB
  subgraph FUSED["fused.py：单个 _fused_megamoe_kernel（GRID 个 AIC + 2*GRID AIV）"]
    P0["Phase 0<br/>BF16 InputQuant（all AIV）"] --> B0{{"sync_block_all('all', 0)"}}
    B0 --> PA

    subgraph PA["Phase A（Cube/Vector 重叠）"]
      PA_C["Cube (S>0): SharedGmm1<br/>M32×N128 dual dot_scaled<br/>fixpipe ROW_SPLIT FP32 → AIV0/AIV1 UB<br/>SHARED_UB_READY=12 / FREE=14"]
      PA_V["Vector (all AIV): 可选 Histogram (barrier 2)<br/>AIV0 pid0 metadata exchange<br/>→ tables → scatter → Pack<br/>TABLE/SCATTER/PACK ready epochs"]
    end

    PA_V --> PC["Phase C: DispatchSend（AIV1 only）<br/>wait TABLE_DST + PACK_READY<br/>UDMA remote / self signal LOCAL_DISPATCH"]
    PA_C -. "shared UB ready / free" .-> SA
    PC -. "local + peer dispatch flags" .-> DG1
    PC --> SA

    SA["SharedActivation epilogue（S>0，both AIV，Phase C scope 之后）<br/>wait SHARED_UB_READY；每 AIV 16 行<br/>SwiGLU + MX quant → shared_act<br/>AIV1 SET seq → AIV0 wait/ADD shared counter/ack → free UB"]

    SA --> DG1["Phase D Cube: RoutedGmm1<br/>M64×N128 dual dot_scaled<br/>fixpipe ROW_SPLIT FP32 → routed UB<br/>UB_READY=8 / FREE=9"]
    SA --> DA
    DG1 -. "routed UB ready / free" .-> DA["Phase D Vector（both AIV）: RoutedActivation<br/>每 AIV 32 行；SwiGLU + MX quant<br/>AIV1 SET seq → AIV0 wait/ADD mblock counter/ack"]

    DA --> ROLES
    DG2["Cube: RoutedGmm2 (M64×N128)<br/>→ SharedGmm2 (M32×N128)<br/>wait per-mblock/shared act counters<br/>emit G2_EVENT=13 / SHARED_G2_EVENT=10"]
    DG2 -. "G2 counters / shared_out counters" .-> ROLES
    subgraph ROLES["Phase D vector role work"]
      A0["AIV0: RoutedGmm2 serialize<br/>→ SharedGmm2 serialize"]
      A1["AIV1: CombineSend<br/>wait G2 counters → UDMA/copy returned<br/>self SELF_COMBINE_SLOT"]
    end

    ROLES --> FIN
    DG2 -. "shared_out / G2 completion" .-> FIN
    FIN["Phase H: Finalize（both AIV，与 Cube GMM2 并发）<br/>wait SELF_COMBINE + peer FLAG_COMBINE<br/>K routed + routed_scale + S shared（等 SHARED_OUT counter）<br/>→ BF16 out_y"] --> B5{{"sync_block_all('all', 5)<br/>terminal local join"}} --> RST["all AIV: zero pipe_flags"]
  end
```

当前流水中的关键串行点：

- **single UB slot**：shared 与 routed GMM1 共用同一对 `ub_gate/ub_up [32,128]`（shared 取 `[16,128]` 视图）。`SharedGmm1` Cube scope 末尾会等 `SHARED_UB_FREE_EVENT`，因此 `RoutedGmm1` Cube 要等 `SharedActivation` 消费完最后一个 shared tile 才能开始；而 AIV1 的 `SharedActivation` 又排在 AIV1 `DispatchSend` scope 之后。
- **AIV1 → AIV0 relay**：两条 activation 都由 AIV0/AIV1 各算一半行；AIV1 不能直接 `ADD` counter，因此每个 tile 要 `SET` 序列号给 AIV0、AIV0 `ADD` 后再 `SET` ack 给 AIV1，AIV1 才能释放 UB slot。单 tile 的 activation 发布因此有一次跨 subcore 的 wait/ack 往返。
- **AIV0 串行序列化**：AIV0 先做完所有 RoutedGmm2 tile 的 `Gmm2 serialize`，再进入 `SharedGmm2 serialize`；因此 shared GMM2 的 completion counter 发布被 routed GMM2 serialize 链阻塞，即使 Cube 已经切到 SharedGmm2。
- **Finalize 已去掉前置全核 barrier**：Finalize 等待 self combine slot 和所有 peer combine flag 后开始，并按 task 等 `SHARED_OUT_BASE` counter；它与 Cube 的 RoutedGmm2/SharedGmm2 并发。`sync_block_all("all",5)` 只在 Finalize 与 Cube 全部完成后做 terminal local join，再清零 counter；但 Finalize 仍不是 token 级依赖，见 §9。

### 4.2 AscendC URMA W8A8 共享路径

```mermaid
flowchart TB
  subgraph ASC["AscendC URMA：ProcessShared（AIC/AIV0/AIV1 并发）"]
    R["PrepareDeviceRoutes / AivOnly<br/>reset flags · input quant · route exchange"] --> CO

    subgraph AIC["AIC"]
      G1["RunSharedGmm1<br/>M256 group<br/>gate N256 + up N256<br/>K=H 内部 L1/L0 双缓冲 + UnitFlag + FIX"]
      RG["RunCubeAndPrologue<br/>RoutedGmm1 / RoutedGmm2<br/>compute task schedule"]
      G2["RunSharedGmm2<br/>wait sharedActivationDone[group]<br/>M256 group × N256, K=I_s"]
      G1 -->|"per-tile sharedGmm1Done[groupTile]<br/>FIX 异步 drain 后发布"| RG
      RG -->|"wait AIV0 RoutedPrologueReleased"| G2
    end

    subgraph AIV1["AIV1"]
      CO["RunCooperativeAiv1<br/>高优先级：Pack / Dispatch / RoutedActivation / Reorder / Combine"]
      SA["SharedActivationState.TryOne<br/>低优先级轮询：M128 slice × N256<br/>内部 sub 64×N256<br/>clamp → SwiGLU → BF16 → MXFP8"]
      CO -->|"无进度时"| SA
    end

    G1 -->|"sharedGmm1Done<br/>per (group,tile)"| SA
    SA -->|"AtomicAdd sharedActivationDone[group]"| G2

    subgraph RED["AIV0/AIV1 Reduce"]
      RS["ReduceGeneric<FuseShared=true><br/>per token route deps<br/>per M256 group wait sharedRoutedOutput[group]==H/256<br/>FP32 routed + shared → BF16 y"]
    end

    G2 -->|"AtomicAdd sharedRoutedOutput[group] 每 tile +1"| RS
    CO --> RS
  end
```

对照要点：

- AscendC 的 `SharedGmm1` 与 `SharedGmm2` 都从 **AIC** 发起，但 `SharedActivation` 在 **AIV1** 上异步轮询消费 `sharedGmm1Done`，不占 AIC/AIV0 的 AIV0 routed activation 串行链。
- `SharedGmm2` 的完成不是靠全局 barrier，而是通过 `sharedRoutedOutput[group]` per-group counter 直接喂给 `Reduce`，在 token 级别与 routed 归约重叠。
- `SharedGmm1` 的完成是 per-tile `sharedGmm1Done`，因此 `SharedActivation` 可以在 GMM1 还在算后续 tile 时就开始消费已完成的 tile。
- AscendC 的 routed GMM 结果通过 paired-UB FIX（`StoreUb`，BF16 prequant 到 paired AIV1 UB）/ `RoutedFixChannel` / completion cursor 在 AIC 与配对 AIV1 之间传递，`SharedGmm2` 和 routed compute 共享 Cube 资源但通过 `RoutedPrologueReleased` / 资源释放点衔接；没有 `fused.py` 中这种全核 barrier（当前 `fused.py` 仅剩 barrier 0/2 和 terminal join barrier 5）。

---

## 5. 数值与实现细节上的残余差异

1. **SwiGLU 公式实现**
   - `fused.py`：direct-UB 路径先把 UB 里的 FP32 gate/up 做 `.to(tl.bfloat16).to(tl.float32)`（显式 BF16 round），再 `clamp`（gate 上界、up 双向），`neg_gate = clip(-gate, -80, 80)`，`s = gate / (1 + exp(neg_gate)) * up`；type1 再乘 route weight（在 quant 前），随后 BF16 round + MXFP8 quant。
   - AscendC URMA（W8A8 shared）：`RunSwiGLU<..., SeparateSigmoid=true>` 直接 `Exp(-gate)`，然后 `sigmoid = 1/denominator; s = gate * sigmoid * up`；没有 ±80 截断，且乘法顺序是 `(1/den) * gate * up` 而不是 `gate / den * up`。
   - 两者都在 activation 后做 BF16 round / MX quant，但普通范围结果接近而非逐位一致；若要求与 AscendC 强对齐，应去掉 `-80/80` clip 或对齐算子顺序（同时保留 `clamp`、BF16 round、MX 量化边界）。

2. **MXFP8 量化路径**
   - AscendC `MxQuant`：先取 BF16 指数位做 `ReduceMaxWithDataBlock`，`ComputeMxScale` 用指数差生成 E8M0 与 reciprocal BF16 scale，`QuantizeMxFp8Data` 在 BF16 中乘 reciprocalScale，再 `CAST_RINT + SAT` 转 FP8；对零块/特殊指数有单独处理（`FP8_NAN_EXPONENT`、`SPECIAL_EXPONENT_THRESHOLD`）。
   - `fused.py`：在 AIV 上显式 FP32 `amax = max(abs(group))`，`e = floor(log2(amax)) - 8`，`q = groups * exp2(-e)`，再 `clamp(±448)` 转 FP8；零块 `e=-127`。shared/routed activation 都在 UB 子块上按 32 元素 group 做同一逻辑。
   - 常规有限值应一致，但**NaN/Inf/极小值/scale=0 的边界行为及饱和处理**建议单独构造测试锚定。

3. **输入量化**
   - `fused.py` 的 `_fused_input_quant` 用 `QBM=8, BH=64`，每个 task 直接写独立 `x_fp8_ws/x_sf_ws`，没有 AscendC 的 quant communication-record 打包，也没有 MTE 主路径的 `PrepareSharedExpertInput` 双缓冲拆分拷贝。
   - `fused.py` routed 与 shared 共用同一份 `x_fp8_ws/x_sf_ws`；AscendC MTE 路径的 shared input 是从通信记录额外拆出的独立 buffer，URMA W8A8 路径则不拆，直接读 `x/xScale`。这是布局路径差异，不影响数学结果。

4. **共享权重布局与 direct-UB 约束**
   - AscendC URMA：原始 ND `[N,K]` 直接按 column-major `[K,N]` 加载，scale `[N, ceil(K/64), 2]` 直接匹配 SB 布局，无需转置。
   - `fused.py`：host 准备时已转成 `[S,K,N]` 和 N-major `[S,N,K/32]`；`I_s` 不足 64 时额外生成 `pad_w2`/`pad_w2_scale`，kernel 使用 `pad_k`/`pad_blocks`。这是 host 预处理代价和额外内存，非 kernel 数学差异。
   - 当前 GMM1 走 direct-UB：Cube 需要把 FP32 gate/up 通过 `ext.fixpipe` 以 `NO_QUANT + ROW_SPLIT` 写到 paired AIV 的 UB（每个 block 只有一对 `[32,128]` FP32 UB slot）；shared 和 routed GMM1 顺序复用同一 slot，shared 使用 `[16,128]` 视图。host 仍保留 `shared_gate_up [S,B,2I_s]` 分配/传参且 `routed_out/gate_up/gmm2_out` alias，但 GMM1 已不再读写 GM `gate_up`；`routed_out` 的行 stride 保留 `ROUTED_STRIDE = max(2*I, H)` 供 GMM2 输出和 Combine 使用。
   - shared GMM2 的 K 轴要求 pad 到 64 的倍数：`pad_blocks=ceil64(I_s)*2`、`pad_k=pad_blocks*32`；shared 权重/activation 输出按 padded 布局，GMM2 scale 的 padded 部分为 0。

5. **权重类型（type0/type1）与输入能力**
   - `fused.py`：`TOPK_WEIGHTS_TYPE==1` 在 routed activation 中 consume `recv_w` 并把 route weight 乘进 activation（BF16 round/MX quant 前）；type0 在 Finalize 中把 `returned` 转 FP32 后乘 `topk_weights`。`routed_scaling_factor` 在 Finalize 中对 routed 和 shared 合并后的 routed 部分乘；shared 不加权、不计 stats。
   - `fused.py` 支持 BF16 输入量化、type1 跳过 `packed_w/recv_w` 传输、kernel 内 `stats` 累加、单 kernel `S>1` 与独立 `I_s`；当前仅 W8A8，W4A8 通过离线 E2M1→E4M3 展开复用 W8A8；AscendC URMA `ProcessShared` 只覆盖 `S≤1`，BF16 shared / W4A8 shared 变体不在当前 Triton 路径。

---

## 6. 演进目标（2026-12-23 修订）

> 修订依据：当前 direct-UB 版已完成 GMM1→activation 的 L0C→UB fixpipe
> `ROW_SPLIT`（shared/routed 都去掉 GM `gate_up` 中转）、AIV0/AIV1 双核 activation、
> AIV1 `DispatchSend`/`CombineSend`、AIV0 routed/shared G2 serialize、Finalize 前
> 去全核 barrier（Finalize 与 Cube GMM2/SharedGmm2 并发），以及 SharedGmm2
> per-(s,mt) completion counter；剩余 `sync_block_all("all")` 仅 barrier 0
> （BF16 quant）、barrier 2（可选 parallel histogram）和 barrier 5（**terminal
> local join**，位于 Finalize 与 Cube 之后、reset 之前）。
> 目标仍是尽量按 AscendC URMA 结构与写法实现：对齐角色分工、协作 AIV1 loop、
> 逻辑 task/ownership、per-tile/per-group/per-token flag/counter、SyncAll 位置与
> stage 命名；Triton 只替换物理执行原语，不以短期性能为由保留与 AscendC 架构
> 相悖的串行链。Triton 暂缺原语（如 AIV1 `ADD`）用等价协议模拟并记录到
> `megamoe_triton_known_issues.md`，继续向对齐方案收敛。

### 6.0 已落地基线（不再重复作为待办）

- 单次 forward 单个 `_fused_megamoe_kernel`；host 热路径无设备读取/辅助 kernel。
- Direct-UB：routed/shared GMM1 都在 Cube 内 dual `tl.dot_scaled`，经
  `_fixpipe_f322f32`（NO_QUANT + `ROW_SPLIT`）把 FP32 gate/up 写入 paired
  AIV0/AIV1 UB；两个 AIV 子核各处理一半行，完成 BF16 round + SwiGLU + MXFP8
  quant。AIV1 不能直接 `ADD` counter，采用 `SET seq` → AIV0 `wait + ADD + ack`
  relay。
- Metadata/Pack/Dispatch：`META_SLOT` 已改用 `dl.wait` + `consume_token`；
  `TABLE_SRC/DST_READY`、`SCATTER_READY`、`PACK_READY` 全部事件化；barrier 1/3
  已移除；Pack self 行直写 `recv_*`；type0 跳过 `packed_w/recv_w`；AIV1 负责
  `DispatchSend`（UDMA `putmem_nbi_lowlevel`）。
- Combine/Finalize：AIV0 做 RoutedGmm2 serialize（G2 counter）后做 SharedGmm2
  serialize（`SHARED_OUT_BASE` counter）；AIV1 按 mblock 等 G2 counter 流式
  UDMA/self copy 并发布 `SELF_COMBINE_SLOT`；Finalize 等 self/peer combine flag，
  并在 task 内按 `(s,b//32)` 等 `SHARED_OUT_BASE` completion 后计算，且与 Cube
  GMM2/SharedGmm2 并发；`barrier 5` 是 terminal local join，之后分布式 reset
  `pipe_flags`。
- 同步语义按 §8：`sync_block_all("all")` ≈ `SyncAll<false>`，
  `sync_block_all("all_vector")` ≈ `SyncAll<true>`；URMA 主循环内部无 SyncAll，
  只在 route prepare 与终态 local join 处同步。

### 6.1 P0：角色/relay 与剩余结构串行点（影响最大）

1. **AIV1 协作循环：统一 Pack/Dispatch/Activation/Combine，移除阶段化 scope 串行**
   - 目标：按 AscendC `RunCooperativeAiv1` 单循环组织 AIV1：有界 quantum
     `PackOneRound` → `TryDispatch` → `ConsumeIssuedReorders` → `TryCombine`
     → 低优先级 `SharedActivationState.TryOne`，并承接 routed
     `RunActivation`/`RunReadyActivationTile`；AIV0 对齐 route summary/paired
     prologue/`ReduceGeneric<FuseShared>` 或最小化 relay 角色。
   - 当前 Triton 虽然 AIV1 已负责 Dispatch/Combine、两个 AIV 都参与 activation，
     但 AIV1 仍按 scope 先 `DispatchSend`、再 `SharedActivation`、再
     `RoutedActivation`、再 `CombineSend`；shared activation epilogue 必须等 AIV1
     的 dispatch scope 结束才能消费 shared UB。目标是把这些工作放进同一轮询
     循环，使 Pack/Dispatch/Activation/Combine 真正按 per-CV/per-tile 流式交错。
   - AIV1 `ADD` 无效的平台约束需要用 `SET` 序列号/ack 或协调者归并模拟 counter；
     当前 AIV1→AIV0→AIV1 的 per-tile ack 往返位于 activation 关键路径，优化方向
     是批量化或改为 AscendC 式 completion/owner 协议，并验证无死锁。
   - 验收：target `s1_fp8_b16_clamp10` 与 smoke S=1/2 正确性、repeatability、
     单 kernel profiler；用 combine/shared activation 启动时间与 Phase D 时长做 A/B。

2. **解除 single UB slot 对 SharedGmm1 → SharedActivation → RoutedGmm1 的耦合**
   - 当前 shared/routed GMM1 共用同一对 `[32,128]` FP32 UB slot；`_fused_shared_gmm1_swiglu_quant_cube`
     在 scope 末尾等待 `SHARED_UB_FREE_EVENT`，因此 Cube 必须等 shared activation
     消费完最后一个 tile 才能进入 RoutedGmm1；而 shared activation 在 AIV1 上又排在
     DispatchSend 之后，形成 `Dispatch → SharedActivation → RoutedGmm1` 串行链。
   - 目标：用 UB 双缓冲（shared/routed 独立 slot 或 per-tile free credits）或更细的
     per-tile done/consume 协议，对齐 AscendC `sharedGmm1Done[groupTile]` +
     `SharedActivationState.TryOne` 的异步消费；确保 `SharedGmm1` 可与
     metadata/Pack/Dispatch 持续重叠，且不再阻塞 RoutedGmm1 Cube 启动。
   - 可评估保持 direct-UB 的同时改为双缓冲；若受 UB/编译器约束，再考虑与
     AscendC shared GM 输出路径对齐，但需保证 routed 侧 direct-UB 收益不回退。

3. **Finalize / SharedGmm2 / Combine 对齐 `ReduceGeneric<FuseShared>`（per-token 依赖）**
   - 当前 Finalize 前已无全核 barrier，且等待 `SHARED_OUT_BASE` per-(s,mt) counter，
     这是进步；但 Finalize 在循环开始前等所有 peer combine flag 与 self combine
     slot，属于“全部 combine 完成”的粗粒度门槛；SharedGmm2 completion 还要经
     AIV0 `_fused_shared_gmm2_serialize` 在全部 RoutedGmm2 serialize 之后转发，
     而不是 Cube 直接 per-group atomic。
   - 目标：按 AscendC `ReduceGeneric<FuseShared>` 做 per-token routed 依赖检查、
     shared 所属 M256 group 等 `sharedRoutedOutput[group] == H/256`，让 Finalize
     按 token/group 与 Combine/SharedGmm2 重叠；保留 `barrier 5` 作为 terminal
     local join（对齐 `TraceLocalSync(3)`）和 reset 边界，不再增加新的全核 barrier。
   - **实现约束**：直接照搬“每个 finalize worker 各自 `dl.wait` 本地 flag”会回退
     （历史实测 8–15 us），需按 AscendC 的 per-token 依赖扫描/group owner/单协调者
     或等价低开销协议实现；self-return 可评估对齐 AscendC 由 GMM2/paired UB 直接写，
     避免 AIV1 self combine copy。

4. **收口剩余 barrier 0/2 与 reset 时机**
   - `barrier 0`（BF16 quant）和 `barrier 2`（可选 histogram）目前仍是全核
     `sync_block_all("all")`；目标对齐 AscendC `PrepareDeviceRoutes` 的 AIV 阶段
     边界（可用 `all_vector` ≈ `SyncAll<true>` 或 local flags 软件 barrier），只在
     确需 MIX 边界时保留 `all`；small shape 上 `all_vector` 的性能作为实现调优，
     而非退回额外全核 barrier。
   - AscendC 在 route prepare 开头由 AIV reset flags 并 `SyncAll #1`；当前 Triton
     在 terminal join（barrier 5）后分布式 reset `pipe_flags`，依赖同 stream 的下一次
     launch 看到清零。需记录两者时序差异并确认所有 counter/relay/epoch slot 的初始化
     都受控。

### 6.2 P1：计算粒度、任务归属与通信流水

4. **URMA 式任务归属与 group phase 旋转**
   - 将 `task_id % GRID` 的简单轮询替换为全局 tile ownership cursor +
     group phase/反向 residue 旋转（SharedGmm1 反向、SharedGmm2 正向），避免
     `gcd(tiles_per_group, GRID)` 共振和 group 首尾核负载失衡；同时在保留
     direct-UB fixpipe 的前提下对齐 per-tile done/consume 协议（当前已改为
     block-local `SHARED_UB_READY/FREE`、`UB_READY/FREE` + AIV1 seq/ack relay，
     但仍缺少 AscendC `sharedGmm1Done`/`activationDone` 的 GM 级可见完成语义，
     并且 event id 按 tile 复用）。
   - 验收：小 B、偏斜/空专家、多 S/独立 `I_s` 下负载均衡与尾延迟改善；
     事件/计数数量受控。

5. **Task/tile 逻辑对齐 AscendC（物理 tile 可按编译器约束降级）**
   - 对齐 `SharedTaskCount/SharedTaskAt/SharedOwnedTasks` 与
     `SharedTaskCount = ceil(B/256) * (I_s/256) * 2`（gate/up 各一个 N256
     logical projection；target B=16、I_s=2304 仍为 18 个 tasks）；
     `SharedGmm1` = M256 group/N256 projection/K=H，`SharedActivation` = M128
     slice × N256（内部 64 行子块），`SharedGmm2` = M256 group/N256 tile/K=I_s；
     完成 flag 为 `sharedGmm1Done[groupTile]` / `sharedActivationDone[group]` /
     `sharedRoutedOutput[group]`。
   - Triton 物理 `tl.dot_scaled` tile 可以在一个 AscendC logical task/group 内
     拆成更小 M/N 子块（UB/L1/编译器约束），但 task 数、ownership、flag/counter
     语义和调用结构必须与 AscendC 对齐；不能用“小 B 保持 M32×N128 任务形状”
     改变逻辑 task 表。Routed GMM 同步对齐 `FirstOwnedGroupTile` +
     `RoutedOwnerResidue`（Gmm1 反向、Gmm2 正向）和 `DeferredOutput` 延迟一拍
     FIX 完成发布。

6. **Pack/Dispatch/Combine 对齐 AscendC CooperativePeer**
   - 用 `PackOneRound`（virtual round 串联每 target 一个 CV、按
     `PackPartitionBegin` 均分 rows、`PackReadyFlag(peer,cv)` 完成行数计数、
     self 行直接写 receive buffer、`kPackStartupRounds=1`）替代当前 event-driven
     但粒度为 `(bucket, hidden_tile)` 的整 bucket 等待；当前已移除 barrier 3 且
     self 直写 `recv_*`，下一步是把 Pack/Dispatch 按 per-CV/per-row chunk 流式化并
     放入 AIV1 协作循环，而不是退回 phase barrier。
   - Dispatch/Combine 对齐 `CooperativePeer::TryDispatch/TryCombine`、
     per peer/CV chunks、`dispatchReady[peer,chunk]` epoch、`combineReady`/
     `gmm2Done` fragment flags、`DirectReorderWork`/`ConsumeIssuedReorders`；
     当前已有 AIV1 的 per-src/per-mblock 流式 `CombineSend` 与 `SELF_COMBINE_SLOT`，
     但仍缺少 direct reorder / self-return 直写和 per-CV/row dispatch 粒度；
     多 QP/rail/gateway/ring credit 按 AscendC URMA EP16/EP32 路径在后续阶段对齐。
   - 已验证不要回退：小容量 scatter 保持按 bucket 标量扫描，大容量
     （`B_cap*K > 256`）保持 `tl.cumsum` 并行 scatter；不要改用小容量并行
     cumsum/二维前缀 scatter/单核串行 scatter（分别回退约 0.3–1 ms）。

### 6.3 P2：容量、目标集群与数值对齐

7. **EP16/EP32 真机与容量演进**
   - 当前仅在 EP4 验证；P32 `B=16384` 只是 CPU 容量验证。下一步需真实
     EP16/EP32（跨节点 UDMA/RoCE、多 QP、rail/gateway）验证；超过
     full-buffer 容量阈值时引入 per-MBlock ring/credit 与分层缓冲（不是 WAVE）。
8. **W4A8/能力面**
   - 官方 DSV4.1 routed FP4 + shared FP8 已由离线 E2M1→E4M3 展开支持；
     原生 E2M1 混合 MX lowering 可用后再接原生 W4A8 变体。`topk_idx=-1` mask、
     combine 量化、BF16 shared、动态权重/view、timer/ACL Graph/公开 backend
     等按产品需求排期，且都必须并入单融合 kernel。
9. **数值逐位对齐（可选/按验收需要）**
   - SwiGLU 的 ±80 clip 与 `gate/den*up` 顺序、MX 量化 NaN/Inf/极小值/scale=0
     边界与 AscendC 不完全逐位一致；若产品要求 bitwise 对齐，按 Anchored
     golden 逐项对拍，否则保持当前精度契约并补充边界测试。

### 6.4 明确不纳入 / 迁移期约束

- **不引入 MTE A8W8 WAVE 编排**（理由见 §7）；保持 URMA 式事件驱动 + 连续专家流水。
- **不退回 GM `gate_up` 中转**：当前 direct-UB（`_fixpipe_f322f32` + `ROW_SPLIT`）
  已去掉 routed/shared GMM1 的 GM 往返，后续若解决 single UB slot 耦合，应优先
  采用双缓冲/独立 slot/per-tile credit，而不是恢复 GM gate_up；`shared_gate_up`
  和 `routed_out` 的遗留分配/stride 在清理前需保持兼容。
- 不把 finalize 简单换成 per-worker 本地 `dl.wait` flag（实测回退）；应实现
  AscendC `ReduceGeneric<FuseShared>` 的 per-token/group 依赖扫描或等价低开销
  协议。当前 barrier 5 已移到 terminal join（不再在 finalize 之前），只用于
  finalize/Cube 全局完成确认与 reset，不能重新作为 finalize 前置屏障。
- 当前 AIV0/AIV1 都参与 activation 的 half-row 处理，AIV0 还做 relay `ADD`；
  目标不是简单交换两段顺序，而是按 AscendC 把 Pack/Dispatch/Activation/Combine
  收敛到 AIV1 协作循环并把 SharedActivation 降为低优先级轮询，同时解决 AIV1
  `ADD` 无效带来的 relay 开销。
- 不重新加入 barrier 4；保留本地 dispatch-ready + remote epoch flag 的 acquire
  链，同时按 §8 对齐 `SyncAll` 语义位置（route prepare 两次边界 + 终态 join）。
- 不牺牲单 kernel 门禁、不做 host 热路径设备读取/辅助 kernel；M1/M2 multi-kernel
  仅作调试脚手架。Triton 平台暂缺原语（AIV1 `ADD`、paired-UB FIX mailbox 的
  AIV1-only/异步 completion 语义、双缓冲 UB credit 等）用等价逻辑协议模拟并
  记录到 `megamoe_triton_known_issues.md`，不以平台差异为由保留与 AscendC 架构
  不一致的 phase/串行链。

---

## 7. 关于 WAVE 编排的结论

**结论：当前 Triton 走 URMA 写法，不建议引入 AscendC MTE 主路径的 WAVE 编排；保持并完善 URMA 式“细粒度事件驱动 + 连续专家流水”更合适。**

WAVE 不是 AscendC 的通用最优结构，而是 MTE 主路径的实现选择；URMA 路径本身不使用 WAVE：

| 维度 | AscendC MTE A8W8 Wave | AscendC URMA（`ProcessRouted` / `ProcessShared`） | 当前 Triton |
|---|---|---|---|
| 编排单位 | `mGroupsPerWave_` 个 M256 group 为一个 wave；`DispatchNextWave` / `ProcessGmm1Wave` / `ProcessGmm2Wave` / `ProcessCombineExperts` 按 wave 滚动 | 无 WAVE；host 规划的 `ComputeBatchTask` 按 expert batch 交错 GMM1/GMM2，设备侧连续执行 | 无 WAVE；按 core-mode scope + direct-UB ready/free + per-MBlock/per-src counter 推进（barrier 5 仅 terminal join） |
| 通信模型 | MTE + packetized Combine / ROCE gateway，需要把 Dispatch/Combine 切成有界 batch | 每 peer UDMA/QP，按 CV/WQE 完成 + per-fragment/group/token flag 推进 | 每 peer `putmem_nbi_lowlevel(UDMA)` + quiet + notify，per-src / per-MBlock `dl.wait`；AIV1 负责 Dispatch/Combine |
| 依赖发布 | wave 边界 + 各 stage 内部 flag；依赖较粗，配合 bounded lookahead（W0/W1） | `packReady`、`dispatchReady`、`inputScaleDone`、`activationDone`、`gmm2Done`、`sharedGmm1Done`、`sharedActivationDone`、`sharedRoutedOutput` 等细粒度计数；`RunCooperativeAiv1` 单循环轮询 Pack/Dispatch/Reorder/Combine/SharedActivation | direct-UB `UB_READY/FREE` 与 `SHARED_UB_READY/FREE`、AIV1→AIV0 relay seq/ack、mblock activation/G2/shared_out 计数器、`TABLE/SCATTER/PACK_READY` epoch、per-peer combine flag |
| 负载均衡 | wave 内 group 切分，配合 `startBlockIdx_` 处理 core 共振 | `FirstOwnedGroupTile`/group phase 旋转 + 全局 tile ownership，跨专家连续分配 | 当前仍为 `task_id % GRID`，可继续换成 URMA 式 ownership cursor |
| 共享专家位置 | shared GMM1 在进入 wave 前，shared GMM2 在 routed 之后单独 tail | SharedGmm1 与 route/pack 并发；SharedActivation 在 AIV1 协作循环中低位轮询；SharedAdd 融进 Reduce | SharedGmm1 在 Phase A（direct-UB，与 metadata/Pack 重叠）；SharedActivation 在 Phase C 后由 AIV0/AIV1 各处理半行；SharedGmm2 在 RoutedGmm2 之后经 AIV0 serialize 发布计数；Finalize 无前置全核 barrier |

不建议引入 WAVE 的具体原因：

1. **会重新收粗已经细粒度的依赖边界**
   WAVE 语义天然要求“本 wave 的 Dispatch 完成 / 本轮 GMM1 完成 / 本轮 GMM2 完成 / 本轮 Combine 完成”形成滚动边界。当前 `fused.py` 已用 direct-UB ready/free、`TABLE/SCATTER/PACK_READY` epoch、per-MBlock activation/G2/shared_out counter 和 per-peer combine flag 表达细粒度依赖，引入 WAVE 会把细粒度等待重新收粗，在小 B、稀疏/偏斜路由以及 shared expert 并发时容易造成 core 间木桶效应。

2. **URMA 通信不需要按 wave 批处理**
   URMA 的 Pack/Dispatch/Combine 按 peer/CV 的 WQE 和完成信号推进，`RunCooperativeAiv1` 每轮可以只做一次 Pack 配额 / 一个 Dispatch CV / 一个 Reorder / 一个 Combine / 一个 SharedActivation，不需要先把一批 expert 划成 wave 才能与通信重叠。Triton 目前也是按源 rank/mblock 流式 `CombineSend`，加 WAVE 反而要额外维护 wave→chunk/peer 映射。

3. **当前 Triton 是 full-capacity 缓冲，没有 wave 级 workspace 回收压力**
   现在 `recv_x/recv_sf/returned/packed_*` 均为全量分配；WAVE 原本的一大收益是配合有限 ring/wave buffer 控制复用范围。若后续为大 B/HBM 做 ring staging，AscendC URMA 已有 `gmm2RingCvs`、`activationRingGroups` 这类 per-MBlock/per-CV credit 可借鉴，比 coarse WAVE 更适合 URMA；Triton 应做 per-MBlock ring credit，而不是 WAVE。

4. **当前应该补的是 URMA 化细粒度流水，而不是 WAVE**
   - 按 §6 修订目标，先消除当前剩余结构串行点：
     - 解除 single UB slot 对 `SharedGmm1 → SharedActivation → RoutedGmm1` 的耦合：当前 `_fused_shared_gmm1_swiglu_quant_cube` 在 scope 末尾等 `SHARED_UB_FREE_EVENT`，且 shared activation 在 AIV1 上排在 `DispatchSend` 之后；目标用双缓冲/独立 slot/per-tile credit，让 `SharedActivation` 由 AIV1 协作循环低位异步消费，且不阻塞 `RoutedGmm1`；
     - Pack/Dispatch 已有事件化 `SCATTER_READY`/`PACK_READY`（barrier 3 已移除），下一步改为 per-CV/per-row chunk 流式等待，并放入 AIV1 协作循环；
     - `SharedGmm2` 当前经 Cube `SHARED_G2_EVENT=10` → AIV0 `_fused_shared_gmm2_serialize` 发布 `SHARED_OUT_BASE` per-(s,mt) counter，Finalize 已无前置全核 barrier并按 M32 block 等待；目标对齐 AscendC 的 per-M256-group `sharedRoutedOutput` + `ReduceGeneric<FuseShared>` per-token 依赖，去掉 AIV0 serialize 对 shared completion 的转发阻塞，避开 per-worker 本地 flag 轮询的回退。
   - 采用 AscendC URMA 的 host-planned `ComputeBatchTask` 交错 GMM1/GMM2，或设备侧按 fragment/mblock ready 队列做 lookahead，而不是 wave 切分；当前 Cube 仍是 `RoutedGmm1 → RoutedGmm2 → SharedGmm2` 顺序。
   - 把 `AIV1` 从“先 DispatchSend scope、再 activation、再 CombineSend”的 stage 串行扩展为 URMA 式协作循环（Pack / Dispatch / Reorder / Combine / SharedActivation 的优先级轮询），并处理 AIV1 `ADD` 无效带来的 relay 开销。
   - 任务分配改为 URMA 式全局 tile ownership + group phase 旋转，替代 `task_id % GRID`；tile 大小按 B/shape 自适应（大 B 才增大 M/N，小 B 保留 Cube 占用）。

**例外**：未来若 Triton 切到 MTE/RoCE packetized 或 EP32 分层 gateway 传输，或明确需要按 wave 回收有限的片上/对称缓冲窗口，wave 式批处理才可能有意义。当前 URMA `putmem_nbi + quiet + notify + dl.wait` 通信模型下，WAVE 是额外粗粒度调度层，收益小、复杂度高。

---

## 8. AscendC SyncAll 与 Triton `sync_block_all` 的对应关系

### 8.1 语义对应

- AscendC `SyncAll<false>()`：本地 MIX 全核屏障，AIC + AIV 全部参与（AIC 通过 intra-block 等待两个 AIV，再做 FFTS 跨 AIC 同步后放行 AIV）。
- AscendC `SyncAll<true>()`：**AIV-only** 屏障，只同步所有 AIV，AIC 不参与。
- Triton `ext.sync_block_all("all", event)` ↔ **`SyncAll<false>()`**（AIC + AIV 全本地）。
- Triton `ext.sync_block_all("all_vector", event)` ↔ **`SyncAll<true>()`**（仅 AIV 全向量核同步）。
- 当前 direct-UB 版只使用 barrier 0（BF16 input quant）、barrier 2（可选
  parallel histogram）和 barrier 5（所有 Finalize 与 Cube GMM2/SharedGmm2 完成后的
  **terminal local join**，随后才 reset `pipe_flags`）；这些 barrier 仍全部是
  `"all"`，尚未使用 `"all_vector"`。barrier 1/3 已移除，Finalize 前已无全核
  barrier；`all_vector` 是 Triton 已有的 AIV-only 同步能力，语义上 ≈
  `SyncAll<true>`，但当前实现未使用。

> API 参考：`~/triton/triton-ascend`（`third_party/ascend/AscendNPU-IR/docs/source/zh_cn/developer_guide/conversion/triton_interface.md`、
> `docs/zh/python-api/_ascend_constraints.py`、`third_party/ascend/language/cann/extension/core.py`）。
> `extension.sync_block_all(mode, event_id)` 支持 `mode ∈ {"all_cube", "all_vector", "all", "all_sub_vector"}`，
> `event_id ∈ [0, 15]`；其中 `all` 同步 Cube+Vector 全部核，`all_vector` 同步所有 Vector 核，`all_cube` 同步所有 Cube 核，
> `all_sub_vector` 同步子 Vector 核。使用 Ascend 亲和同步 API 时需设置 `disable_auto_inject_block_sync=True`。
> 文档中 `all_sub_vector` 存在，但当前 `TritonToHIVM` 的 `sync_block_all` 转换只显式处理 `all_cube` / `all_vector` / `all`，后续若使用需先验证编译器支持。

### 8.2 AscendC 中的 SyncAll 位置

| AscendC 位置 | 类型 | 作用 |
|---|---|---|
| `mega_moe_urma/stage/mega_moe_route_prepare.hpp:543` `PrepareDeviceRoutes` SyncAll #1 | `SyncAll<false>` | 等 AIV 完成 flag reset、输入量化/反量化、`RouteOwnedExperts` 本地计数/路由 |
| `route_prepare.hpp:551` SyncAll #2 | `SyncAll<false>` | 等 leader 写完 `RouteExpertPrefix`，再允许 `RouteExchange` |
| `route_prepare.hpp:465-510` `PrepareDeviceRoutesAivOnly` | 无 SyncAll | 用 AIV-only 软件 barrier：`kLocalFlagAivRouteSync1` + `sync2`，避免阻塞 AIC 的 SharedGmm1 |
| `mega_moe_urma/mega_moe_urma.hpp:104` `TraceLocalSync(0U)`（`ProcessRouted`） | `SyncAll<false>` | 启动阶段 PublishPeerStart + 2 轮 startup Pack 后的本地 MIX join，然后三引擎分流；`ProcessShared` 没有这一步 |
| `mega_moe_urma/mega_moe_urma.hpp:148 / 272` `TraceLocalSync(3U)` | `SyncAll<false>` | Reduce/Quiet 之后的最终本地 join，随后写 epoch/返回 |
| `mega_moe_arch35.hpp:1263` / `mega_moe_wave_a8w8.hpp:1009` | `SyncAll<false>` | `ProcessInputPreparationStage` 后，AIC 等 AIV 完成输入准备再进 GMM |
| `mega_moe_arch35.hpp:1181` | `SyncAll<true>` | `decodeInputReady_` 下 quant owner 与 count owner 之间的 AIV-only 同步 |
| `mega_moe_arch35.hpp:1164` | `SyncAll<false>` | BF16 decode 专用：量化/打包后 AIC 才能做 early `SharedFp8Projection` |
| `mega_moe_arch35.hpp:1392/1394` / `mega_moe_wave_a8w8.hpp:976` | `SyncAll<true>` | routed stages + `ExportCompactExpertTokenCounts` 之后、shared GMM2/output 之前的 AIV-only join |
| `mega_moe_common/common/mega_moe_utils.hpp:677`（`CrossRankSyncInWorldSize`） | 内部 `SyncAll<true>` | 跨 rank 输出握手后的 AIV-only 本地同步 |

**URMA 的计算/通信主循环内部没有 SyncAll**：`RunSharedGmm1/2`、`RunCooperativeAiv1`、`ReduceGeneric` 靠 per-tile/group/token flag 和 counter 依赖推进；AscendC 只在 route prepare（2 次）、startup/final local join 使用 `SyncAll<false>`，MTE 主路径才额外使用 `SyncAll<true>` 做 AIV-only 子阶段屏障。

### 8.3 映射到 Triton 的 Phase 边界

> 当前行号（`fused.py`，HEAD `8fff1d8`）：barrier 0 = `1991`，barrier 2 = `2009`，
> barrier 5 = `2179`。barrier 1/3 已移除；下表中不再列 M6 历史的 barrier 1/3。

| Triton 位置 | 对应 AscendC 语义 | 说明 |
|---|---|---|
| `Phase 0` BF16 quant 后的 `sync_block_all("all", 0)`（`fused.py:1991`） | 最接近 URMA SyncAll #1（`route_prepare.hpp:543`）/ MTE input prep 后 `SyncAll<false>`（`arch35.hpp:1263`） | 覆盖输入量化后的边界；但 AscendC 还把 flag reset、`RouteOwnedExperts`、route prefix 等放在 SyncAll #1/#2 之间，Triton 的 `zero pipe_flags` 放在末尾 barrier 5 之后 |
| `Phase A` histogram 后的 `sync_block_all("all", 2)`（`fused.py:2009`） | 无单独 AscendC SyncAll 对应；最接近 `PrepareDeviceRoutesAivOnly` 的 AIV 软件 barrier（`kLocalFlagAivRouteSync1`）或 URMA SyncAll #1 内的计数阶段 | Triton 仅为 `PARALLEL_HISTOGRAM` 加全核屏障（即使只有 vector 工作）；AscendC 的 histogram/count 合并在 route prepare 阶段，不单独全核同步 |
| Finalize 内 self/peer combine flag 的 `dl.wait`（`_fused_finalize` `fused.py:1175-1208` 附近） | 对应 `CrossRankSyncInWorldSize` 的跨 rank 握手部分（`mega_moe_utils.hpp` + 其中 `SyncAll<true>`） | Triton 先等 `SELF_COMBINE_SLOT` 与 per-peer `FLAG_COMBINE`（`dl.wait acquire` + consume）；AscendC 握手后还会做 AIV-only `SyncAll<true>`，Triton 当前没有这层本地 AIV 屏障 |
| Finalize 内 `SHARED_OUT_BASE` 的 per-task `dl.wait`（`fused.py:1228-1245` 附近） | 对应 URMA `ReduceGeneric<FuseShared>` 中按 token/group 等 `sharedRoutedOutput[group] == H/256` 的依赖（不是 SyncAll） | Triton 每个 `(task,s)` 等 AIV0 `_fused_shared_gmm2_serialize` 发布的 `SHARED_OUT_BASE+s*m_tiles+(b//32)` 达到 `n_tiles_h=cdiv(H,128)`；粒度是 M32 block，且所有 routed combine flag 已在 finalize 开头等待，兼容性更粗 |
| `Phase H` Finalize 后 / Kernel 末尾 `sync_block_all("all", 5)`（`fused.py:2179`） | 对应 URMA 最终 `TraceLocalSync(3)`（`mega_moe_urma.hpp:148/272`），但执行位置/后续动作不同 | 当前 barrier 5 位于所有 Finalize 与 Cube GMM2/SharedGmm2 完成之后，是 **terminal local join**；之后所有 AIV 分布式 reset `pipe_flags`。它不再是 Finalize 前置屏障；AscendC 在 Reduce/Quiet 后 local join，再写 epoch/返回 |
| `Phase H` 结束 / reset 之后 | 对应 AscendC route prepare 开头 `ResetInvocationFlags` + SyncAll #1 | Triton reset 放在 terminal join 之后而不是下一轮 route prepare 开头，依赖同 stream 的 launch 顺序保证下一轮看到清零；需确认 relay/relay ack、pack/table/scatter epoch 与 shared/g2 计数 slot 全部覆盖 |

### 8.4 结论

- **Triton 具备两种同步语义**：`sync_block_all("all", event)` ≈ AscendC `SyncAll<false>()`，`sync_block_all("all_vector", event)` ≈ AscendC `SyncAll<true>()`。
- 当前 `fused.py` 只用 `"all"`，保留 barrier 0/2/5：barrier 5 已改为 terminal local join（≈ `TraceLocalSync(3)`）而非 Finalize 前置屏障；barrier 0/2 仍分别覆盖 BF16 quant 与可选 histogram，且同步了不参与该工作的 Cube 核。AscendC URMA 主循环内部没有 SyncAll，route prepare 的两次 SyncAll 与 DAG 信号/prologue/epoch 交接对应 Triton 的 metadata 事件 + `TABLE/SCATTER/PACK_READY` + `META_SLOT`。
- 后续收口 barrier 时，若只需要 AIV 边界，可用 `all_vector` 对应 `SyncAll<true>`（如 hist/route 子阶段）；但按 §6 的实测约束，small shape 上 `all_vector` 可能更慢，目标方向是用轻量 flag/counter/route prepare 协议替代粗粒度 `all`，同时保留 barrier 5 作为 terminal join/reset 边界，不重新引入 finalize 前置 barrier。

---

## 9. 当前 direct-UB 版（2026-12-23）与 AscendC 的差异复核

> 对象：`HEAD 8fff1d8` 的 `fused.py`（包含 `9413401 [DEV] archi (degration)` 与
> `0e55b2e [DEV] ext. gmm_swiglu_quant`）。当前实现有 `ext.scope(core_mode=...)`、
> `ext.sync_block_set/wait`、`sync_block_all("all", event)`，并已从旧的 GM `gate_up`
> 中转改为 direct fixpipe L0C→UB（`_fixpipe_f322f32` + `ROW_SPLIT`）。
> 主参考仍为 AscendC URMA W8A8 共享路径，并标注 MTE A8W8 差异。
>
> §1–§5 已按当前代码更新；本节汇总当前已对齐点、剩余差异和对齐优先级。

### 9.1 当前已对齐 / 相对旧版已改善（不要按旧 diff 重复回退）

1. **GMM1 → Activation 改为 direct-UB（Routed + Shared）**
   - `_fused_shared_gmm1_swiglu_quant_cube` 与 `_fused_gmm1_swiglu_quant_cube`
     都在 Cube 内做 dual `tl.dot_scaled`（同一 K-loop 共用 `x_tile/xs_tile`
     计算 gate/up 两个 FP32 累加器）。
   - 每个 tile 不再 store GM `gate_up`，而是调用
     `_fixpipe_f322f32(... dual_dst_mode=ROW_SPLIT)`（`NO_QUANT`、`NZ2ND`）把
     FP32 L0C 直接写到 paired AIV0/AIV1 的 UB（`ub_gate/ub_up [32,128]`；
     shared 使用 `[16,128]` subview）。routed/shared GMM1 通过
     `UB_READY_EVENT=8`/`UB_FREE_EVENT=9` 与 `SHARED_UB_READY_EVENT=12`/
     `SHARED_UB_FREE_EVENT=14` 做 block-local 交接，相关 scope 使用
     `disable_auto_sync=True` 手动管理生命周期。
   - AIV0 与 AIV1 都参与 activation（routed 每子核 32 行；shared 每子核 16 行），
     从 UB 读 FP32 后显式 `.to(bf16).to(fp32)`，完成 clamp、SwiGLU、BF16 round、
     MXFP8 quant，分别写 `act_fp8/act_sf` 或 `shared_act_fp8/shared_act_sf`。
     相比旧的 AIV0 单核 GM gate_up 读取 + 32×64 子块路径，GM 往返已消除，两个
     AIV 子核并行处理同一 tile 的行半区。

2. **Metadata → Scatter → Pack → Dispatch 事件驱动（barrier 1/3 已移除）**
   - `_fused_metadata` 仍由 `(pid==0, sub==0)` leader 做 count exchange/offset；
     count row 用 `putmem_nbi_lowlevel(... transport=UDMA)` + `quiet_lowlevel`
     + `dl.notify`，peer 等待用 `dl.wait(..., "sys", "acquire")` +
     `consume_token`。
   - `META_SLOT` 等待已从旧的 raw `sh.signal_wait_until` 改为
     `dl.wait` acquire + `consume_token(count_matrix)`。
   - `_fused_metadata_tables` 并行发布 `TABLE_SRC_READY`/`TABLE_DST_READY`；
     `_fused_metadata_scatter`（`B*K>256`，chunked `tl.cumsum`）与
     `_fused_metadata_scatter_bucket`（小容量 scalar scan）按 bucket 发布
     `SCATTER_READY`；`_fused_pack_ready_tiles` 等对应 scatter token，按
     `(bucket, hidden_tile)` 发布 `PACK_READY`；self 行直接写 `recv_x/recv_sf/
     recv_w`，remote 行写 `packed_*`；type0 跳过 `packed_w/recv_w`。
   - `DispatchSend` 已移到 **AIV1**：按 dst 等 `TABLE_DST_READY` 与该 dst 全部
     `(le, ht)` 的 `PACK_READY`，remote 用 `putmem_nbi_lowlevel(UDMA)` +
     `quiet_lowlevel` + `dl.notify(FLAG_DISPATCH)`，self 用
     `quiet_lowlevel(MTE)` + `signal_op(LOCAL_DISPATCH_SLOT)`；不再有 barrier 1/3。

3. **SharedGmm2 completion / Finalize 依赖部分对齐**
   - `_fused_shared_gmm2_cube` 每 tile 完成后 `sync_block_set("cube","vector",
     SHARED_G2_EVENT=10, PIPE_FIX, PIPE_MTE2)`；AIV0 的
     `_fused_shared_gmm2_serialize` 按相同 `(s,mt,nt)` task 顺序等待该事件，quiet MTE
     后 `ADD` `SHARED_OUT_BASE + s*m_tiles + mt`；Finalize 每个 task 对
     `(s, b//32)` 等该计数达到 `n_tiles_h=cdiv(H,128)`，再 consume `shared_out`
     并做 FP32 累加。
   - Finalize 前已无 `sync_block_all`：Finalize 等 `SELF_COMBINE_SLOT` 与所有 peer
     `FLAG_COMBINE`（acquire + token），然后与 Cube 的 `_fused_gmm2_cube` /
     `_fused_shared_gmm2_cube` 并发执行；`sync_block_all("all", 5)` 移到 Finalize
     与 Cube 全部完成之后，作为 terminal local join，随后分布式
     `_fused_zero_pipe_flags` reset `pipe_flags`。

4. **AIV1/AIV0 角色与 relay 协议**
   - 当前 AIV1：`DispatchSend`、activation 一半行、`CombineSend`；
     AIV0：metadata leader (pid0 sub0)、activation 一半行并做 relay `ADD` 聚合、
     `RoutedGmm2 serialize` 后接 `SharedGmm2 serialize`，两个 AIV 都参与 Finalize。
   - 由于平台 AIV1 的 `signal_op ADD` 无效，activation 采用 per-tile relay：
     AIV1 在 `SHARED_RELAY_BASE+pid` / `ROUTED_RELAY_BASE+pid` 上 `SET` 递增
     `relay_seq`，AIV0 `dl.wait(... waitValue=relay_seq)`（acquire）+ consume
     `pipe_flags` 后对实际 activation counter 做 `ADD`，再在 ack slot `SET`
     `relay_seq`；AIV1 wait ack 后才能释放 UB slot。buffer/config 已增加
     `PIPE_RELAY_SLOTS=128`、host `grid > PIPE_RELAY_SLOTS//2` 校验，以及
     `2*max_shared_mblocks`（shared activation + shared G2 completion）槽位。

5. **Metadata 并行化与资源规模**
   - `PARALLEL_HISTOGRAM`（`B_cap*K>=1024`）走 `_fused_metadata_hist_partial` +
     barrier 2；`PARALLEL_SCATTER`（`B_cap*K>256`）走 chunked cumsum；
     `_fused_metadata_tables` 并行生成 `all_bucket_offsets/send_dest_offsets`；
     `shared_act_fp8/sf` 按 `pad_k/pad_blocks`（64 对齐）分配并写入，保持 32 元素
     MX group 边界；host 对 `inter_s_pad` 不足生成 `pad_w2/pad_w2_scale`。

### 9.2 当前仍与 AscendC 未对齐的差异

#### A. Phase / SyncAll / 角色与结构串行点

1. **仍存在全核 barrier 0/2，reset 时机与 AscendC 不同**
   - `sync_block_all("all", 0)` 仅覆盖 BF16 input quant（vector 工作），但同步
     Cube；`sync_block_all("all", 2)` 仅为 vector histogram 的完成，也同步 Cube。
     当前仍全部使用 `"all"`，没有使用 `all_vector`（≈ `SyncAll<true>`）。
   - AscendC `PrepareDeviceRoutes` 把 input quant/dequant、flag reset、
     `RouteOwnedExperts` 等放在 **SyncAll #1** 内，leader prefix 后再 SyncAll #2；
     `PrepareDeviceRoutesAivOnly` 用 AIV-only 软件 barrier。当前 Triton 的
     `_fused_metadata` 仍是单 leader `(pid0,sub0)` 串行 count exchange/offset/
     send bucket 计算，其他 AIV 通过 `META_SLOT` token wait 后仅并行 tables/scatter/
     pack；没有 AscendC 的分布式 RouteOwnedExperts/route prefix 两级结构。
   - `sync_block_all("all", 5)` 现在是 terminal local join，语义上较接近 AscendC
     `TraceLocalSync(3)`；但 AscendC 在 route prepare 开头 reset sharedGmm1Done/
     sharedActivationDone/sharedRoutedOutput 等 flags 并 `SyncAll #1`，而 Triton 在
     terminal join 之后由所有 AIV 分布式 reset `pipe_flags`，依赖同 stream 的
     launch 顺序保证下一轮可见，且需要确认所有 relay/epoch/table/scatter/pack/
     activation/G2/shared_out slot 均覆盖。

2. **AIV1 仍是阶段化 scope，不是 AscendC `RunCooperativeAiv1` 单循环**
   - AscendC URMA 的 communication AIV1 在一个循环中按优先级执行有界 quantum
     `PackOneRound` → `TryDispatch` → `ConsumeIssuedReorders` → `TryCombine` →
     低优先级 `SharedActivationState.TryOne`；非通信 AIV1 由 `RunActivation`
     先做 scale gather 发布 `inputScaleDone`，再逐 tile activation 发布
     `activationDone`。
   - 当前 Triton AIV1 的源码顺序是：Phase A 只做 pack 份额；Phase C 单独
     `DispatchSend` scope；随后 `SharedActivation` epilogue（两个 AIV 都执行，但
     AIV1 必须先完成整个 DispatchSend scope 才能进入）；再 `RoutedActivation`
     epilogue；最后进入 `CombineSend` scope。AIV0 跳过 Phase C scope，但在 shared
     epilogue 中等待 AIV1 的 relay seq 后才能真正 `ADD` 并释放 shared UB。
   - 因此 Pack/Dispatch/SharedActivation/RoutedActivation/Combine 之间仍按阶段
     串行，而不是按 CV/tile 的交错；AIV1 没有 Reorder/`Projection`/shared
     activation 的同循环轮询。

3. **single UB slot 造成 `SharedGmm1 → SharedActivation → RoutedGmm1` 耦合**
   - 当前 shared/routed GMM1 共用 `bl.alloc` 的同一对 `[32,128]` FP32 UB
     (`ub_gate/ub_up`)；`_fused_shared_gmm1_swiglu_quant_cube` 在写下一个 tile 前
     等 `SHARED_UB_FREE_EVENT`，且在 scope 末尾（`tiles_done_s > 0`）再等一次
     `SHARED_UB_FREE_EVENT`。因此在 `S>0` 时，Cube 必须等 shared activation epilogue
     消费完最后一个 shared tile 才能退出 shared scope，进而才能进入
     `_fused_gmm1_swiglu_quant_cube`（RoutedGmm1）。
   - shared activation epilogue 位于 Phase C dispatch send scope 之后，故实际串行链
     是 `Pack → AIV1 DispatchSend → SharedActivation(含 AIV1→AIV0→AIV1 relay)
     → RoutedGmm1 Cube`；AscendC 中 shared GMM1 通过 GM `sharedGmm1Done[groupTile]`
     发布完成，AIV1 的 `SharedActivationState.TryOne` 以低优先级异步消费，
     Cube 不必等最后一次 shared activation 才离开 shared GMM1 / 进入 routed
     compute。这是当前与 AscendC 结构对齐的最大残差之一。
   - 单个 UB slot 也限制了 GMM1 tile 的流水深度：当前只允许一个 in-flight tile
     的 fixpipe→activation 交接（Cube 计算下一 tile 与 AIV 消费上一 tile 可部分
     重叠，但 fixpipe 必须等上一 tile free）。AscendC 的 paired-UB 路由路径有
     `RoutedFixChannel`/ring credit、AIV1 多 worker 并行消费，shared GMM 路径则写
     GM + per-tile done，可维持更深的 tile in-flight。

4. **Relay 位于 activation 关键路径且语义是软件模拟**
   - AIV1 `signal_op ADD` 无效，故每个 activation tile 都需要：
     AIV1 完成 rows → quiet MTE → `SET` done seq → AIV0 `dl.wait` exact seq →
     consume/quiet → `ADD` activation counter → `SET` ack → AIV1 `dl.wait` ack →
     both free UB。这个 per-tile AIV1→AIV0→AIV1 往返是 AscendC 没有的额外同步；
     AscendC AIV1 `RunActivation` 直接 `AtomicAdd(activationDone)`，shared
     `SharedActivationState` 直接 `AtomicAdd(sharedActivationDone)`。
   - relay slots 为 `ROUTED_RELAY_BASE` 与 `SHARED_RELAY_BASE` 各 `RELAY_SLOTS`
     （半区 done、半区 ack），`PIPE_RELAY_SLOTS=128` 并限制 `grid<=64`；`dl.wait`
     是针对 exact `waitValue` 的等值等待，每 tile seq+1 并依赖 ack 防止覆盖，正确
     性依赖严格的 per-block 串行顺序。若后续批次/多 tile 并发需扩展到 AscendC
     式 counter 或平台原生 `ADD`。

5. **Finalize / SharedGmm2 / Combine 依赖仍是粗粒度门槛**
   - Finalize 在进入 task 循环前已无全核 barrier，是一大改进；但它一次性等待
     `SELF_COMBINE_SLOT` 和**所有** peer `FLAG_COMBINE`，即等所有 routed combine
     完成后才开始任意 token/task，而 AscendC `ReduceGeneric<FuseShared>` 按 token
     等 route/combine 依赖，可在部分 token 就绪时就开始 `CAST_RINT`/输出。
   - SharedGmm2 completion 当前经 Cube `SHARED_G2_EVENT=10` → AIV0
     `_fused_shared_gmm2_serialize`（在 AIV0 完成全部 RoutedGmm2 serialize 之后才
     运行）→ `SHARED_OUT_BASE` per-(s,mt) counter；Finalize 对每个 `(task,s)` 等
     `SHARED_OUT_BASE+s*m_tiles+(b//32) == n_tiles_h`。AscendC 是 Cube
     `SharedOutputBackend<false>::Complete` 在 FIX drain 后直接
     `AtomicAdd(sharedRoutedOutput[group],1)`，Reduce 按 token 所属 M256 group
     等 `H/256`；当前 AIV0 serialize 串行链和 M32 block 粒度（而非 M256 group）
     都不一致，且 shared GMM2 完成计数要等 routed serialize 清空后才发布。
   - AIV1 `_fused_combine_send` 仍是 self copy / remote `putmem_nbi_lowlevel`；
     没有 AscendC `CooperativePeer::TryCombine` + `DirectReorderWork` 的 direct
     reorder/self-return 直写。当前 `ROUTED_STRIDE=max(2*I,H)` 若大于 `H`
     （`2I>H`），remote combine 走逐行 UDMA 循环（`ROW_STRIDE != H` 分支），比
     连续大块搬运多开销。

#### B. Compute pipeline / tile / ownership

6. **Cube 计算顺序没有 `ComputeBatchTask` GMM1/GMM2 交错**
   - 当前 Cube core-mode 的执行顺序是：
     `SharedGmm1（Phase A，S>0）→ RoutedGmm1（全部 expert）→ RoutedGmm2（全部
     expert）→ SharedGmm2（S>0）`。同一 AIC 不会在 GMM2 批次之间插入后继 GMM1
     批次，也没有 lookahead/batch 调度器。
   - AscendC URMA 用 host 规划的 `ComputeBatchTask` 交错 GMM1/GMM2 batch，并在
     `RunCubeAndPrologue` 中连续执行，`RunComputeFragment` 只按 fragment 等
     `inputScaleDone`/`activationDone`；MTE 路径用 wave 交错。当前 RoutedGmm1/2
     只通过 per-mblock counter 形成依赖，Cube 侧没有显式重复调度。

7. **GMM2 activation 等待仍使用 raw `sh.signal_wait_until`**
   - `_fused_gmm2_cube` 每个 `(g,nt,mt)` tile 前直接
     `sh.signal_wait_until(pipe_flags + mb*SIGNAL_STRIDE, CMP_EQ, n_tiles_act)`；
     `_fused_shared_gmm2_cube` 每个 `(s,mt,nt)` tile 前同样 raw wait
     `SHARED_BASE+s*m_tiles+mt == cdiv(I_S,TILE_BN)`。这两个路径没有
     `dl.wait(...,"sys","acquire")` + `consume_token` 依赖链。
   - 与之对比，metadata/pack/dispatch/combine/finalize 的 ready 等待已经统一到
     `dl.wait` + `consume_token`；AscendC 通过 `WaitComputeFlag`/
     `ReadGmByPassDCache`/FIX/mailbox 完成依赖。需要确认 raw wait 后的
     `act_fp8/act_sf`/`shared_act_fp8/sf` 读取在编译器和硬件的可见性/重排安全，
     最好与 AscendC 对齐为显式 acquire/token 或等价 fence。

8. **Tile 粒度、dual-dot 与 AscendC paired-UB FIX 的差异**
   - Shared：Triton `SharedGmm1/2` 均为 `M32 × N128`（`BK_G1=512/256/128/64`，
     `BK_S2=256/128/64`），Activation 是 `M32 × N128`（每个 AIV 16 行）；
     AscendC URMA 为 `M256 group × N256`（SharedActivation 逻辑 `M128 slice ×
     N256`，内部 64 行子块），要求 `I_s%256==0`。
   - Routed：Triton `M64 × N128`；AscendC `kComputeTileM=256`、
     `kComputeTileN=256`，GMM1 logical N=128 + paired gate/up。
   - Triton Gate/Up 在一个 K-loop 内共享 `x_tile/xs_tile` 做两个 `tl.dot_scaled`；
     AscendC SharedGmm1 是两次 `Projection`（gate N256、up N256），并在 CATLASS
     内部按 L1/L0 double-buffer/UnitFlag 执行。Triton 侧 `ext.compile_hint(
     "dot_pad_only_k")` + `tl.dot_scaled` 的具体 lowering 流水由编译器决定，
     没有显式 `L1/L0 double buffer`/`UnitFlag`/`TileCompletion` 延迟 drain 结构。
   - Direct-UB 精度/目标不同：Triton `_fixpipe_f322f32` 是 `NO_QUANT` FP32
     `ROW_SPLIT` 写 **AIV0 与 AIV1 两个 UB**，在 vector 侧显式 BF16 round；
     AscendC routed `StoreUb` 是 `QF322BF16_PRE` 写 **paired AIV1 UB**
     （`subBlockId=1U`，`dualDstCtl=0U`），AIV1 `RunActivation` 消费 BF16；Shared
     GMM1 在 AscendC 仍写 GM BF16 后由 AIV1 轮询。Triton shared/routed 共用同一
     UB slot 且都走 direct-UB，因此多核行拆分方式、BF16 舍入发生位置和中间
     存储都不同。

9. **任务分配仍是简单 round-robin，无 group phase/所有权旋转**
   - 各阶段均使用 `task_id % GRID == pid`（或 `for task in range(pid,total,
     GRID)`），没有 AscendC `FirstOwnedComputeTile(group*count,
     RoutedOwnerResidue(First, core, cubeCores))` 的 group phase 旋转、反向/正向
     residue 区分、`TileCompletion` 延迟等；SharedGmm1/Activation 顺序 `(s,nt,mt)`，
     SharedGmm2/Serialize 顺序 `(s,mt,nt)`，Routed 顺序 `(g,nt,mt)`。
   - 小 B、偏斜/空专家、多 S/独立 `I_s` 时 `task_id % GRID` 会产生 group 首尾核
     负载失衡和可预测的 core 共振，尚未实现 AscendC logical task 表
     `SharedTaskCount/SharedTaskAt/SharedOwnedTasks` 与 `FirstOwnedGroupTile`。

10. **SharedGmm2 / RoutedGmm2 完成路径仍是“event → AIV0 serialize”**
    - RoutedGmm2：Cube 每 tile `sync_block_set(G2_EVENT=13)`，AIV0
      `_fused_gmm2_serialize` wait + quiet + `ADD` `G2_BASE+mb`，AIV1 combine
      wait G2 counter；SharedGmm2：Cube 每 tile `sync_block_set(SHARED_G2_EVENT=10)`，
      AIV0 `_fused_shared_gmm2_serialize` wait + quiet + `ADD` `SHARED_OUT_BASE+
      s*m_tiles+mt`。所有 completion 都经 AIV0 一次中转，且 AIV0 按 routed
      serialize 全量完成后再处理 shared serialize。
    - AscendC 的 GMM2 paired-UB FIX 由 `RoutedCompletionConsumer`/`RoutedFixChannel`
      直接交给 AIV1（activation/reorder/combine），shared GMM2 completion 由 Cube
      直接对 GM `sharedRoutedOutput[group]` atomic；AIV0 主要做 coupled/route
      prologue/Reduce，不承担全局 completion relay 顺序链。

#### C. Metadata / Pack / Dispatch / Combine 协议

11. **Metadata 主链仍由单 leader 串行收口**
    - `_fused_metadata`（仅 `(pid==0) & (sub==0)`）负责 peer count exchange、
      `recv_counts/expert_offsets/source_offsets/send_counts/bucket_offsets/
      mblock_offsets/scratch` 的串行计算；其余 AIV 等 `META_SLOT` token 后并行
      `_fused_metadata_tables`（all_bucket_offsets/send_dest_offsets）和 scatter。
    - `PARALLEL_HISTOGRAM` 仅当 `B_cap*K>=1024` 时启用，且需要全核 barrier 2 +
      `hist_partial[GRID_V,E]`；AscendC `PrepareDeviceRoutes` 由 AIV workers 做
      `RouteOwnedExperts`，leader 做 `RouteExpertPrefix`，再经 SyncAll #1/#2 进入
      RouteExchange，没有这种单 leader 串行 count/offset 主链。

12. **Pack 仍按 `(bucket, hidden_tile)` 任务，粒度偏粗**
    - `_fused_pack_ready_tiles` total_tasks = `E_TOTAL * PACK_H_TILES`
      （`E_TOTAL=P*L`，`PACK_H_TILES=ceil(H/1024)`）；每个 task 内部循环
      `for r0 in range(0, send_counts[b], 16)` 处理该 bucket 全部行。E 小或
      H≤1024 时任务数远小于 `GRID_V`，vector 利用率不足；大 B 时单 task 行循环
      过长。
    - AscendC `PackOneRound` 用 `PackPartitionBegin` 把每轮虚拟行区间按 CV 均分
      给所有 vector workers，并按 `PackReadyFlag(peer,cv)` 发布完成行数；
      `kPackStartupRounds=1` 让 startup 后 Pack 在 AIV1 循环中有界穿插。当前
      Triton 仍是一次性 Scan 后按事件流式，AIV0/AIV1 的 Pack 都在 Phase A scope
      完成自己份额后各自进入下一阶段（AIV1 去 DispatchSend，AIV0 去 shared
      epilogue 等待）。

13. **Dispatch 等待整 dst 的 all `(le,ht)`，不是 per-CV/row**
    - `_fused_dispatch_send` 对每个 dst 先等 `TABLE_DST_READY[dst]`，再等
      `le in [0,L)` × `ht in [0,PACK_H_TILES)` 的所有 `PACK_READY`（均 `dl.wait`
      acquire + token）才发起 UDMA；发送按 `le` 顺序整 bucket 拷贝，没有在部分
      CV/行就绪时提前发送。
    - AscendC `CooperativePeer::TryDispatch` 根据 `PackReadyFlag(peer,cv)` 等待/
      发送 per-CV chunk，并在 `kMaxPutBytes` 内合并多个 CV；当前 self dst 也要等
      全部 `(le,ht)` 后才 `quiet + signal LOCAL_DISPATCH_SLOT`。UDMA 层面已对齐
      `putmem_nbi_lowlevel + quiet_lowlevel + dl.notify` 的低层协议。

14. **Combine / Reorder 粒度与 self-return**
    - `_fused_combine_send`（仅 AIV1）对每个 src 等 `TABLE_SRC_READY` token，再按
      `(le,mt)` 等 G2 counter（`G2_BASE+mb == n_tiles_h`，`dl.wait` acquire +
      consume `gmm2_out`）；remote 用 `putmem_nbi_lowlevel` 按 mblock 段发送，
      self 用 `ROW_CHUNK=16, BH=256` 的本地向量 copy；remote 在一个 src 全部
      `le/mt` 完成后才统一 quiet + notify，self 完成后发 `SELF_COMBINE_SLOT`。
    - AscendC 通过 `DirectReorderWork`/`ConsumeIssuedReorders` 在 AIV1 通信循环中
      按 fragment/CV 做 direct reorder，self return 走 GMM2/paired UB 直写或
      self reorder 路径；当前 Triton 没有 direct reorder 抽象，也没有
      `combineReady`/`gmm2Done` 的 per-fragment 细粒度发布，且源内所有 bucket/
      mblock 的发送串在 `src` 循环里。

#### D. 数据布局 / 数值 / 能力差异（§5 仍有效）

15. **SwiGLU / MX 量化 / 输入量化的数值路径未变**
    - SwiGLU 仍有 `neg_gate=clip(-gate,-80,80)` 和 `gate/(1+exp)*up`；AscendC
      URMA `SeparateSigmoid` 直接 `Exp(-gate)`、`gate*sigmoid*up`，无 ±80 clip。
    - MXFP8 quant：Triton FP32 `floor(log2(amax))-8` + `exp2(-e)` + clamp ±448；
      AscendC `MxQuant` 用 BF16 指数位/reciprocal scale + `CAST_RINT/SAT`，特殊
      指数/零块处理不同；需要边界对拍（NaN/Inf/极小值/scale=0）。
    - BF16 输入仍由 `_fused_input_quant`（QBM=8、BH=64）一次写
      `x_fp8_ws/x_sf_ws`，routed/shared 共用，无 quant communication-record 打包/
      `PrepareSharedExpertInput` 拆分 buffer；URMA W8A8 shared 直接读 `x/xScale`。

16. **Shared 权重/layout 与遗留 workspace**
    - Triton host 预处理共享权重为 `[S,K,N]` + N-major `[S,N,K/32]`，`I_s` 不足
      64 生成 `pad_w2/pad_w2_scale`，`pad_blocks=ceil64(I_s)*2`、
      `pad_k=pad_blocks*32`；AscendC URMA 原始 ND `[N,K]` column-major 加载，要求
      `I_s%256==0`。
    - 当前 `shared_gate_up [S,B,2I_s]` 仍在 host 分配并作为 kernel 参数传入，但
      direct-UB 路径不再读写它；`routed_out` 与 `gate_up/gmm2_out` alias，仍保留
      `ROUTED_STRIDE=max(2*I,H)` 的行 stride 用于 GMM2 输出和 Combine（`2I>H`
      时 remote combine 逐行 UDMA），属于可清理的遗留内存/stride 开销。
    - 能力面：Triton 支持 `S≤8`、独立 `I_s`（32 对齐）、`routed_scaling_factor`、
      type1 把 weight 乘进激活（type0 在 Finalize 乘）、kernel `stats`；AscendC
      URMA `ProcessShared` 为 `S≤1`，BF16 shared/W4A8 shared 变体不在当前 Triton
      路径；`topk_idx=-1` mask、combine 量化等仍按 §6.3 待排期。

### 9.3 对齐优先级（按当前版本）

1. **P0：消除 structural serial 与 relay 关键路径**
   - 解除 single UB slot 对 `SharedGmm1 → SharedActivation → RoutedGmm1` 的耦合：
     优先用 UB 双缓冲/独立 shared/routed slot/per-tile free credit，让
     `SharedGmm1` Cube 不必等 shared activation 消费最后 tile 才进入 routed GMM1；
     保持 direct-UB 不退回 GM gate_up。
   - 把 AIV1 的 Pack/Dispatch/SharedActivation/RoutedActivation/Combine 收敛为
     AscendC 式协作循环（有界 quantum、低优先级 SharedActivation），减少 per-tile
     AIV1→AIV0→AIV1 relay 往返；AIV0 尽量对齐 route summary/paired prologue/
     Reduce，减少 serialize 链。
   - 让 Finalize 对齐 `ReduceGeneric<FuseShared>` 的 per-token 依赖；SharedGmm2
     completion 尽量由 Cube per-group 直接发布（或最小化 AIV0 serialize 转发），
     去掉“等所有 peer combine flag 才开始”的门槛。
   - 收口 barrier 0/2：用 `all_vector`/local flag/route prepare 协议替代不必要
     的全核同步；保留 barrier 5 作为 terminal join + reset，不新增 finalize 前置
     barrier。

2. **P1：计算/通信流水与任务映射**
   - Cube 引入 `ComputeBatchTask` 式 GMM1/GMM2 batch 交错（或 fragment/mblock
     ready lookahead），避免“全部 GMM1→全部 GMM2→全部 SharedGmm2”顺序。
   - 对齐 `task_id % GRID` → `FirstOwnedGroupTile`/group phase/反向 residue
     ownership；评估将 Shared logical task 对齐 `SharedTaskAt` 的 `M256 group /
     M128 slice × N256` 语义（物理 tile 仍可按编译器约束降级）。
   - Pack/Dispatch 从 `(bucket,ht)`/整 dst 等待改为 per-CV/per-row chunk 流式
     (`PackOneRound`/`PackPartitionBegin`/`PackReadyFlag(peer,cv)`)，Combine 对齐
     `DirectReorderWork`/`TryCombine`/self-return 直写。
   - 将 GMM2/shared GMM2 的 raw `sh.signal_wait_until` 统一到 acquire/token 或
     等价显式 fence，并确认 block-local event id（8/9/10/12/13/14）的复用深度/
     背压语义；对齐 FIX drain/UnitFlag/延迟完成语义，降低 single slot 同步开销。

3. **P2：清理与能力/数值对齐**
   - 清理 `shared_gate_up` 未使用分配和 `routed_out` `max(2I,H)` 遗留 stride，
     避免 `2I>H` 时 Combine 逐行 UDMA；保持容量报告与实际 buffer 一致。
   - 继续推进 EP16/EP32、多 QP/rail/gateway、ring/per-MBlock credit、BF16 shared/
     原生 W4A8、`topk_idx=-1` mask、combine 量化、动态权重/view/timer/ACL Graph
     等能力项（按 §6.3 排期）。
   - 对 SwiGLU ±80 clip/顺序、MX 量化 NaN/Inf/极小值/scale=0、type0/type1 权重
     乘入位置做 Anchored golden 逐位对拍（若验收要求 bitwise；否则保持当前精度
     契约并补边界测试）。
