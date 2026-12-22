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
> **2026-12-22 状态**：本文 §1–§4 保留 M6 基线分析；当前已回到有 `scope` 的
> **M7 版**（`HEAD 1c03a52`，已 rebase 到 main），其最新差异复核见 **§9**
> （barrier 1/3 已移除、SharedGmm1/Activation 已加 block-local event、metadata→scatter→pack→dispatch
> 已事件化等，均以 §9 为准）。§6 演进目标仍以 AscendC URMA 写法对齐为第一目标，
> §7 结论不变（不引入 MTE WAVE）；§8 给出 SyncAll 与 `sync_block_all` 的对应关系。

---

## 1. 结论先行

当前 `fused.py` 与 AscendC 在**数学语义**上基本一致（W8A8 E4M3×E4M3、E8M0、BF16 round、SwiGLU、MXFP8 quant、每共享专家 BF16 输出后 FP32 相加、一次 BF16 写出），但剩余差异主要集中在：

1. **分块粒度差一个量级**：AscendC 共享路径以 `M256 group`、`TileN=256` 为基本单位；`fused.py` 共享路径全部是 `M32`、`TileN=128/64` 的小 tile。
2. **Phase 边界不同**：`fused.py` 仍有全局 `sync_block_all` 分段（特别是 barrier 1 把 `SharedGmm1` 完成与 `Pack` 启动绑在一起，barrier 5 把所有 `SharedGmm2`/`Combine` 与 `Finalize` 绑在一起）；AscendC 主要靠 per-tile / per-M-block / per-group 的 flag/counter 做细粒度流水，只有启动/收尾的本地 join。
3. **流水角色与异步完成不同**：
   - AscendC `SharedGmm1/2` 内部有完整 L1/L0 double buffer、UnitFlag、FIX 异步排空（`TileCompletion` 延迟一个 tile 发布完成）；
   - `fused.py` 的 `SharedGmm1` 没有 per-tile 完成发布，只靠 barrier 1；`SharedGmm2` 只有 per-MBlock 的 activation-ready 计数，完成靠 barrier 5。
4. **AIV0/AIV1 分工不同**：AscendC URMA 中 routed 和 shared 的 `Activation` 主要由 **AIV1** 协作轮询推进；`fused.py` 把 `RoutedActivation`、`SharedActivation`、`Gmm2 serialize` 全部串行放在 **AIV0** 上，`AIV1` 只做 `CombineSend`。这导致 `SharedActivation` 会阻塞 routed `CombineSend` 的启动。
5. **AscendC 特性范围更大**：URMA 的 `ProcessShared` 是独立编译入口且只支持 `S≤1`（MTE 主路径支持 `S>1` 循环）；`fused.py` 单 kernel 内支持 `S≤8`、独立 `I_s`、`I_s%32==0`（不足 64 做 K padding）、`routed_scaling_factor` 等；但 `fused.py` 只支持 W8A8，不覆盖 AscendC 的 BF16 shared / W4A8 shared 变体。

---

## 2. 分块逻辑对比

| 阶段 | `fused.py`（当前） | AscendC URMA W8A8 共享路径 | AscendC MTE A8W8 共享路径（补充） |
|---|---|---|---|
| **SharedGmm1** | `BM=32`，`BN=TILE_BN=128`，`BK=TILE_BK_G1`（512/256/128/64 按 host 选择）；任务循环 `(s, nt=N_tiles(I_s,128), mt=M_tiles(B,32))`；每个 tile 一次 K-loop 里加载同一份 `x_tile`，分别对 gate/up 做两个 `tl.dot_scaled`，写 `shared_gate_up [S,B,2I_s]` BF16 | `M = SharedFragment` 的 rows，单个 group 最多 `kComputeTileM=256` 行；`N` 分为两个 `TileN=256` 投影：gate 在 `n=tile*256`，up 在 `n=tile*256 + I_s`；每个 `Compute()` 内 K 维是完整的 `H`，由 CATLASS `MegaMoeBlockMmadMx` 内部按 `L1_TILE_K=256`、`L0_TILE_K=128` 做 L1/L0 double buffer + UnitFlag，输出 BF16 经 FIX 写 GM；每 group 的 tile 数为 `I_s/256`；要求 `I_s % 256 == 0` | `GMM1_TILE_M=256`、`L1_TILE_N=256`；`SharedFp8Projection` 按 plan（沿用通用 GMM 配置）对 `2I_s` 的线性 N 方向切 256 tile；同样走 CATLASS 内部 K pipeline |
| **SharedActivation** | `BM=32, BN=64` 一个 task 直接整块算完；任务顺序 `(s, mt=M_tiles(B,32), nt=N_tiles(I_s,64))`；输出 `shared_act_fp8 [S,B,I_s_pad]`、`shared_act_sf [S,B,I_s_pad/32]`，其中 `I_s_pad=ceil(I_s/64)*64`；按 `(s,mt)` 的 mblock counter `+1`，需要达到 `cdiv(I_s,64)` | 逻辑 task：`M256 group` 切成 **2 个 M128 slice**，切片粒度 `M128 × N256`；`SharedTaskAt` 得到 `(group, tile, slice)`；实际 epilogue 内部再按 **64 行子块 × N256** 循环 `sub += 64`；输出紧凑 FP8 `[B,I_s]` 与 E8M0 `[B,I_s/32]`；每个 slice 执行完 `AtomicAdd(sharedActivationDone[group], 1)`；GMM1→Activation 依赖是 per-(group,tile) 的 `sharedGmm1Done[groupTile]` | `SharedBlockEpilogue = BlockEpilogueActivationMxQuant<..., TileM=256, TileN=256>`，共享 GMM1 activation 作为 AIC/AIV0 的 shared expert stage 执行；Routed 期间可在 AIV1 上以 `TryRunSharedExpertActivation` 插入执行 |
| **SharedGmm2** | `BM=32`，`BN=TILE_BN=128`，`BK=TILE_BK_S2`（256/128/64，基于 `I_s_pad` 选择）；K 轴按 `pad_k=I_s_pad` 走 `k_iters=pad_blocks/KG`；每个 `(s,mt)` 等 mblock counter 达到 `cdiv(I_s,64)`；输出 `shared_out [S,B,H]` BF16；tile 按 `(s,mt,nt)` strided 分配，无 per-tile 完成发布 | `M = group rows ≤256`，`TileN=256`（N=H）；K=`I_s`（完整 K 在 block 内流水）；每个 group 在发起任何 N tile 前等待 `sharedActivationDone[group] >= (I_s/256) * ceil(rows/128)`；每个 tile 完成经 `SharedOutputBackend<false>::Complete` 对 `sharedRoutedOutput[group]` 做 `AtomicAdd 1`；`Reduce` 只看该 group 的 `H/256` 个完成计数 | `gmm2TileN = sharedPolicy.gmm2TileN`（W8A8 走 Prefill 通常 256；Decode A8W4 才是 224）；每个 group 的 shared GMM2 tile 完成后写 `sharedExpertGmm2TileCounterPtr`，`Unpermute` 对每个 token 等 `ceil(H/gmm2TileN)` |
| **RoutedGmm1 / RoutedActivation / RoutedGmm2**（对照影响） | `BM=64`, `BN=128`, `BK_G1/G2`；`RoutedGmm1` 每 tile `sync_block_set(PIPE_EVENT=14)` 给 AIV0；`RoutedActivation` 再把 64×128 拆成 `32×64` 子块，按 mblock 计数 `cdiv(I_R,128)`；`RoutedGmm2` 每 tile 走 `G2_EVENT=13` 给 AIV0 serialize | `kComputeTileM=256`、`kComputeTileN=256`；GMM1 逻辑列 `kGmm1LogicalTileN=128` 与物理 N256 的 gate/up 配对；AIC 与配对 AIV1 之间通过 direct FIX mailbox / `RoutedCompletionConsumer` 消费同一 tile，activation 不落中间 GM flag；每个 group 的 route/activation/GMM2 用 per-M256-group flag | 走 wave 流水：`ProcessGmm1Wave` → `ProcessGmm2Wave` → `ProcessCombineExperts`，由 `mGroupsPerWave` 控制长流水；Dispatch/Combine 与 GMM 交错 |
| **SharedAdd / Finalize** | `sync_block_all(5)` 后在每个 vector worker 上做 `B * ceil(H/1024)` 个 task：按 `k=0..K-1` 固定顺序 FP32 累加 `returned`（type0 乘权），乘 `routed_scaling_factor`，再 `for s in 0..S-1` FP32 加 `shared_out[s]`，一次 BF16 写出；`pid==0` 更新 `stats` | `ReduceGeneric<S, FuseShared=true>` 将 SharedAdd 融进 Reduce：每个 token 先等自己的 routed 依赖；对 token 所属 M256 group 等 `sharedRoutedOutput[group] == H/256`，然后 `BF16→FP32` 累加 routed，再 `AccumulateSharedBf16` 加 shared，最后一次 `CAST_RINT` BF16 写 y；没有全局 finalize barrier | Unpermute 中 `AccumulateSharedExpertForToken` 按 `(token, sharedExpertIdx)` 等 per-group GMM2 counter 后累加；循环 `sharedExpertIdx in [0,S)`；末次 BF16 输出 |
| **任务分配 / 负载均衡** | `task_id % GRID == pid` 的简单 round-robin；SharedGmm1 顺序 `(s,nt,mt)`，SharedGmm2/Activation 顺序 `(s,mt,nt)`；没有 AscendC 的 group phase/反向 core residue 旋转 | `FirstOwnedComputeTile(group*count, RoutedOwnerResidue(First, core, cubeCores))`：SharedGmm1 用反向 residue，SharedGmm2 用正向 residue，按 group 起始全局 tile 偏移自然旋转，避免 `gcd(tilesPerGroup, cubeCores)` 共振；每个 tile 通过 `TileCompletion` `pending.AfterSubmit` 延迟发布 FIX drain | Wave 路径用 `PlanNextExpertTokenRangeInWave` / `startBlockIdx_` / `advanceStartBlockIdxForSkippedGmm1` 做 wave 级切分 |
| **S / I_s / pad / layout** | 单 kernel 支持 `S≤8`；共享权重已预处理成 `[S,K,N]` 和 N-major scale `[S,N,K/32]`；`I_s` 可只需 32 对齐，不足 64 时在 host 阶段生成 `pad_w2` 并在 kernel 内按 `I_s_pad` 算，padded 列 scale 写 0 | URMA `ProcessShared` 对应 `S≤1`；权重原始 ND `[N,K]` 直接按 column-major `[K,N]` 由 CATLASS 加载，scale `[N,ceil(K/64),2]` 直接匹配 SB layout，不做转置；要求 `H%256==0`、`I_s%256==0` | MTE 主路径可循环 `sharedExpertIdx < sharedExpertNum_`（支持多 S）；准备阶段 `PrepareSharedExpertInput` 将 token data+scale 从通信记录拆到独立连续 buffer（双 buffer MTE2/MTE3）；有 `sharedFp8` 专用投影路径 |

---

## 3. 各 Phase 计算过程对比（伪代码）

### 3.1 当前 `fused.py`

```python
# Phase 0: BF16 input
if BF16_INPUT:
    vector_grid: quantize x[B,H] per (8 rows x 64 cols) task
    sync_block_all(0)

# Phase A: SharedGmm1 overlaps metadata
if PARALLEL_HISTOGRAM:
    vector_grid: partial histogram -> hist_partial
    sync_block_all(2)

parallel:
  cube:
    for s in S:
      for nt in ceil(I_s/128):
        for mt in ceil(B/32):
          if task_id % GRID == pid:
            gate, up = dual_dot_scaled(x[row<B, k:H/BK],
                                       w1_s[k, gate/up], BK_G1)
            store BF16 shared_gate_up[s, row, gate/up]
  vector:
    if pid==0 & sub==0: metadata count exchange + offsets
    signal metadata-ready
    all vector: metadata_tables (all_bucket_offsets, send_dest_offsets)
                scatter (per-bucket bucket_routes/scatter_map/route_pos)
sync_block_all(1)       # 全局等待所有 SharedGmm1 + metadata 完成

# Phase B: Pack + zero counters
vector_grid: pack bucket_routes -> packed_x/sf/w
             zero all pipe_flags (activation/G2/shared/metadata slots)
sync_block_all(3)

# Phase C: DispatchSend
AIV0 of each block:
  for dst in pid, pid+GRID, ...:
    remote: putmem_nbi packed_x/sf(/w) -> recv_x/sf(/w); quiet; notify
    self:   vector copy packed -> recv
  quiet(MTE); signal_op(local dispatch ready, SET, maxint)

# Phase D: 3 engines
AIV0:
  wait local dispatch + peer dispatch (type1 recv_w)
  for routed tiles in (g, nt, mt) order:
    sync_block_wait(cube->vector, PIPE_EVENT=14)
    SwiGLU+BF16 round+MXFP8 quant on 32x64 subtiles
    quiet MTE; signal_op(mblock_act_counter, ADD)
  if S>0:
    for (s, mt=M_tiles(B,32), nt=N_tiles(I_s,64)):
      # 不等待 SharedGmm1，依赖 barrier 1
      SwiGLU+quant -> shared_act_fp8/sf (I_s_pad)
      quiet MTE; signal_op(shared_mblock_counter, ADD)
  for routed Gmm2 tiles in (g, nt, mt) order:
    sync_block_wait(cube->vector, G2_EVENT=13)
    quiet MTE; signal_op(g2_mblock_counter, ADD)

AIV1:
  for src in pid, pid+GRID, ...:
    for le:
      for mt in first_mt..last_mt:
        wait per-mblock g2 counter == H/128 (dl.wait acquire)
        putmem_nbi / self copy gmm2_out -> returned
    quiet + notify combine flag

Cube:
  wait dispatch flags -> consume recv_x/recv_sf
  RoutedGmm1 (M64,N128,BK_G1, event 14 -> AIV0)
  RoutedGmm2 (M64,N128,BK_G2, wait mblock act counter, event 13 -> AIV0)
  SharedGmm2 (M32,N128,BK_S2, wait shared mblock counter == cdiv(I_s,64))
sync_block_all(5)

# Phase H: Finalize
vector_grid:
  wait all peer combine flags -> consume returned
  pid0: stats += expert_counts
  for task in B * ceil(H/1024):
    acc = Σ_k weight_k * returned[scatter_map[b,k]]
    acc *= routed_scaling_factor (if set)
    acc += Σ_s shared_out[s,b]
    store BF16 out_y[b]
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

---

## 4. Mermaid：当前 `fused.py` 与 AscendC 流水排布

### 4.1 当前 `fused.py`

```mermaid
flowchart TB
  subgraph FUSED["fused.py：单个 _fused_megamoe_kernel（GRID 个 AIC + 2*GRID AIV）"]
    P0["Phase 0<br/>InputQuant（AIV grid）"] --> B0{{"sync_block_all(0)"}}

    B0 --> PA1
    subgraph PA["Phase A"]
      PA1["Cube: SharedGmm1<br/>M32×N128, gate/up 共用 x tile<br/>BK_G1 = 512/256/128/64"]
      PA2["Vector: 可选 Histogram → Metadata count exchange<br/>→ tables → scatter"]
    end

    PA1 --> B1{{"sync_block_all(1)<br/>等待所有 SharedGmm1 + metadata"}}
    PA2 --> B1

    B1 --> PB["Phase B<br/>Pack + zero pipe_flags（Vector）"]
    PB --> B3{{"sync_block_all(3)"}}
    B3 --> PC["Phase C<br/>DispatchSend（AIV0，UDMA remote / 本地 copy self）"]

    PC --> PD
    subgraph PD["Phase D（三引擎并行）"]
      CUBE["Cube<br/>wait dispatch → RoutedGmm1<br/>→ RoutedGmm2<br/>→ SharedGmm2(wait shared MBlock count)"]
      AIV0["AIV0<br/>RoutedActivation pipe<br/>→ SharedActivation(M32×N64)<br/>→ RoutedGmm2 serialize"]
      AIV1["AIV1<br/>CombineSend<br/>wait G2 MBlock counter"]
    end

    CUBE -. "event14 per RoutedGmm1 tile" .-> AIV0
    AIV0 -. "shared mblock counter ADD" .-> CUBE
    CUBE -. "event13 per RoutedGmm2 tile" .-> AIV0
    AIV0 -. "G2 mblock counter ADD" .-> AIV1

    PD --> B5{{"sync_block_all(5)"}}
    B5 --> PH["Phase H: Finalize<br/>K 路 routed + routed_scale + S 路 shared<br/>+ stats → BF16 y"]
  end
```

当前流水中的两个关键串行点：

- **barrier 1**：Phase A 的 `SharedGmm1` 必须全部结束，`Pack`（Phase B）才能开始；AscendC 中 `Pack/Dispatch` 可以继续推进，不必等 `SharedGmm1` 全部完成。
- **AIV0 内部顺序**：`RoutedActivation → SharedActivation → RoutedGmm2 serialize`，因此 `AIV1 CombineSend` 的 G2 counter 要等 AIV0 完成 routed activation **和** shared activation 后才会开始被推进；这与 AscendC 中 routed combine/reorder 与 `SharedActivation` 独立推进不同。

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
- AscendC 的 routed GMM 结果通过 direct FIX mailbox / completion cursor 在 AIC 与配对 AIV1 之间传递，`SharedGmm2` 和 routed compute 共享 Cube 资源但通过 `RoutedPrologueReleased` / 资源释放点衔接；没有 `fused.py` 的 Phase A/B/C/D/H 这类全核 phase barrier。

---

## 5. 数值与实现细节上的残余差异

1. **SwiGLU 公式实现**
   - `fused.py`：`neg_gate = clip(-gate, -80, 80)`，`s = gate / (1 + exp(neg_gate)) * up`。
   - AscendC URMA（W8A8 shared）：`RunSwiGLU<..., SeparateSigmoid=true>` 直接 `Exp(-gate)`，然后 `sigmoid = 1/denominator; s = gate * sigmoid * up`；没有 ±80 截断，且乘法顺序是 `(1/den) * gate * up` 而不是 `gate / den * up`。
   - 对普通范围结果接近，但**不是逐位一致**；若要求与 AscendC 强对齐，应去掉 `-80/80` clip 或对齐算子顺序（同时保留 `clamp`、BF16 round、MX 量化边界）。

2. **MXFP8 量化路径**
   - AscendC `MxQuant`：先取 BF16 指数位做 `ReduceMaxWithDataBlock`，`ComputeMxScale` 用指数差生成 E8M0 与 reciprocal BF16 scale，`QuantizeMxFp8Data` 在 BF16 中乘 reciprocalScale，再 `CAST_RINT + SAT` 转 FP8；对零块/特殊指数有单独处理（`FP8_NAN_EXPONENT`、`SPECIAL_EXPONENT_THRESHOLD`）。
   - `fused.py`：显式 FP32 `amax = max(abs(group))`，`e = floor(log2(amax)) - 8`，`q = groups * exp2(-e)`，再 `clamp(±448)` 转 FP8；零块 `e=-127`。
   - 常规有限值应一致，但**NaN/Inf/极小值/scale=0 的边界行为及饱和处理**建议单独构造测试锚定。

3. **输入量化**
   - `fused.py` 的 `_fused_input_quant` 用 `QBM=8, BH=64`，每个 task 直接写独立 `x_fp8_ws/x_sf_ws`，没有 AscendC 的 quant communication-record 打包，也没有 MTE 主路径的 `PrepareSharedExpertInput` 双缓冲拆分拷贝。
   - `fused.py` routed 与 shared 共用同一份 `x_fp8_ws/x_sf_ws`；AscendC MTE 路径的 shared input 是从通信记录额外拆出的独立 buffer，URMA W8A8 路径则不拆，直接读 `x/xScale`。这是布局路径差异，不影响数学结果。

4. **共享权重布局**
   - AscendC URMA：原始 ND `[N,K]` 直接按 column-major `[K,N]` 加载，scale `[N, ceil(K/64), 2]` 直接匹配 SB 布局，无需转置。
   - `fused.py`：host 准备时已转成 `[S,K,N]` 和 N-major `[S,N,K/32]`；`I_s` 不足 64 时额外生成 `pad_w2`/`pad_w2_scale`，kernel 使用 `pad_k`/`pad_blocks`。这是 host 预处理代价和额外内存，非 kernel 数学差异。

5. **额外能力差异**
   - `fused.py` 支持 `routed_scaling_factor`、type1 时跳过 `packed_w/recv_w` 传输、kernel 内 `stats` 累加、单 kernel 内 `S>1` 与独立 `I_s`。
   - AscendC URMA `ProcessShared` 只覆盖 `S≤1`；BF16 shared / W4A8 shared 在 `fused.py` 中未实现（当前仅 W8A8，W4A8 通过离线展开复用 W8A8）。

---

## 6. 演进目标（2026-12-22 修订）

> 修订依据：当前单融合实现已完成 Phase A `SharedGmm1` 与 metadata 重叠、type0 跳过
> `packed_w/recv_w` 传输、本地 `dispatch-ready` flag 替代 barrier 4、`SharedActivation`
> 前移到 `gmm2_serialize` 之前、`TOPK_WEIGHTS_TYPE` 编译期特化等优化；剩余全核
> `sync_block_all` 仅为 barrier 1（metadata + SharedGmm1 → Pack）、barrier 3
> （Pack → Dispatch）、barrier 5（Phase D → Finalize），以及可选的 Phase 0/2。
> 目标从“继续微调现有 phase”调整为“尽量按 AscendC URMA 的结构和写法实现”：
> 对齐角色分工、loop/任务顺序、逻辑 task/ownership、per-tile/per-group/per-token
> flag/counter 语义、SyncAll 位置和 stage 命名；Triton 只替换物理执行原语，
> 不以短期性能为由保留与 AscendC 架构相悖的 phase/串行链。Triton 暂缺的原语
> 用等价协议模拟并记录到 `megamoe_triton_known_issues.md`，继续向对齐方案收敛。

### 6.0 已落地基线（不再重复作为待办）

- 单次 forward 单个 `_fused_megamoe_kernel`；host 热路径无设备读取/辅助 kernel。
- M5/M6/M7：GMM1→Activation→GMM2 已用 block-local event + per-mblock counter 流水化；
  CombineSend 已按 mblock 流式发送；计数广播/重表/大容量 scatter 已并行化；type0
  跳过权重搬运；barrier 4 已由本地 `dispatch-ready` flag 替代。
- 当前 AIV0 顺序为 `RoutedActivation → SharedActivation → Gmm2 serialize`，
  这是过渡实现；AscendC URMA 中 routed/shared Activation 由 AIV1 协作循环推进，
  AIV0 负责 route summary / paired prologue / `ReduceGeneric<FuseShared>`。
  目标是按角色拆分移除该 AIV0 串行链，而不是只在 AIV0 内部调换两段顺序。
- 同步位置按 §8 对齐：`sync_block_all("all")` ≈ `SyncAll<false>`，
  `sync_block_all("all_vector")` ≈ `SyncAll<true>`；URMA 主循环内部没有全核
  SyncAll，只保留 route prepare 边界与终态本地 join。

### 6.1 P0：拆掉剩余 Vector/Cube 全局 phase 依赖（影响最大）

1. **AIV1 协作循环：把 routed/shared Activation 与通信统一移入 AIV1**
   - 目标：按 AscendC `RunCooperativeAiv1` 单循环组织 AIV1：有界 quantum
     `PackOneRound` → `TryDispatch` → `ConsumeIssuedReorders` → `TryCombine`
     → 低优先级 `SharedActivationState.TryOne`，并承接 routed
     `RunActivation`/`RunReadyActivationTile`；AIV0 对齐
     `RunAiv0RouteSummary`/paired prologue/`ReduceGeneric<FuseShared>`，不再把
     `RoutedActivation → SharedActivation → Gmm2 serialize` 作为长期 AIV0 串行链。
   - AscendC AIC 与配对 AIV1 通过 direct FIX mailbox / `RoutedCompletionConsumer`
     交接 GMM1 输出；Triton 若暂无等价 FIX→AIV1 mailbox，需用相同的 per-tile
     ready/consume 逻辑协议模拟（GM/UB 中转、block event、所有权计数），并记录
     到 `megamoe_triton_known_issues.md`，不能长期保留 AIV0 激活中继。
   - 约束：AIV subcore1 的 `signal_op ADD` 无效（见 `megamoe_triton_known_issues.md`），
     不能照搬 AIV0 的共享 mblock ADD 计数；需要基于 `SET` 的任务/组完成协议
     （或协调者归并）实现与 AscendC 等价的 counter 语义并验证无死锁。
   - 验收：target `s1_fp8_b16_clamp10` 与 smoke S=1/2 正确性、repeatability、
     单 kernel profiler；用 combine 启动时间/Phase D 时长做 A/B。

2. **打断 barrier 1 / barrier 3 对 Cube `SharedGmm1` 的耦合（对齐 §8 SyncAll 位置）**
   - 目标：按 AscendC `PrepareDeviceRoutes`/`ProcessRouted`/`ProcessShared`
     对齐同步位置：`all` 只用于 route prepare 的两次边界和终态 local join；
     metadata 完成后由 localFlags 软件 barrier/ready 计数让 vector 进入
     Pack/Dispatch，不再等 Cube `SharedGmm1` 全部完成；Cube 侧
     `SharedGmm1` 按 AscendC `SharedOutputBackend<First>` 以
     `sharedGmm1Done[groupTile]` per-tile 发布，`SharedActivation` 按
     `SharedTaskAt` 的 group/tile/slice 异步消费；Pack/Dispatch 按
     `PackOneRound` per peer/CV `packReady` 流式推进，去掉 barrier 3。
   - SyncAll 对齐：若确需 AIV-only 边界，使用 `all_vector` ≈
     `SyncAll<true>` 或 AscendC 式 `localFlags` 软件 barrier（见 diff §8）；
     不新增 AscendC URMA 中没有的 `all` 屏障；small shape 上的 `all_vector`
     性能问题作为实现调优处理，而不是退回额外全核 barrier。
   - 验收：目标形状下 `SharedGmm1`/Pack/Dispatch 并发推进；M2.5 9 例 + M4 + M3
     全部回归，新增 flag/counter 名称与语义尽量一一对应 AscendC。

3. **SharedGmm2/Finalize 对齐 `ReduceGeneric<FuseShared>`（去 barrier 5）**
   - 目标：Cube `SharedGmm2` 对齐 `SharedOutputBackend<false>::Complete`，每
     `(s,mt)`/N-tile 完成后 atomic 更新
     `sharedRoutedOutput[group]`；Finalize 收敛为 AIV0/AIV1 都参与的
     `ReduceGeneric<FuseShared>`：按 token 检查 `gmm2Done`/peer reorder/combine
     依赖，token 所属 M256 group 等 `sharedRoutedOutput[group] == H/256`，
     FP32 累加 routed + BF16→FP32 shared，一次 BF16 写出；不再有独立 Phase H
     和 barrier 5，只在末尾做本地 join。
   - **实现约束**：直接照搬“每个 finalize worker 各自 `dl.wait` 本地 flag”
     会造成 target s0/s1 回退（实测 8–15 us），因此需要按 AscendC 的 per-token
     依赖扫描/group owner/单协调者方式实现同等依赖（或先用 barrier 5 做迁移
     对照），但最终形态应与 AscendC 一样无全核 finalize 屏障。
   - 可并行推进：AIV1 直接消费 `gmm2Done`/direct reorder 与 self-return 直写
     （对齐 AscendC 中 self return 由 GMM2 直接写、无 self combine copy），
     解决跨 subcore 同步与内存序问题。

### 6.2 P1：计算粒度、任务归属与通信流水

4. **URMA 式任务归属与 group phase 旋转**
   - 将 `task_id % GRID` 的简单轮询替换为全局 tile ownership cursor +
     group phase/反向 residue 旋转（SharedGmm1 反向、SharedGmm2 正向），避免
     `gcd(tiles_per_group, GRID)` 共振和 group 首尾核负载失衡；同时评估
     `SharedGmm1/2` 的 per-tile 完成发布（`TileCompletion` 可延迟一拍 FIX drain）。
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
     self 行直接写 receive buffer、`kPackStartupRounds=1`）替代“全量 Pack →
     barrier 3 → 整桶 push”；稳态 Pack 在 AIV1 loop 中有界 quantum 穿插。
   - Dispatch/Combine 对齐 `CooperativePeer::TryDispatch/TryCombine`、
     per peer/CV chunks、`dispatchReady[peer,chunk]` epoch、`combineReady`/
     `gmm2Done` fragment flags、`DirectReorderWork`/`ConsumeIssuedReorders`；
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
- 不把 finalize 简单换成 per-worker 本地 `dl.wait` flag（实测回退）；应实现
  AscendC `ReduceGeneric<FuseShared>` 的 per-token/group 依赖扫描或等价低开销
  协议；过渡期可用 barrier 5 做 A/B 对照，但不能作为最终形态。
- 不把 `SharedActivation` 在 AIV0 内部简单调换顺序作为目标；按 AscendC 角色
  拆分把它与 routed activation 一起移入 AIV1 协作循环，AIV0 对齐 route
  summary/prologue/reduce。
- 不重新加入 barrier 4；保留本地 dispatch-ready + remote epoch flag 的 acquire
  链，同时按 §8 对齐 `SyncAll` 语义位置（route prepare 两次边界 + 终态 join）。
- 不牺牲单 kernel 门禁、不做 host 热路径设备读取/辅助 kernel；M1/M2 multi-kernel
  仅作调试脚手架。Triton 平台暂缺原语（direct FIX mailbox、AIV1 `ADD` 等）
  用等价逻辑协议模拟并记录到 `megamoe_triton_known_issues.md`，不以平台差异
  为由保留与 AscendC 架构不一致的 phase/串行链。

---

## 7. 关于 WAVE 编排的结论

**结论：当前 Triton 走 URMA 写法，不建议引入 AscendC MTE 主路径的 WAVE 编排；保持并完善 URMA 式“细粒度事件驱动 + 连续专家流水”更合适。**

WAVE 不是 AscendC 的通用最优结构，而是 MTE 主路径的实现选择；URMA 路径本身不使用 WAVE：

| 维度 | AscendC MTE A8W8 Wave | AscendC URMA（`ProcessRouted` / `ProcessShared`） | 当前 Triton |
|---|---|---|---|
| 编排单位 | `mGroupsPerWave_` 个 M256 group 为一个 wave；`DispatchNextWave` / `ProcessGmm1Wave` / `ProcessGmm2Wave` / `ProcessCombineExperts` 按 wave 滚动 | 无 WAVE；host 规划的 `ComputeBatchTask` 按 expert batch 交错 GMM1/GMM2，设备侧连续执行 | 无 WAVE；按 phase + per-MBlock counter / per-src counter 推进 |
| 通信模型 | MTE + packetized Combine / ROCE gateway，需要把 Dispatch/Combine 切成有界 batch | 每 peer UDMA/QP，按 CV/WQE 完成 + per-fragment/group/token flag 推进 | 每 peer `putmem_nbi` + quiet + notify，per-src / per-MBlock `dl.wait` |
| 依赖发布 | wave 边界 + 各 stage 内部 flag；依赖较粗，配合 bounded lookahead（W0/W1） | `packReady`、`dispatchReady`、`inputScaleDone`、`activationDone`、`gmm2Done`、`sharedGmm1Done`、`sharedActivationDone`、`sharedRoutedOutput` 等细粒度计数；`RunCooperativeAiv1` 单循环轮询 Pack/Dispatch/Reorder/Combine/SharedActivation | `mblock` activation/G2/shared 计数器、block-local `sync_block_*`、per-peer combine flag |
| 负载均衡 | wave 内 group 切分，配合 `startBlockIdx_` 处理 core 共振 | `FirstOwnedGroupTile`/group phase 旋转 + 全局 tile ownership，跨专家连续分配 | 当前为 `task_id % GRID`，可继续换成 URMA 式 ownership cursor |
| 共享专家位置 | shared GMM1 在进入 wave 前，shared GMM2 在 routed 之后单独 tail | SharedGmm1 与 route/pack 并发；SharedActivation 在 AIV1 协作循环中低位轮询；SharedAdd 融进 Reduce | SharedGmm1 在 Phase A，SharedActivation 在 AIV0 串行链中，最后 barrier 后 finalize |

不建议引入 WAVE 的具体原因：

1. **会重新收粗已经细粒度的依赖边界**
   WAVE 语义天然要求“本 wave 的 Dispatch 完成 / 本轮 GMM1 完成 / 本轮 GMM2 完成 / 本轮 Combine 完成”形成滚动边界。`fused.py` 已经可以用 per-MBlock counter 和 per-src G2 counter 表达同样依赖，粒度更细；引入 WAVE 会把细粒度等待重新收粗，在小 B、稀疏/偏斜路由以及 shared expert 并发时容易造成 core 间木桶效应。

2. **URMA 通信不需要按 wave 批处理**
   URMA 的 Pack/Dispatch/Combine 按 peer/CV 的 WQE 和完成信号推进，`RunCooperativeAiv1` 每轮可以只做一次 Pack 配额 / 一个 Dispatch CV / 一个 Reorder / 一个 Combine / 一个 SharedActivation，不需要先把一批 expert 划成 wave 才能与通信重叠。Triton 目前也是按源 rank/mblock 流式 `CombineSend`，加 WAVE 反而要额外维护 wave→chunk/peer 映射。

3. **当前 Triton 是 full-capacity 缓冲，没有 wave 级 workspace 回收压力**
   现在 `recv_x/recv_sf/returned/packed_*` 均为全量分配；WAVE 原本的一大收益是配合有限 ring/wave buffer 控制复用范围。若后续为大 B/HBM 做 ring staging，AscendC URMA 已有 `gmm2RingCvs`、`activationRingGroups` 这类 per-MBlock/per-CV credit 可借鉴，比 coarse WAVE 更适合 URMA；Triton 应做 per-MBlock ring credit，而不是 WAVE。

4. **当前应该补的是 URMA 化细粒度流水，而不是 WAVE**
   - 按 §6 修订目标，先拆 AIV0 串行链与 barrier 1/3 依赖：
     - `SharedGmm1` 使用 per-tile/per-(s,mt) counter，`SharedActivation` 由 AIV1 协作循环异步消费，Pack/Dispatch 不再被 SharedGmm1 整体完成阻塞；
     - Pack → Dispatch 用 per-CV/per-peer packed-ready 计数流式化，逐步去掉 barrier 3；
     - `SharedGmm2` 完成发布 per-group/per-MBlock counter，Finalize 按 token/group 等待对应 shared 组并收敛为 `ReduceGeneric<FuseShared>`；实现时避开 per-worker 本地 flag 轮询的回退，用 AscendC 式 per-token 依赖/group owner 方案。
   - 采用 AscendC URMA 的 host-planned `ComputeBatchTask` 交错 GMM1/GMM2，或设备侧按 fragment/mblock ready 队列做 lookahead，而不是 wave 切分。
   - 把 `AIV1` 从只做 `CombineSend` 扩展为 URMA 式协作循环（Pack / Dispatch / Reorder / Combine / SharedActivation 的优先级轮询），把共享专家 activation 移出 AIV0 串行链。
   - 任务分配改为 URMA 式全局 tile ownership + group phase 旋转，替代 `task_id % GRID`；tile 大小按 B/shape 自适应（大 B 才增大 M/N，小 B 保留 Cube 占用）。

**例外**：未来若 Triton 切到 MTE/RoCE packetized 或 EP32 分层 gateway 传输，或明确需要按 wave 回收有限的片上/对称缓冲窗口，wave 式批处理才可能有意义。当前 URMA `putmem_nbi + quiet + notify + dl.wait` 通信模型下，WAVE 是额外粗粒度调度层，收益小、复杂度高。

---

## 8. AscendC SyncAll 与 Triton `sync_block_all` 的对应关系

### 8.1 语义对应

- AscendC `SyncAll<false>()`：本地 MIX 全核屏障，AIC + AIV 全部参与（AIC 通过 intra-block 等待两个 AIV，再做 FFTS 跨 AIC 同步后放行 AIV）。
- AscendC `SyncAll<true>()`：**AIV-only** 屏障，只同步所有 AIV，AIC 不参与。
- Triton `ext.sync_block_all("all", event)` ↔ **`SyncAll<false>()`**（AIC + AIV 全本地）。
- Triton `ext.sync_block_all("all_vector", event)` ↔ **`SyncAll<true>()`**（仅 AIV 全向量核同步）。
- M6 基线曾有 barrier 0/2/1/3/5；当前 M7 已移除 barrier 1/3（改为
  `TABLE_*_READY` / `SCATTER_READY` / `PACK_READY` / `drop-in dispatch-ready` 与
  `SHARED_GMM1_EVENT` 事件驱动），只保留 barrier 0（BF16 quant）、2（可选并行
  histogram）和 5（Phase D→Finalize）；这些 barrier 仍全部是 `"all"`，尚未使用
  `"all_vector"`。后者是 Triton 侧已有的 AIV-only 同步能力，之前“没有等价物”的
  说法应更正为“语义上有等价物，但当前实现未使用”。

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

> M6 基线曾有 barrier 1（`Phase A → Phase B`）和 barrier 3（`Phase B → Phase C`）；
> 当前 M7 已移除这两处（改为 `TABLE_*_READY` / `SCATTER_READY` / `PACK_READY` /
> `SHARED_GMM1_EVENT` 等事件），下表中 barrier 1/3 两行仅保留作历史对照。
> M7 行号更新为 barrier 0: `fused.py:1741`、barrier 2: `fused.py:1759`、
> barrier 5: `fused.py:1927`。

| Triton 位置 | 对应 AscendC 语义 | 说明 |
|---|---|---|
| `Phase 0 → Phase A` 的 `sync_block_all("all", 0)`（`fused.py:1741`） | 最接近 URMA SyncAll #1（`route_prepare.hpp:543`）/ MTE input prep 后 `SyncAll<false>`（`arch35.hpp:1263`） | 都覆盖输入量化后的边界；但 AscendC 还把 flag reset、route count 等放在该屏障之前，Triton 的 `zero pipe_flags` 放在 Phase H（barrier 5 之后） |
| `Phase A` 内 histogram 后的 `sync_block_all("all", 2)`（`fused.py:1759`） | 无单独 AscendC SyncAll 对应；最接近 `PrepareDeviceRoutesAivOnly` 的 AIV 软件 barrier（`kLocalFlagAivRouteSync1`）或 URMA SyncAll #1 内的计数阶段 | Triton 单独为 `PARALLEL_HISTOGRAM` 加全核屏障；AscendC 的 histogram/count 合并在 route prepare 阶段 |
| `Phase A → Phase B` 的 `sync_block_all("all", 1)`（M6 历史，M7 已移除） | 最接近 URMA SyncAll #2（`route_prepare.hpp:551`），但不等价 | AscendC SyncAll #2 在 `RouteExpertPrefix` 后、`RouteExchange` 前；M6 barrier 1 还额外等完全部 `SharedGmm1` + metadata tables/scatter。URMA 的 `SharedGmm1` 完成靠 per-tile `sharedGmm1Done`，不是 SyncAll |
| `Phase B → Phase C` 的 `sync_block_all("all", 3)`（M6 历史，M7 已移除） | 无直接对应；最接近 URMA `ProcessRouted` 的 startup `TraceLocalSync(0)`（`mega_moe_urma.hpp:104`） | AscendC Pack/Dispatch 按 CV 流式重叠；startup join 只覆盖前 2 轮 Pack，不是“全部 Pack 完成”屏障，`ProcessShared` 更无对应 SyncAll |
| `Phase D → Phase H` 的 `sync_block_all("all", 5)`（`fused.py:1927`） | 部分对应 MTE AIV-only `SyncAll<true>`（`arch35.hpp:1392` / `wave_a8w8.hpp:976`）和 URMA Reduce 前的依赖等待，但不等价 | AscendC 该处是 AIV-only，且 MTE 在 shared GMM2 之前；Triton 是 AIC+AIV 全核，且在 `SharedGmm2`/Combine 之后。URMA Reduce 按 token/group 等 `sharedRoutedOutput`/combine 依赖，无全核 SyncAll |
| `Phase H` 内 peer combine flag 的 `dl.wait`（`fused.py:1565-1585` 附近） | 对应 `CrossRankSyncInWorldSize` 的跨 rank 握手部分（`mega_moe_utils.hpp` + 其中 `SyncAll<true>`） | Triton 是 per-peer `dl.wait(acquire)`；AscendC 握手后还会做一次 AIV-only `SyncAll<true>`，Triton 当前没有这层本地 AIV 屏障 |
| `Phase H` 结束 | 对应 URMA 最终 `TraceLocalSync(3)`（`mega_moe_urma.hpp:148/272`） | AscendC 在 Reduce/Quiet 后做最终 AIC+AIV 本地 join 再写 epoch/返回；Triton 没有 kernel 内最终 join，依赖 kernel launch 结束隐式完成 |

### 8.4 结论

- **Triton 具备两种同步语义**：`sync_block_all("all", event)` ≈ AscendC `SyncAll<false>()`，`sync_block_all("all_vector", event)` ≈ AscendC `SyncAll<true>()`。
- M6 的所有 phase barrier 都是全核 `"all"`；M7 已去掉 barrier 1/3，只保留 barrier 0/2/5，但仍全部用 `"all"`。整体同步强于 AscendC 的局部同步语义；barrier 5 在 AscendC URMA 中没有直接的全核 SyncAll 对应，AscendC 更多依赖 per-tile/group/token flag。
- 后续拆 barrier 时，若确实需要 AIV 内部阶段边界，可用 `all_vector` 对应 AscendC 的 AIV-only `SyncAll<true>`（如 MTE 的 quant/route、routed→shared 边界）；但按 §6 的实测约束，small shape 上 `all_vector` 可能更慢，且目标方向仍是优先用轻量 flag/counter 替代粗粒度 `all` 屏障，而不是无条件把所有 `all` 换成 `all_vector`。

---

## 9. 当前有 scope 版本（M7，rebase main 后）与 AscendC 的差异复核

> 对象：`HEAD 1c03a52 [DEV] M7` 的 `fused.py`（有 `ext.scope(core_mode="cube"/"vector")`、
> 手动 `ext.sync_block_set/wait` 与 `ext.sync_block_all("all", event)`；已经回到有 scope 实现，不再使用
> no-scope 版本）。以下以 AscendC URMA `ProcessShared`（W8A8 共享路径）为主参考，并标注 MTE A8W8 差异。
>
> §1–§4 是 M6 基线描述；M7 已经发生变化的部分以本节为准。

### 9.1 M7 已对齐 / 相对 M6 已改善（不要按旧 §1–§4 重复回退）

1. **barrier 1 / barrier 3 已移除**：
   - M7 kernel 只保留 `sync_block_all("all", 0)`（BF16 输入量化）、
     `sync_block_all("all", 2)`（可选 parallel histogram）和
     `sync_block_all("all", 5)`（Phase D → Phase H）。
   - metadata → tables → scatter → pack → dispatch 改为事件驱动：
     `META_SLOT`、`TABLE_SRC_READY` / `TABLE_DST_READY`、`SCATTER_READY_BASE`、
     `PACK_READY_BASE`。Pack 等待对应 bucket 的 scatter ready（`dl.wait` +
     `consume_token`），Dispatch 等待 table dst + 对应 `(le, ht)` 的 pack ready
     （`dl.wait` + `consume_token`）。
   - 这些是 M7 相对 M6 的真实改进，不应再按旧分析把 barrier 1/3 当成当前实现。

2. **SharedGmm1 ↔ SharedActivation 的 block-local 事件**：
   - `_fused_shared_gmm1_cube` 每个 tile 在写 `shared_gate_up` 后调用
     `ext.sync_block_set("cube", "vector", SHARED_GMM1_EVENT=12, PIPE_FIX, PIPE_MTE2)`。
   - `_fused_shared_epilogue` 按同一 `(s, nt, mt)` task ownership 调用
     `sync_block_wait(..., SHARED_GMM1_EVENT, ...)`，不再依赖 barrier 1；
     SharedGmm1 可与 Phase A 的 metadata/tables/scatter/pack 重叠。
   - SharedActivation tile 已从旧的 M32×N64 改为 M32×N128（内部 `BNV=64` 两段），
     SharedGmm2 等待的 per-`(s,mt)` counter 期望值也改为 `cdiv(I_S, TILE_BN=128)`；
     旧 §2 表格中的 `N64` / `cdiv(I_S,64)` 已过时。

3. **SelfDispatch 与 type0 优化**：
   - Pack 把 self 行直接写入 `recv_x/recv_sf/recv_w`，不再经过 `packed_*` 自拷贝；
   - `TOPK_WEIGHTS_TYPE == 0` 跳过 `packed_w/recv_w` 的搬运和等待；
   - `_fused_finalize` 仍保持 routed K 路 FP32 累加 + `routed_scaling_factor` +
     `S` 路 shared BF16→FP32 相加 + 单次 BF16 写出，shared 不加权、不计 stats。

4. **M7 的 counter 重置位置**：
   - `pipe_flags` 的 `PIPE_SLOT_COUNT` 重置移到 Phase H（`barrier 5` 之后、
     `_fused_finalize` 之前），由所有 `vpid` 分担 `_fused_zero_pipe_flags`；
     依赖同一 stream 的下一次 kernel launch 看到清零结果。相比 M6 的 Phase B
     集中清零，已改为分布式，但与 AscendC `PrepareDeviceRoutes` 在 route prepare
     开头由 AIV 清零并 `SyncAll #1` 的时机仍不同（见 9.2）。

5. **metadata 并行化现状**：
   - M7 恢复了 `PARALLEL_HISTOGRAM`（`_fused_metadata_hist_partial` + barrier 2）
     与 `PARALLEL_SCATTER`（`_fused_metadata_scatter`）；`_fused_metadata_tables`
     并行构建 `all_bucket_offsets` / `send_dest_offsets`，`_fused_metadata_scatter`
     按 bucket 发布 `SCATTER_READY`。

### 9.2 当前仍与 AscendC 未对齐的差异

#### A. Phase / SyncAll / 屏障层

1. **仍有 `sync_block_all("all", 5)` 全核 barrier**
   - M7 在 Phase D（Cube GMM1/GMM2/SharedGmm2，AIV0 activation/serialize，
     AIV1 combine_send）结束后执行 `sync_block_all("all", 5)`，之后才进入 Phase H
     finalize。
   - AscendC URMA 的 `ProcessShared` 没有这种全核 finalize barrier：
     `SharedGmm2` 通过 per-group `sharedRoutedOutput[group]` 发布完成，
     `ReduceGeneric<FuseShared>` 按 token 依赖和 per-group shared counter 直接与
     shared 结果融合；MTE 路径也只有 AIV-only `SyncAll<true>`（在 routed stages/
     export counts 之后、shared GMM2/output 之前）和跨 rank handshake，而不是
     AIC+AIV 全核 barrier。
   - 影响：routed combine、SharedGmm2 和 finalize 无法按 token/group 重叠，
     finalize 必须等所有块/所有阶段全部结束。

2. **barrier 0/2 仍是全核 `"all"`，且语义位置不同**
   - `sync_block_all("all", 0)` 仅用于 BF16 input quant（vector 工作量），但同步了
     Cube 核；AscendC 的 URMA `PrepareDeviceRoutes` 把 quant/dequant、flag reset、
     route count 放在 **SyncAll #1** 一个边界内，MTE 解码路径另有 AIV-only
     `SyncAll<true>`。
   - `sync_block_all("all", 2)` 仅为 vector histogram 的完成，仍同步 AIC；AscendC
     对应的是 AIV-only 同步/route prepare 内部阶段，且没有单独的 all-core hist barrier。
   - 当前实现仍未使用 `"all_vector"`（语义上 ≈ `SyncAll<true>`）；虽然 small shape
     实测 `all_vector` 可能更慢（§6），但这里应明确是保留还是替换，不能把全核
     barrier 当成与 AscendC 对齐的等价物。

3. **终态本地 join / reset 时机**
   - AscendC URMA 在 route prepare 有 2 次 `SyncAll<false>`（或 decoupled BF16 的
     AIV software barrier），收尾有 `TraceLocalSync(3)`（`SyncAll<false>`）后才
     写 epoch 返回；MTE 需要时用 `SyncAll<true>`。
   - M7 没有 kernel 内终态 join；reset 在 `barrier 5` 之后、finalize 之前做，
     依赖 kernel 完成/同 stream 顺序保证下一次调用看到清零；这和 AscendC 的
     “route prepare 开头分布式 reset + SyncAll #1”时机不同，需确认：
     - 下一次 invocation 的首个 vector worker 是否可能早于上一轮 kernel 完成？同 stream
       下由 launch 顺序保证，单独看是成立；
     - 但 `pipe_flags` 中很多 slot 被 Phase A/Phase C 的 event 使用，reset 位置和
       AscendC `localFlags` / `sharedGmm1Done` 等 per-invocation 清零点应一一记录。

#### B. Shared 专家路径（SharedGmm1 / SharedActivation / SharedGmm2）

4. **SharedActivation 仍在 AIV0 串行链且排在 RoutedActivation 之后**
   - M7 Phase D 中 AIV0 顺序：
     `RoutedActivation (_fused_gmm1_epilogue_pipe)` →
     `if S>0: SharedActivation (_fused_shared_epilogue)` →
     `Gmm2 serialize (_fused_gmm2_serialize)`。
   - AscendC URMA 中 `SharedActivationState.TryOne` 在 AIV1 的
     `RunCooperativeAiv1` 中按 per-tile `sharedGmm1Done[groupTile]` 低优先级轮询，
     与 Pack / Dispatch / Reorder / Combine 交错，不占 AIV0 的 routed activation
     串行链；MTE 路径在 wave 中由 `TryRunSharedExpertActivation` 抢占式插入。
   - 当前虽然已有 `SHARED_GMM1_EVENT` block-local event，但 SharedActivation 仍要等
     routed activation 全部完成才运行，shared GMM2 也要等 Gmm2 serialize 之后的
     AIV0 控制流；这是与 AscendC 角色/优先级不一致的主要残差（§6 已列为 P0）。

5. **SharedGmm1 完成用单一 event id 复用，缺少 per-tile 完成 flag / FIX drain**
   - M7 的 `_fused_shared_gmm1_cube` 所有 shared tile 复用同一个
     `SHARED_GMM1_EVENT=12` 做 `sync_block_set`，AIV0 在 Phase D 才逐 tile
     `sync_block_wait`；期间 Cube 可能已产生多个 tile 的 set。
   - AscendC 是每个 `(group,tile)` 写独立 GM `sharedGmm1Done[groupTile]=1`，
     且 `SharedOutputBackend<First>` 在 FIX drain（`WaitFlag<FIX_S>`）之后才发布；
     Triton 需要确认 HIVM intra-block event 的计数深度/背压语义是否支持这种
     “Phase A 大量 set、Phase D 才逐 tile wait”，否则存在事件计数溢出/发布早于
     FIX store 完成的风险；更稳妥的是对齐 AscendC 的 per-tile done flag 或确保
     FIX drain 后再 set。

6. **SharedGmm2 完成仍未按 group 发布，依赖 barrier 5**
   - M7 `_fused_shared_gmm2_cube` 虽在每 `(s,mt)` tile 前等待
     `SHARED_BASE + s*m_tiles + mt` 的 activation counter 达到
     `cdiv(I_S, TILE_BN=128)`（这是 per-M32 block 粒度，比 AscendC per-M256 group
     更细），但每个 shared GMM2 tile 完成后没有发布 `sharedRoutedOutput[group]`
     或等价 per-group 完成计数；只能在 Phase D 结尾靠 `barrier 5` 保证全部完成。
   - AscendC `SharedOutputBackend<false>::Complete` 每个 N256 tile 完成
     `AtomicAdd(sharedRoutedOutput[group],1)`，`ReduceGeneric<FuseShared=true>`
     按 token 所属 M256 group 等 `sharedRoutedOutput[group] == H/256`，因此
     shared GMM2 与 routed reduce 可重叠；M7 的 barrier 5 + Phase H 做不到。

7. **Shared 逻辑 task/tile 粒度与 AscendC 的差异仍然存在**
   - M7：SharedGmm1 `BM32×N128`、SharedActivation `BM32×N128`（内部 32×64 两段）、
     SharedGmm2 `BM32×N128`、SharedGmm2/Activation 的 K 轴
     `pad_blocks=ceil64(I_S)*2`、`pad_k=pad_blocks*32`（即 K pad 到 64 的倍数），
     宿主对 `I_s` 不足 64 生成 pad_w2。
   - AscendC URMA：SharedGmm1/2 是 `M256 group`、`TileN=256`、完整 K 在 CATLASS
     内 L1/L0 double-buffer/UnitFlag 执行；SharedActivation 是 `M128 slice × N256`
     逻辑 task、内部 `64×N256` 子块；AscendC 要求 `I_s % 256 == 0`。
   - AscendC `SharedGmm1` 的 gate/up 是两个独立 `Projection`（N256 gate 后 N256 up），
     Triton 是同一 K loop 内共享 `x_tile` 的双 `tl.dot_scaled` 累加器；数值等价但
     内存访问/流水不同。
   - M7 仍用 `task_id % GRID`，没有 AscendC `FirstOwnedComputeTile` +
     GMM1 反向 residue / GMM2 group phase 旋转；SharedGmm2 task 顺序 `(s,mt,nt)`
     与 SharedGmm1/epilogue 的 `(s,nt,mt)` 也不同（当前无依赖所以功能正确，但若
     后续增加 per-tile `sharedGmm1Done`/group ready 标志需统一到 `SharedTaskAt`）。

8. **SharedAdd / Finalize 仍不是 AscendC 的 Reduce 融合**
   - M7 Phase H 在 barrier 5 后由所有 vector worker 做
     `B * ceil(H/1024)` 个 task：按 `k=0..K-1` 固定顺序 FP32 累加 `returned`（type0
     乘权），乘 `routed_scaling_factor`，再 `s=0..S-1` 加 `shared_out[s]`，一次 BF16
     写出；`pid==0` 更新 `stats`。
   - AscendC URMA `ReduceGeneric<S, FuseShared=true>` 按 token 等待 routed 依赖和
     所属 group 的 `sharedRoutedOutput == H/256`，把 shared 直接累加进同一个 Reduce
     循环；MTE 路径在 `UnpermuteTokens` 中按 token 等 per-group GMM2 counter 并循环
     `sharedExpertIdx`。M7 的 FP32 顺序/单次 BF16 写法一致，但**屏障、等待粒度、
     执行角色**不一致。

#### C. Routed 计算与通信流水

9. **Routed GMM1/GMM2 仍是“先全部 GMM1 再全部 GMM2”，没有 `ComputeBatchTask` 交错**
   - M7 Cube scope 顺序：`_fused_gmm1_cube`（全部 expert）→ `_fused_gmm2_cube`
     （全部 expert）→ `_fused_shared_gmm2_cube`。GMM2 内部保留 per-mblock 等待
     `pipe_flags[mb] == cdiv(I_R,TILE_BN)`，但同一个 AIC 不会在 GMM2 批次之间
     穿插后续 GMM1 批次。
   - AscendC URMA 用 host 规划的 `ComputeBatchTask`（GMM1/GMM2 batch 交错）+
     lookahead 在 `RunCubeAndPrologue` 中连续调度，`RunComputeFragment` 只按
     fragment 等 `inputScaleDone` / `activationDone`；MTE 用 wave 交错
     GMM1/GMM2/Combine。M7 没有等价的 batch 级交错调度。

10. **AIV0/AIV1 角色与 AscendC 仍不一致**
    - M7：
      - AIV0：metadata leader（pid0 sub0）、tables/scatter/pack 的一部分、
        `DispatchSend`、`RoutedActivation`、`SharedActivation`、`Gmm2 serialize`；
      - AIV1：pack 的一部分、`CombineSend`（仅 AIV1）；
      - 没有 `RunCooperativeAiv1` 的单循环优先级轮询，也没有 AIV1 的
        `SharedActivationState.TryOne` / Reorder。
    - AscendC URMA：AIV1（通信 worker + helpers）负责 Pack/Dispatch/Reorder/
      Combine/SharedActivation 的协作轮询，AIV0 负责 route summary/paired prologue/
      Reduce；MTE 路径也按 AIV role 切分。M7 把两条 activation 和 serialize 全部
      串行放在 AIV0，是后续结构对齐的首要差异。

11. **Routed GMM1→Activation→GMM2 / Combine 的完成粒度**
    - M7 已有：
      - GMM1 cube 每 tile `sync_block_set(event14, PIPE_FIX, PIPE_MTE2)`，AIV0
        `_fused_gmm1_epilogue_pipe` 按相同 task 顺序 `sync_block_wait`；
      - GMM2 cube 每 tile `sync_block_set(event13)`，AIV0 `_fused_gmm2_serialize`
        按相同 task 顺序 `sync_block_wait`，然后 quiet MTE + per-mb counter ADD；
      - AIV1 `_fused_combine_send` 按 `(src,le,mt)` 等 G2 counter（`dl.wait` acquire
        + `consume_token`），remote 用 `putmem_nbi` + quiet + `dl.notify`，self
        用本地 vector copy。
    - 与 AscendC 的差异：
      - AscendC AIC 与配对 AIV1 通过 direct FIX mailbox / `RoutedCompletionConsumer`
        消费 GMM1/GMM2 输出（输出直接进入 AIV1 UB 或被 reorder），并有
        `TileCompletion` 延迟一拍 FIX drain；M7 通过 GM workspace + block-local
        event + AIV0 中转，AIV0 承担 serialize 中继（且 AIV0 只有 sub0）；
      - AscendC `gmm2Done`/Reorder/Combine 按 fragment/group/cv 语义发布，M7 是
        per-M64-mblock `G2_BASE + mb` counter；self combine 仍由 AIV1 从
        `routed_out` 拷贝到 `returned`，AscendC 注释/SelfCombine 预留表示 self
        return 可由 GMM2 直接写（减少一次中转）；
      - M7 G2 完成和 shared 完成都受 Phase D barrier 5 约束，无法像 AscendC
        Reduce/Unpermute 那样按 token/group 提前开始消费。
      - M7 的 `event14/event13` 同样按 tile 复用单 event id；需要确认 intra-block
        event counter 深度/背压语义与 AscendC per-tile flag 的差别（见第 5 点）。

#### D. Metadata / Pack / Dispatch 协议

12. **Metadata 仍由单 leader `_fused_metadata` 串行部分收口**
    - `_fused_metadata`（`(pid==0) & (sub==0)` 唯一执行）负责 count exchange、
      recv_counts/expert_offsets/source_offsets/send_counts/bucket_offsets/mblock_offsets
      的串行生成，完成后写 `META_SLOT`；其他 vector worker 通过
      `sh.signal_wait_until(pipe_flags + META_SLOT*STRIDE, CMP_EQ, epoch)` 等待。
    - 虽然 M7 有 `_fused_metadata_hist_partial`（`PARALLEL_HISTOGRAM` 时 vector
      partial histogram + `barrier 2`）以及 `_fused_metadata_tables` 并行化
      `all_bucket_offsets/send_dest_offsets`、并行 scatter，但 **count/offset 主链仍
      是单核串行**；AscendC `PrepareDeviceRoutes` 由 AIV workers 执行
      `RouteOwnedExperts`，leader 只做 `RouteExpertPrefix`，并配合 SyncAll #1/#2。
    - `META_SLOT` 的等待是 raw `sh.signal_wait_until`（无 `dl.wait` acquire /
      `consume_token`），与 M7 新加的 table/scatter/pack wait 使用 `dl.wait` +
      token 的方式不一致；需要确认后续 `count_matrix`/tables 读取的可见性与编译
      重排安全性（AscendC 用显式 `WaitComputeFlag`/cache bypass 屏障）。

13. **Pack 任务粒度仍偏粗，且没有 AscendC 的按行/CV 均分**
    - `_fused_pack_ready_tiles` task 数为 `E_TOTAL * PACK_H_TILES`（`E_TOTAL=P*L`，
      `PACK_H_TILES=ceil(H/1024)`）；每个 task 在内部 `for r0 in range(0, count, BM)`
      串行处理整个 `(dst,le)` bucket 的所有行。
    - 当 E 小或 H≤1024 时只有很少 vector worker 有 Pack 工作（例如 smoke E=8、
      H=1024 → 8 个 task，而 `GRID_V` 为 56/64），与大 B/高 H 时负载不均；
      AscendC `PackOneRound` 把每轮虚拟行区间通过 `PackPartitionBegin` 均分给
      vector workers，并发布 per-peer/CV 的 `PackReadyFlag(peer,cv)` 行计数。
    - AIV0 同一控制流先跑完分配给自己的 Pack task 再进入 DispatchSend，AIV1 则直接
      进入 CombineSend；Dispatch 对每个 dst 还必须等所有 worker 的该 dst 全部
      `(le,ht)` Pack ready，因此只有有限重叠。AscendC 是 `RunCooperativeAiv1` 中
      Pack/Dispatch 有界 quantum 交错，Pack 完成一个 CV 即可 `TryDispatch` 发送。

14. **Dispatch 等待粒度是整 dst 的所有 bucket × 所有 hidden tile，不是 per-CV/row**
    - `_fused_dispatch_send` 对每个 `dst` 先等 `TABLE_DST_READY[dst]`，再等
      `le=0..L-1, ht=0..PACK_H_TILES-1` 的全部 `PACK_READY_BASE + b*PACK_H_TILES+ht`
      （`dl.wait` acquire + token），才发起该 dst 的 UDMA put；且发送循环按 `le`
      顺序整 bucket 发送。
    - AscendC `CooperativePeer::TryDispatch`/`PackReadyFlag` 按 per-peer/CV chunk
      等待行就绪，达到就绪行后即发一个 CV chunk（多 CV 合并有 `kMaxPutBytes`
      上限），Pack 与 Dispatch 真正流式重叠；M7 的 per-(b,ht) ready 保证了正确性，
      但粒度仍粗于 AscendC，且 `dst==RANK` self 分支还额外等全部 le/ht 后 quiet +
      `LOCAL_DISPATCH_SLOT` epoch SET。

15. **Combine 粒度与 self copy**
    - M7 AIV1 `_fused_combine_send` 按 `src` 等 `TABLE_SRC_READY`（`dl.wait` acquire
      + `consume_token(all_bucket_offsets)`），再按 `(le, mt)` 等 G2 counter
      （`dl.wait` acquire + `consume_token(gmm2_out)`），remote 用 `putmem_nbi`，
      self 用 `ROW_CHUNK=16, BH=256` 的本地向量 copy；这是 M5/M6 的流式 combine。
    - AscendC URMA 是 `CooperativePeer::TryCombine` + `DirectReorderWork`/
      `ConsumeIssuedReorders`，按 peer/CV span 重排/发送，self return 由 GMM2 直接
      写/不经过 self reorder；MTE 路径使用 wave Combine。M7 没有 self 直写优化，
      combine 也只覆盖 AIV1（sub1），未实现 AIV1 cooperative Pack/Dispatch 交错。

#### E. 数据布局 / 数值 / 能力差异（§5 仍然有效）

16. **数值/量化差异未变**：
    - SwiGLU：Triton `clip(-gate, -80, 80)` 后 `gate/(1+exp)*up`；
      AscendC URMA `SeparateSigmoid` 直接 `Exp(-gate)`，`sigmoid=1/den`，
      `gate*sigmoid*up`，且无 ±80 clip（非逐位一致）；
    - MXFP8 quant：AscendC BF16 指数位 + reciprocal scale BF16 乘 + CAST_RINT/SAT；
      Triton FP32 `log2/exp2` + clamp ±448；特殊值/NaN/Inf/scale=0 边界需对拍；
    - 共享权重布局：Triton host 转置为 `[S,K,N]` + N-major scale，`I_s` 不足 64 生成
      pad_w2/pad_w2_scale，kernel 用 `pad_k/pad_blocks`；AscendC URMA 是原始 ND
      `[N,K]` column-major 直接加载，无转置、`I_s % 256 == 0`；
    - BF16 输入：M7 全 `vpid` 量化一次到 `x_fp8_ws/x_sf_ws`（比 no-scope 的重复量化
      正确得多），但仍不是 AscendC MTE 的 quant communication-record 布局 +
      `PrepareSharedExpertInput` 拆分拷贝；URMA W8A8 shared 则直接读 `x/xScale`。
    - 能力面：Triton 支持 `S≤8`、独立 `I_s`（32 对齐）、`routed_scaling_factor`、
      type1 跳过 packed_w、kernel 内 stats；AscendC URMA `ProcessShared` 为
      `S≤1`，BF16 shared/W4A8 shared 变体不在 Triton 当前路径。

### 9.3 对齐优先级（沿用 §6 的分类）

1. **先解 A/B 的严重结构差异**：去掉/迁移 `barrier 5`（对齐 per-group
   `sharedRoutedOutput` + Reduce/Finalize 融合），把 SharedActivation 与
   routed activation 移出 AIV0 串行链，按 AscendC 角色拆分到 AIV1；
2. **再对齐共享/路由的细粒度完成协议**：SharedGmm1 per-tile done flag（或确认
   event counter + FIX drain 语义）、SharedGmm2 per-group completion、Routed
   GMM1/GMM2 batch 交错 `ComputeBatchTask`、direct reorder/self-return；
3. **最后处理 D/E 的协议与负载**：Pack 按行/CV 均分 + per-CV ready 行计数、
   Dispatch 按 CV/row 流式、metadata 分布式 count/prefix、`task_id % GRID` →
   `FirstOwnedGroupTile`/group phase 旋转，以及 §5/§6 已列出的 tile 粒度与数值
   对齐项（`all_vector`、M32×N128 vs M256×N256 等）。
