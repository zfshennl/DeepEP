# MegaMoE Triton 无 scope 版 vs AscendC：未对齐逻辑检查

> 对象：`experiments/megamoe/python/deep_ep_experimental/megamoe_triton/modules/fused.py`（当前 `HEAD`: `b4cc5f3 [DEV] M7+ no scope`）
>
> 对照：AscendC URMA `ProcessRouted` / `ProcessShared` 与 MTE A8W8 路径（`mega_moe_urma/`、`mega_moe/`）。
>
> 结论：无 scope 本身不是问题，当前版本有若干处不只是“去掉显式 scope”，而是**依赖/内存序/流水语义被改掉**；建议按 P0 → P1 → P2 修正。

---

## P0：正确性与内存序风险（建议先修）

### 1. `_fused_wait_eq` 丢失 `dl.wait` 的 acquire 语义和 token 数据依赖

- `fused.py:75-104` 是自定义 `aclshmem_signal_wait_until` 包装，返回的 call 结果在调用点全部被丢弃；例如 `metadata`、`pack`、`dispatch`、`combine`、`finalize` 都是 `_fused_wait_eq(...)` 后直接 `tl.load` 远端/payload 数据。
- 旧版是 `dl.wait(..., "sys", "acquire", waitValue=epoch)` + `dl.consume_token(ptr, token)`；triton-distributed 教程里也用 `consume_token` 把后续指针/store 地址和 wait 结果绑定（`gemm-reduce-scatter.py` 明确注释 “Make staging store address depend on wait”）。
- 现在后续 `count_matrix / bucket_routes / packed_x / gmm2_out / returned / shared_out` 的 load 与 wait 没有数据依赖；编译器是否保守不重排、是否保证 acquire 可见性都不能依赖。
- **修正**：恢复 `dl.wait` + `consume_token`（并确认/锚定 vector core），或者让 `_fused_wait_eq` 返回可被 `consume_token` / 地址计算使用的 token，并补必要的 fence/acquire；至少不能忽略返回值后直接读 payload。

### 2. `wait_shift` sentinel 机制会“静默错行”，且不是真等待

- `_fused_gmm1_cube`（`761-777`）、`_fused_gmm2_cube`（`1040-1056`）、`_fused_shared_gmm2_cube`（`1367-1375`）读取 `hist_partial` sentinel，若 `sentinel != epoch` 就把 `offs_m` 加 1。
- 如果自动 CV 同步没有把 vector sentinel store 排到 cube load 前面，结果不是卡住等待，而是**所有行整体偏移 1 行**，产生静默错误；AscendC 是 `WaitComputeFlag` 显式自旋等待，不会改 row 坐标。
- 同时这种 sentinel 只按 block 粒度发布，丢掉 per-MBlock / per-group 等待语义。
- **修正**：去掉 `offs_m + wait_shift` 这种地址扰动；改成真正的 readiness 等待（per-fragment / per-mblock / per-group flag 或 cube 侧显式 wait），失败/未就绪必须是等待或显式报错，不能偏移地址。

### 3. 单元素 `touch` 不能证明整个 tile / `shared_out` 已完成

- `_fused_gmm2_serialize`（`1126-1134`）每个 `(nt, mt)` tile 只 `tl.load(gmm2_out + row*ROW_STRIDE)` 读 col0，随后发布 G2 counter；但：
  - `nt > 0` 的 tile 实际写的是列 `[nt*BN, (nt+1)*BN)`，touch 读的是 col0，通常由 `nt=0` tile 写，不是当前待发布 tile；
  - 没有覆盖整个 M×N tile，仅靠 compiler alias/auto-CV 猜测依赖。
- `_fused_publish_shared_done`（`1482-1488`）也只读 `shared_out[0]`，但每 block 的 shared GMM2 可能写的是其他行/列；它只能证明“读到某个元素”，不能证明该 block 所有 `shared_out` tile 已完成。
- AscendC 在 `SharedOutputBackend::Complete` 里是 **FIX_S drain 后再发布 `sharedGmm1Done` / `sharedRoutedOutput` per-group counter**，GMM2 counter 也按 group/N tile 完成发布。
- **修正**：为 G2 / `shared_out` 增加真正的 per-tile / per-group 完成计数或 FIX drain 后的 ready flag；touch 至少要绑定到实际输出 tile 的全范围并确认编译出的同步粒度，不能依赖单一元素。

### 4. BF16 输入量化当前是重复计算 + 时序/可见性问题

- `_fused_pack_ready_tiles`（`559-579`）在 Pack 中对每个 routed slot、每个 hidden tile 重新量化 BF16 → 同一 token 被量化 K 次，且每个 hidden tile 重复算 scale；AscendC 是 `QuantizeLocalTokens` 对每个 token 只量化一次，routed/shared 复用同一份量化结果（MTE 路径 shared 只做 `PrepareSharedExpertInput` 拷贝）。
- `_fused_input_quant` 在 `1907-1911` 调用时传的是 `pid=sub, GRID=2`，而该函数在 **每个 program block 的 sub0/sub1 都执行**，即每个 block 都把完整 `[B,H]` 量化一遍写入同一个 `x_fp8_ws/x_sf_ws`：约 `GRID` 倍（28/32×）重复计算和并发写同一 GM workspace；且 `S==0` 时仍无条件执行。
- 更严重的是：sub0 在 `1889-1903` 已经等完所有 peer 的 `FLAG_DISPATCH` 后才进入 `_fused_input_quant`，所以 BF16 的 SharedGmm1 被整体推迟到**全 rank dispatch 完成后**；AscendC 输入量化在 route prepare 阶段完成，SharedGmm1 可以与 route/pack/dispatch 重叠，不会被 remote dispatch 完成阻塞。
- **修正**：在 kernel 开头用全 `vpid`（`GRID_V`）分布式量化一次 `x → x_fp8_ws/x_sf_ws`，发布 row/tile ready 标志；Pack 直接读取 FP8（或仅做 copy），SharedGmm1 复用同一量化结果；仅在 `BF16_INPUT & (S>0)` 时做 shared 所需量化，并确保跨 block 可见性。

### 5. `signal_op` / MTE `quiet_lowlevel` 的 core type 需要确认并锚定 VECTOR

- `_fused_wait_eq` 专门把 `signal_wait_until` 的 `distributed.core_type` 固定成 `"vector"`（因为 `libaclshmem_device` 里它标记为 `cube_or_vector`，mixed kernel 可能被复制到 AIC/AIV）。
- 但 `sh.signal_op` 在 `libaclshmem_device.py` 中也是 `cube_or_vector`，MTE 的 `quiet_lowlevel` 也是 `cube_or_vector`；当前代码里 `signal_op` / `quiet_lowlevel` 没有类似 vector 锚定（如 `220-225`、`348-353`、`418-423`、`616-624`、`930-934`、`1491-1494`、`1575-1580`、`1621-1625` 等）。
- 如果自动 CV 把某个 `signal_op` 也放到 AIC 执行，会出现通知提前/重复、`ACLSHMEM_SIGNAL_ADD` 计数翻倍（`wait EQ` 可能永久等不到或过早通过）。
- **修正**：像 `_fused_wait_eq` 一样给 `signal_op`（及必要的 `quiet_lowlevel`）做显式 vector builtin/属性锚定，并检查编译后 IR 中这些 op 只出现在 VECTOR 流。

---

## P1：与 AscendC 流水语义不对齐

### 6. Routed GMM2 又退化成“全量 activation barrier”

- `_fused_wait_routed_activation`（`1420-1443`）把所有 `(g, mt)` 的 activation counter 全部等完，才写一个 block sentinel；`_fused_gmm2_cube` 只检查 sentinel，不再按 mblock wait。
- AscendC URMA `RunComputeFragment` 是 per-fragment/group 等待 `inputScaleDone` / `activationDone`，`ComputeBatchTask` 还会交错 GMM1/GMM2 batch；至少应保持旧 M6 的 per-mblock 等待，否则一个慢专家/尾块会阻塞全部 GMM2，GMM1→Activation→GMM2 流水退化。
- **修正**：恢复 per-mblock（或 per-fragment/group）activation-ready 检查，Cube GMM2 在具体 mblock 计算前等待；若要无 scope，需找到不会把地址改错的 per-fragment wait/sentinel 协议（或者保留少量显式 cv sync），不要用全局等完。

### 7. SharedGmm2 / Finalize 同样把 per-group 依赖收成全局

- `_fused_wait_shared_activation`（`1447-1466`）等待所有 `(s,mt)` 的 shared activation counter，才写 sentinel 给 `_fused_shared_gmm2_cube`；AscendC 是每个 M256 group 在发起该 group 的 SharedGmm2 前等待 `sharedActivationDone[group]`，不同 group 可以流水。
- `_fused_finalize`（`1665-1666`）等待 `SHARED_DONE_SLOT == GRID`，相当于把 `SharedGmm2` 完成做成全局 barrier；AscendC URMA 是 Reduce 按 token 所属 group 等 `sharedRoutedOutput[group] == H/256`，MTE 是 Unpermute 按 token 等 per-group gmm2 counter，能与 routed reduce 重叠。
- **修正**：SharedGmm2 按 `(s, mt)` / group 等待，发布 per-group completion 计数；Finalize 按 token/group 等待实际使用的 shared 组，不要用单个全局 `SHARED_DONE_SLOT` 计数。

### 8. SharedActivation 的放置和角色与 AscendC 反向

- 当前源码顺序：metadata/tables/scatter/pack/dispatch 等待在 vector 上先执行，之后才 `if sub==0: _fused_shared_epilogue`（`1924-1929`）；即 SharedActivation 在 AIV0 上串行排在 dispatch wait 之后，且 shared epilogue 只在 sub0。
- AscendC URMA 中 `SharedActivationState.TryOne` 在 AIV1 cooperative loop 里按 per-tile `sharedGmm1Done` 低优先级轮询；MTE 中 `TryRunSharedExpertActivation` 也与 dispatch/combine 交错。SharedGmm1 完成 tile 即可消费，不必等 dispatch 全 rank 完成，也不占 AIV0 的 routed activation 串行链。
- 另外 `_fused_wait_shared_activation` 放在 routed `gmm2_serialize` 之后，导致已经是 sentinel 的 shared activation 仍要等 routed 链，SharedGmm2 启动被不必要的路径拖住。
- **修正**：把 SharedActivation 从 AIV0 串行链移出/前移，按 `(s, mt)` / tile `sharedGmm1Done` 异步消费（可放 AIV1 协作轮询，与 Pack/Dispatch/Combine 优先级轮转）；SharedGmm2 的 wait 不要排在 routed serialize 之后。

### 9. 无 scope 后失去 per-tile GMM1/GMM2 → Activation/Serialize 的细粒度 handoff

- `_fused_gmm1_cube` 写 `routed_out`、`_fused_gmm1_epilogue_pipe` 读 `routed_out`；`_fused_gmm1_cube`/`_fused_shared_gmm1_cube` → epilogue 都是靠 compiler 自动 CV sync 的 GM buffer 依赖，没有 AscendC 的 per-tile `gmm1Done` / `FIX drain` 语义（也没有旧 M6 的 `sync_block_set/wait` per tile）。
- 结果可能是 compiler 在 buffer 级别插入一个粗同步，整个 GMM1 loop 完成后才放行 vector loop，丢失 tile 级流水；需检查生成 IR 的 CV event 粒度，确认不是 “whole-buffer fence”。
- **修正**：对 GMM1→Activation、GMM2→Serialize 保留/恢复 per-tile 或 per-mblock 完成协议（对齐 AscendC `gmm1Done` / `gmm2Done` 或 `TileCompletion` 延迟一拍 FIX drain），不要依赖单个 touch 元素。

### 10. Routed GMM1/GMM2 没有 AscendC 的交错调度

- 当前 Cube 源顺序是全部 `_fused_gmm1_cube` 后再 `_fused_gmm2_cube`，且如上被全局 activation wait 隔开；AscendC URMA 通过 host 规划 `ComputeBatchTask` 交错 GMM1/GMM2 batch，实现 GMM1 下一批与 GMM2 上一批重叠。
- **修正**：引入 AscendC 式 `ComputeBatchTask` / lookahead 调度（无 WAVE），或将任务列表按 fragment/group 生成，使 Cube 可以在 GMM1/GMM2 间切换时只等待对应 fragment 的 `inputScaleDone` / `activationDone`。

---

## P2：负载均衡、任务粒度与清理项

### 11. Metadata 仍由单 leader 串行，且并行 histogram 实际被禁用

- `_fused_metadata` 只在 `(sub==0)&(pid==0)` 执行（`1834-1846`），且硬编码 `PARALLEL_HISTOGRAM=False`（`1842-1844`）；`_fused_metadata_hist_partial`（`281-308`）成为死代码，host 的 `use_parallel_histogram`（`2194/2434`）未生效。
- AscendC `PrepareDeviceRoutes` 是 `RouteOwnedExperts` 分布到所有 AIV（每个 worker 负责一部分专家），leader 只做 `RouteExpertPrefix`；`ResetInvocationFlags` 也由所有 AIV 分担。
- 当前 leader 还要单核清零 `PIPE_SLOT_COUNT`（含 `E*PACK_H_TILES` 等上千槽位）并串行扫描所有 slots 做 histogram/send tables；这是明显回退，且与 AscendC 不一致。
- **修正**：恢复分布式 histogram/route count（用 `GRID_V` 或 expert 分片），PIPE flags 重置按 vpid 分担或改为 epoch 检查避免清零；`hist_partial` 若要复用为 sentinel scratch，必须和 histogram 区域隔离，不能把 `PARALLEL_HISTOGRAM=True` 打开后覆盖。

### 12. Pack 任务粒度和 Dispatch 等待粒度过粗

- `_fused_pack_ready_tiles` 的 task 数只有 `E * PACK_H_TILES`（`521-527`），每个 task 在内部循环整个 bucket 的所有 rows（`for r0 in range(0,count,BM)`）；当 `E` 小或 `H<=1024` 时只有少量 worker 干活（例如 smoke E=8、H=1024 仅 8 个 task，而 AscendC Pack 会把虚拟行区间均分到所有 vector worker）。
- `_fused_dispatch_send` 对每个 `dst` 等完该 dst 的**所有** `le × PACK_H_TILES`（`662-670`）才开始发送；AscendC 是按 CV/row 前缀就绪逐块发，Pack 与 Dispatch 可重叠。
- **修正**：Pack task 增加 row-chunk/CV 维度（`(bucket, row_chunk, h_tile)` 或按总行均匀切给 worker），用 per-bucket/per-CV 已发包行数（而非单 epoch 的 all-ht flag）通知 Dispatch；Dispatch 按 bucket/CV 等待并立即 putmem，保持 Pack→Dispatch 流式。

### 13. 任务归属 `task_id % GRID` 仍未对齐 URMA 的 group phase/ownership

- Shared/routed cube 和 epilogue 仍是 `task_id % GRID` 线性取模（如 `_fused_shared_gmm1_cube` / `_fused_shared_epilogue` `1034-1048`、`1300-1330`），没有 AscendC `FirstOwnedComputeTile` + GMM1 反向 residue / group phase 旋转；小 B、不规则 group/tail M 时容易负载共振。
- **修正**：按 AscendC 用全局 tile ownership cursor + `FirstOwnedGroupTile` / 反向 residue 分配；同时评估 `M32×N128` / activation `M32×N64` vs AscendC `M256×N256` 的 tile 自适应（大 B 增大 M/N，小 B 保并行度）。

### 14. 已对齐/无需回退的部分（供避免误改）

- SelfDispatch 由 Pack 直接写 `recv_x/recv_sf/recv_w` 并跳过 `packed_*`；
- type0 跳过 `packed_w/recv_w`；
- `_fused_metadata_scatter` / bucket scatter 的分桶稳定顺序与 `bucket_routes/scatter_map/route_pos` 语义；
- SharedGmm1 与 SharedEpilogue 的 task ownership 顺序已改成一致 `(s,nt,mt)`（`_fused_shared_epilogue` 从 M32×N64 改为匹配 M32×N128 tile 并拆 BNV 64），方向是对的；
- `RoutedGmm1` / `RoutedActivation` / `RoutedGmm2` 的 mblock 计数公式本身与 AscendC/Triton 旧版一致，问题在于**等待被收成全局**和**发布依赖靠 touch/wait_shift**，不是计数公式本身。

---

## 建议修复顺序

1. 先修 **P0 1/2/3/4/5**（否则可能正确性或挂死）；
2. 再修 **P1 6/7/8**（恢复 AscendC 的 per-fragment/per-group 流水和 shared/AIV1 角色）；
3. 最后处理 **P2 11/12/13** 的负载均衡与 metadata/pack 并行度。
