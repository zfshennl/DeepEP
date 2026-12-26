# AscendC MegaMoE Phase 流程与事件连线报告（URMA / DSV4.1）

> 报告对象：`experiments/megamoe/csrc/kernels/mega_moe_urma/`、`plan_urma.cpp`、`urma_dual_path.hpp`、`megamoe_session.cpp`
>
> 场景：DSV4.1（`H=5120, I=2304, E=384, K=6, S=1, I_s=2304, activation_clamp=10, topk_weights_type=0`），routed W4A8（FP4 E2M1 权重 + MXFP8 E4M3 激活）、shared FP8 E4M3 权重。主入口 `ProcessShared`（S=1）。
>
> 视角：**按 Phase 顺序展示 Cube / AIV0 / AIV1 的任务、GM 读写、跨 rank 通信、等待/发出事件，并把跨阶段、跨 rank 的通信与信号显式连线。** 计算数学（CATLASS GMM、SwiGLU 数值、W4 dequant）视为不透明模块，只保留其边界端口（读取/写入/触发/完成）。

---

## 0. 结论与读法

1. **用“模块-连线-事件”建模是正确的，且非常适合 MegaMoE 这类算子**：
   - 计算函数（GMM、Activation、Reduce、Pack）是**模块**；
   - GM/symmetric 缓冲区、URMA/MTE 传输、本地 flag 是**连线（wire）**；
   - 一个模块的完成/就绪通过事件（event）触发下一个模块，整个 kernel 是一个由 `wait(event) -> action -> emit(event)` 组成的事件驱动网络；
   - 与 Verilog 的差异在于：这里不是单一时钟的组合/时序逻辑，而是 **多时钟域异步事件网络**（Cube/AIV0/AIV1 各自推进，跨 rank 异步）；事件既有 **持久电平 flag（epoch/counter）**，也有 **一次性握手（FIX full/empty）** 与 **排队传输（URMA QP/CQE）**。
2. **Phase 是因果阶段，不是全局同步屏障**：
   - P1/P2 有路由准备屏障（非解耦路径 2 次本地 `SyncAll`；解耦路径 AIV-only sync）；
   - P4–P9 在真实执行中大量重叠，所有推进由 CV/M256 group 级事件驱动；
   - 只有 P10 收尾有最终本地 join 和 epoch 发布。
3. **跨 rank 的主干线只有 3 组**：
   - 路由元数据：`RouteExchange`（MTE 写对端 `routeInbox/routeReady`）→ 对端 AIV0 `RouteSummary`；
   - Dispatch：URMA PUT `X + Scale` → SO `dispatchReady[src][cv]` → 对端 `AreGroupInputsReady/GatherInputScale` → GMM1；
   - Combine：URMA PUT `Y(BF16)` → SO `combineReady[dst][cv]` → 源 rank `Reduce`；
   - 另有 start/finished 两条阶段握手：`phase0 start` 和 `phase1 finished`。
4. **self 路由（本 rank token 命中本 rank 专家）是特殊的本地 shortcut**：
   - Pack 直接写本 rank `SYM.rxX/rxS` 并只发布 `WS.packReady`，不走 Dispatch；
   - GMM2 scatter 直接写本 rank `SYM.retY`，本地写 `SYM.combRdy[rank][cv]`，不走 Combine PUT；
   - 但 self 仍计入 `packReady`、`gmm2Done`、`combineReady`、`ReorderDone` 等事件闭环。

---

## 1. 建模方法：Actor / Module / Wire / Event（Verilog-like）

### 1.1 四层抽象

把用户提出的“计算模块为底层、通信为连线层、模块事件触发”细化为四层：

```text
+--------------------------------------------------------------+
| Event/Scheduler Layer  事件总线：wait(predicate) -> run -> emit |
+--------------------------------------------------------------+
| Wire/Channel Layer     跨核/跨 rank/片上通道 + 本地 flag/credit  |
+--------------------------------------------------------------+
| Module Layer           计算/打包/搬运/激活/归约等不透明模块      |
+--------------------------------------------------------------+
| Memory Contract Layer  GM region + symmetric region + port     |
+--------------------------------------------------------------+
```

| 概念 | 本算子中的实例 | 建模字段 |
| --- | --- | --- |
| **Actor** | Cube 核、AIV0 核、AIV1 peer owner、AIV1 helper、远端 rank 的对应 actor | `rank`, `core_type`, `core_id`, `role` |
| **Module** | `ResetFlags`, `InputQuant`, `RouteBuckets`, `RoutePrefix`, `RouteExchange`, `RouteSummary`, `Pack`, `Dispatch`, `GatherInputScale`, `Gmm1/Activation`, `Gmm2/Scatter`, `Combine`, `Reduce`, `SharedGmm1/Activation/Gmm2` | `trigger_events`, `gm_ports`, `comm_ports`, `wait_events`, `emit_events` |
| **Wire** | URMA RO payload、URMA SO flag、MTE control、FIX UB mailbox、W4 L1 B slot、本地 flag/counter、ring credit | `src`, `dst`, `transport`, `offset/size`, `order`, `capacity/credit` |
| **Event** | `dispatchReady == epoch`、`PackReady >= rows`、`FIX full`、`gmm2Done >= 20`、`phase1 finished >= epoch` | `id`, `address`, `predicate`, `generation(epoch)`, `scope`, `ack` |

### 1.2 重要的建模修正/优化

1. **区分三种“事件语义”**（不要全画成同一种线）：
   - **Level/epoch flag**：`SYM.dispRdy`、`SYM.combRdy`、`SYM.p0/p1`，持久值，可多次轮询；语义是 `== epoch` 或 `>= epoch`；
   - **Counter/credit flag**：`WS.packReady`、`WS.inputScaleDone`、`WS.activationDone`、`WS.gmm2Done`、`WS.gmm2SlotFree`、`WS.shared*Done`，是累加计数/阈值；
   - **Pulse/intra-core handshake**：FIX mailbox `full/empty`、W4 L1 B slot `full/empty`，是单次 token 的生产者-消费者握手，不等价于 GM flag。
2. **区分“payload 线”和“事件线”**：
   - payload 线：`URMA RO PUT` 写 GM/symmetric 区域；
   - 事件线：`SO publish/atomic add` 写 128B flag、`MTE PublishDone` 写 start/routeReady、本地 atomic counter；
   - 二者通过 `event_id` 绑定，但不能用 payload 的到达代替事件线的可见性（反之亦然）。
3. **Generation/epoch 是全局时间基准**：
   - 每个 invocation 设备端 `epoch = SYM.epoch + 1`，结束时写回；
   - 所有跨 invocation 复用都通过 `== epoch` / `>= epoch` 区分旧值；
   - 建模时必须把 `epoch` 当成 generation 字段，而不是普通 1-bit valid。
4. **同一物理 AIV1 有两种角色**：peer owner（`EP-1` 个，独占 QP/Combine/Dispatch）与 helper（Pack/ScaleGather）；模型应拆开，否则会把同一 core 的不同优先级任务混成一个模块。
5. **Buffer capacity/backpressure 必须建模**：包括 64 组 activation ring、16-CV/peer gmm2Output ring、SQ/CQ 深度、单缓冲 `routeInbox`/`rxX/rxS`；事件图中的“复用等待”体现为 credit 回边。
6. **Transport ordering 必须作为 wire 属性**：
   - `RO PUT` 无序；`SO publish` 与同 QP 前序 RO 强序；`quiet/drain` 只保证本端完成，不保证远端应用已消费；
   - MTE `PublishDone` 是控制面，和 URMA payload 是不同 wire；
   - FIX/L1 槽是片上同步，不是 GM 竞争。
7. **可直接工程化的模块接口模板**（Verilog-like 伪声明）：

```text
module <Name> (
    // 触发：必须同时满足
    trigger:   [wait_event(...)],
    // GM 端口（只声明本模块真正读写的区域）
    in_gm:     [REGION(...)],
    out_gm:    [REGION(...)],
    // 通信端口
    tx_wire:   [URMA_RO/URMA_SO/MTE/FIX/L1/SYNC(...)],
    rx_wire:   [URMA_RO/URMA_SO/MTE/FIX/L1/SYNC(...)],
    // 输出事件（供后续模块 wait）
    emit:      [EVENT(...)]
);
```

### 1.3 命名与缩略语（后文表格统一使用）

**GM 区域缩写**

| 缩写 | 物理位置 | 含义 |
| --- | --- | --- |
| `SYM.rxX` | 对称窗口 `receiveXOffset` | Dispatch 接收的 X（FP8 E4M3，按源 rank 分区） |
| `SYM.rxS` | 对称窗口 `receiveScaleOffset` | Dispatch 接收的 scale（E8M0<br>type=1 尾部含 FP32 权重） |
| `SYM.retY` | 对称窗口 `returnYOffset` | Combine 回传的 BF16 行（按源 rank 展开行号索引） |
| `SYM.dispRdy[src,cv]` | 对称窗口 `dispatchReadyOffset` | 128B/CV，`== epoch` |
| `SYM.combRdy[dst,cv]` | 对称窗口 `combineReadyOffset` | 128B/CV，`== epoch` |
| `SYM.p0[src]` | `barrierOffset + (0*EP+src)*128` | start：`>= epoch` |
| `SYM.p1[src]` | `barrierOffset + (1*EP+src)*128` | finished：`>= epoch` |
| `SYM.rin[src]`, `SYM.rRd[src]` | `routeInboxOffset`, `routeReadyOffset` | 源 rank 的 route mailbox（1024B）与 ready（128B） |
| `SYM.epoch`, `SYM.sync1/2` | `epochOffset + 0/128/256` | 持久 epoch 与解耦 AIV sync |
| `WS.expX`, `WS.expS` | 本地 workspace | Pack 后待发 X / scale |
| `WS.inv` | 本地 workspace `reduceIndex` | `flatRoute -> expandedRow` |
| `WS.expRoutes`, `WS.hist`, `WS.offsets`, `WS.counts` | 本地 workspace | 专家桶、直方图、出站前缀 |
| `WS.routeInfo`, `WS.routeCfg`, `WS.batches`, `WS.tasks` | 本地 workspace | 路由摘要、动态配置、计算批/任务 |
| `WS.packReady[peer,cv]` | 本地 workspace | Pack 完成行数（每 peer/CV） |
| `WS.inputScaleDone[g]`, `WS.actDone[g]`, `WS.gmm2Done[g]` | 本地 workspace | M256 组阶段完成计数 |
| `WS.act`, `WS.actS`, `WS.gather`, `WS.gatherW` | 本地 workspace | routed 激活/scale、compact scale/可选权重 |
| `WS.gmm2Out` | 本地 workspace | GMM2 输出（Direct ring 或 linear） |
| `WS.gmm2SlotFree[peer,slot]` | 本地 workspace | Direct CQE 回收的 ring 信用 |
| `WS.gmmIssued[core]` | 本地 workspace | AIC→AIV1 FIX 已提交序列 |
| `WS.sharedGmm1`, `WS.sharedAct`, `WS.sharedActS`, `WS.sharedOut` | 本地 workspace | shared 中间/输出 |
| `WS.sharedGmm1Done`, `WS.sharedActDone`, `WS.sharedRoutedOut` | 本地 workspace | shared 阶段 flag |
| `WS.localFlags` | 本地 workspace | 本地计数/join token（RouteSourcesDone、AicDone、ReorderDone、IncomingDone、PackDone 等） |
| `EXT.*` | 用户传入张量 | `x/xScale/topkIds/topkWeights/w1/w2/s1/s2/sharedW/sharedS/y/expertCounts` |
| `SQ/CQ/WQE/DB` | Direct UBC_CTP 设备内存/队列 | Direct 路径的发送队列/完成队列/门铃<br>标准路径由 SHMEM SDK 管理 |

**事件/线命名**

后文事件编号格式：`EV<phase>-<NAME>`；跨 rank 发送标 `TX(...)`，接收/等待标 `RX(...)`。

---

## 2. 全局 Actor、模块与连线总图

### 2.1 Actor 与静态任务

| Actor | 数量/身份 | 常驻职责（模块） |
| --- | --- | --- |
| **Cube (AIC)** | 28 个（每个 block 1 个） | `SharedGmm1`、`RoutedGmm1`、`RoutedGmm2`、`SharedGmm2`<br>与配对 AIV0 共享 W4 L1 B 槽，与配对 AIV1 共享 FIX UB mailbox |
| **AIV0** | 28 个（每个 block subblock 0） | `Reset/Quant/RouteBuckets`、`RoutePrefix`、`RouteSummary`、W4 dequant prologue、`Reduce` |
| **AIV1-peer** | `EP-1` 个 block（`block < comm`<br>EP4 双 QP 时 `2*(EP-1)` 活跃） | `PublishPeerStart`、`TryDispatch`、`TryCombine`、self CV 轮转、`ObserveIncomingCompletion`、`Quiet`<br>**同时**消费配对 Cube 的 FIX tile |
| **AIV1-helper** | `28 - (EP-1)` 个（EP8=21，EP16=13） | 启动/稳态 `Pack`、`GatherInputScale`、低优先级 `SharedActivation`<br>也消费配对 Cube 的 FIX tile<br>S=1 时参与 Reduce |
| **远端 Peer actors** | 其他 rank 的上述 actors | 接收路由 mailbox / Dispatch / Combine，回传 Combine / phase1 finished / 路由 mailbox |

> 注：DSV4.1 S=1（`ProcessShared`）中 **S=1 全部 56 个 AIV 参与 Reduce**；通信 owner 在 Reduce 之后还要完成 `ObserveIncomingCompletion` + `Quiet`。S=0 `ProcessRouted` 中通信 owner 不进入 reducer（见附录 A）。

### 2.2 连线类型

| Wire/Channel | 方向 | 搬运内容 | 顺序/语义 | 对应事件 |
| --- | --- | --- | --- | --- |
| **W-ROUTE (MTE)** | 源 rank → 目标 rank（含 self） | `routeInbox` payload `{base u64, counts[L+1]}` | MTE DataCopy<br>完成后再写 routeReady<br>L2 cache disable | `EV2-ROUTE-TX/RX` |
| **W-START (MTE)** | rank → 每个 peer | 128B start slot 写 epoch（32B 有效） | MTE PublishDone<br>同 slot 精确 epoch | `EV3-START-TX` / P4 `EV4-DISP-START-RX` / P8 |
| **W-DISP-X (URMA RO / WQE)** | 源 rank → 目标 rank | FP8 X `rows*H` B | 同 QP（标准 QP0 / Direct SQ） | `EV4-DISP-X-TX` → P5/P6 读 `SYM.rxX` |
| **W-DISP-S (URMA RO / WQE)** | 源 rank → 目标 rank | E8M0 scale `rows*stride` B | 同 W-DISP-X QP，先于 SO flag | `EV4-DISP-S-TX` |
| **W-DISP-RDY (URMA SO)** | 源 rank → 目标 rank | 写 `SYM.dispRdy[src,cv] = epoch` | 强序于同 QP 的 X/Scale<br>Direct 为一 WQE 批量多 CV | `EV4-DISP-RDY-TX` ↔ `EV5-DISP-RDY-RX` |
| **W-COMB-Y (URMA RO / WQE)** | 专家 rank → 源 rank | BF16 Y `rows*2H` B（≤128 行/批） | 同 QP<br>按 `WS.gmm2Done` ready 前缀提交 | `EV8-COMB-Y-TX` ↔ P9 Reduce 读 `SYM.retY` |
| **W-COMB-RDY (URMA SO)** | 专家 rank → 源 rank | 写 `SYM.combRdy[dst,cv] = epoch` | 该 CV 全部 BF16 PUT 之后强序发布 | `EV8-COMB-RDY-TX` ↔ `EV9-COMB-RDY-RX` |
| **W-P1-FIN (URMA SO)** | 专家 rank → 源 rank | 写 `SYM.p1[rank] = epoch` | 该 peer 的全部 Combine CV 发完（含双 QP drain） | `EV8-P1-FIN-TX` ↔ `EV10-P1-FIN-RX` |
| **W-FIX (片上 UB mailbox)** | Cube ↔ 配对 AIV1 | GMM1/GMM2 输出 tile（BF16 UB 128KiB） | single-slot full/empty cross-core sync | `EV6/EV7-FIX-FULL/EMPTY` |
| **W-L1-B (片上 L1 slot)** | AIV0 ↔ 配对 Cube | W4 dequant 后的 L1 B 权重槽 | B slot full/empty cross-core sync | P6/P7 W4 prologue 握手 |
| **W-SIG-LOCAL** | 本卡各核/各 AIV | workspace 计数/flags | atomic add / threshold / bypass DCache | `EV4-PACK-RDY`、`EV5-GS-DONE`、`EV6-ACT-DONE`、`EV7-SC-DONE`、`EV8-SHARED2-DONE`、`EV10-INCOMING` |
| **W-CREDIT** | 消费者 → 生产者 | ring 空闲信用 | 64 组 activation ring、16-CV gmm2Output ring | `EV6-ACT-RING-FREE`、`EV7-GMM2-RING-FREE`、`EV8-SLOT-FREE` |

### 2.3 角色与连线总图

```mermaid
flowchart TB
    subgraph RANK["Rank r：MIX kernel (28 Cube + 28 AIV0 + 28 AIV1)"]
        AIC["Cube / AIC 0..27<br/>SharedGmm1<br/>RoutedGmm1/Gmm2<br/>SharedGmm2"]
        AIV0["AIV0 0..27<br/>Reset/Quant/Route<br/>RoutePrefix/RouteSummary<br/>W4 dequant<br/>Reduce"]
        AIV1P["AIV1 peer owners 0..EP-2<br/>PublishStart<br/>Dispatch / Combine / Quiet"]
        AIV1H["AIV1 helpers EP-1..27<br/>Pack / ScaleGather<br/>SharedActivation / Reduce"]
        SYM["SYM 对称窗口<br/>rxX rxS retY<br/>dispRdy combRdy p0 p1<br/>rin routeReady epoch"]
        WS["WS 本地 workspace<br/>expX/expS inv expRoutes routeInfo<br/>act/actS gmm2Out rings<br/>all local flags/credits"]
    end

    PEER["Peer ranks (p != r)"]

    AIC <-->|"W-FIX full/empty<br/>GMM1/GMM2 tile"| AIV1P
    AIC <-->|"W-FIX full/empty"| AIV1H
    AIC <-->|"W-L1-B full/empty<br/>W4 weight dequant"| AIV0

    AIV1P -->|"W-ROUTE / W-START<br/>MTE control"| PEER
    AIV1P -->|"W-DISP-X/S (RO)<br/>W-DISP-RDY (SO)"| PEER
    AIV1P -->|"W-COMB-Y (RO)<br/>W-COMB-RDY/P1-FIN (SO)"| PEER
    PEER -->|"MTE/URMA 写入<br/>rank r 的 SYM"| SYM

    AIV0 -->|"读 routeInbox/routeReady<br/>写 epoch/sync/flags"| SYM
    AIV1P -->|"读 dispRdy/combRdy/p0/p1<br/>写 self retY/combRdy"| SYM
    AIV1P --> WS
    AIV1H --> WS
    AIV0 --> WS
    AIC --> WS
    SYM --> AIC
    SYM --> AIV0
    SYM --> AIV1H
```

### 2.4 多 rank fan-out / fan-in 视角

```mermaid
flowchart LR
    subgraph SRC["源 rank r（持有 token）"]
        P["Pack + Dispatch owner p1<br/>行区间 outgoing[p1]"]
        Q["Pack + Dispatch owner p2<br/>行区间 outgoing[p2]"]
        SR["Reduce 读 retY/各 CV"]
    end

    subgraph D1["专家 rank p1 对称窗口"]
        RX1["SYM.rxX/rxS<br/>source=r 行区"]
        G1["GMM1/GMM2 → gmm2Out"]
        C1["Combine owner r<br/>SYM.retY[returnBase[r]...]"]
    end

    subgraph D2["专家 rank p2 对称窗口"]
        RX2["SYM.rxX/rxS<br/>source=r 行区"]
        G2["GMM1/GMM2 → gmm2Out"]
        C2["Combine owner r<br/>SYM.retY[returnBase[r]...]"]
    end

    P -->|"URMA RO X/S + SO dispRdy[r,cv]"| RX1
    Q -->|"URMA RO X/S + SO dispRdy[r,cv]"| RX2
    RX1 --> G1 --> C1
    RX2 --> G2 --> C2
    C1 -->|"URMA RO Y + SO combRdy[p1,cv]"| SR
    C2 -->|"URMA RO Y + SO combRdy[p2,cv]"| SR
```

---

### 2.5 各模块实际使用的 AIC / AIV 核数

> 默认平台按本仓 `kAic=28` / `kVectorCores=56` 计算（28 个 AIV0 + 28 个 AIV1）。若实际平台 AIC 数为 `C`，把下表的 28 替换为 `C`，AIV1 总数替换为 `C`。
>
> 记 `P = EP`、`comm = P - 1`、`activeComm = (P==4 且启用 Direct CLOS+FullMesh 双 QP) ? 2*comm : comm`、`helpers = 28 - activeComm`。DSV4.1 典型值：EP8 为 `comm=activeComm=7, helpers=21`；EP16 为 `comm=activeComm=15, helpers=13`；EP4 为 `comm=3`，单 QP 时 `activeComm=3, helpers=25`，Direct 双 QP 时 `activeComm=6, helpers=22`。

| 模块/函数 | 所属 Phase | AIC 核数 | AIV 核数（AIV0 / AIV1） | 实际使用说明 |
| --- | --- | --- | --- | --- |
| `MegaMoeUrmaPrologue` / `ReadGmByPassDCache` | P0 | 28 | 56（28 / 28） | 所有核读取 epoch 并初始化本地状态 |
| `ResetInvocationFlags` / `QuantizeInputBf16ToMxfp8` / `RouteOwnedExperts` / `InvalidateRouteSummary` | P1 | 0（SyncAll 时 AIC 28 参与） | 56（28 / 28） | reset、量化和专家桶由全部 AIV 分工完成<br>AIC 只做 routeInfo DCCI 和本地 barrier |
| `RunSharedGmm<true>`（SharedGmm1） | P1 / P3 | 28 | 0（0 / 0） | AIC 按 shared group 分摊 tile<br>DSV4.1 bs≥8192 时 28 个 AIC 都有 tile |
| `RouteExpertPrefix` | P2 | 0 | 1（1 / 0） | 仅 block0 AIV0 执行前缀和 |
| `RouteExchange` | P2 | 0 | P（P/2 / P/2） | 仅 `LocalWorkerIndex < P` 的 AIV 发送<br>EP4=4（2/2），EP8=8（4/4），EP16=16（8/8） |
| `RouteLocalConfig` | P2 | 28（非解耦时） | 56（28 / 28） | 非解耦路径所有 84 核执行<br>解耦路径仅 AIV 56 核执行，AIC 通过 Acquire 读取 |
| `RunAiv0RouteSummary`（`ReadRouteSource` / `BuildOwnedRouteExperts` / `FinishParallelRouteSummary`） | P3 | 0 | 28（28 / 0） | `ReadRouteSource` 实际活跃 AIV0 为 P 个（EP8=8，EP16=16）<br>`BuildOwnedRouteExperts` 28 个 AIV0 全部参与计数，EP16 实际有专家分片的为 24 个<br>`FinishParallelRouteSummary` 仅 1 个 AIV0（block0） |
| `WaitRouteSummary` / `AcquireRouteSummary` | P3 / P4 | 28 | 56（28 / 28） | AIC 28 等待并刷新配置<br>AIV0 28 等待接收摘要<br>AIV1 28 在循环中非阻塞 Acquire |
| `PublishPeerStart` | P3 | 0 | comm（0 / comm） | 仅 primary AIV1 peer owner<br>EP4=3，EP8=7，EP16=15 |
| `PackOneRound`（S=1 启动 round 0） | P3 | 0 | 28-comm（0 / 28-comm） | 仅 AIV1 helpers<br>EP4=25，EP8=21，EP16=13 |
| `PackOneRound` / `PackBatch` / `PackPipeline`（S=1 稳态） | P4 | 0 | helpers 或 28 AIV1 | `offloadCommPack=true` 时用 helpers：EP8=21，EP4=25（单 QP）或 22（双 QP）<br>EP16 因 helpers=13<comm=15 关闭 offload，由全部 28 个 AIV1 参与 Pack |
| `MarkPackWorkerComplete` | P3 / P4 / P8 | 0 | S=1：56（28 / 28）<br>S=0：28（0 / 28） | S=1 由 AIV0 28 + AIV1 28 计数<br>S=0 仅 AIV1 28 计数 |
| `CooperativePeer` / `TryDispatch` / `TryCombine` / `TryRemote` / `PollSlotCompletions` | P4 / P8 | 0 | activeComm（0 / activeComm） | 每 QP/peer 独占 owner<br>EP4=3 或 6，EP8=7，EP16=15<br>`TrySelf` / 本地 `combRdy` 只由 primary comm 个 owner 执行 |
| `ObserveIncomingCompletion` / `DirectUrmaQuiet` / `FinishCombinePeer` | P10 | 0 | comm（0 / comm） | 仅 primary AIV1 peer owner 做 finished 观察和最终 Quiet<br>EP4=3，EP8=7，EP16=15<br>EP4 双 QP 的 secondary 在 `TryCombine` 内自行 drain CQ 后通知 primary |
| `GatherInputScale` / `AreGroupInputsReady` / `IsGatherRingSlotFree` | P5 | 0 | helpers（0 / helpers） | 仅非通信 AIV1 helper 做 scale gather<br>EP4=25 或 22，EP8=21，EP16=13 |
| `RunCubeAndPrologue` / `RunComputeFragment`（Routed GMM1 / GMM2） | P6 / P7 | 28 | 56（28 / 28） | 每个 block 1 AIC + 1 AIV0（W4 dequant）+ 1 AIV1（FIX 消费）<br>实际有 owned tile 的核 ≤28<br>DSV4.1 大 batch 下通常 28 组全活跃 |
| `RoutedFixChannel` / `RoutedCompletionConsumer` / `ConsumeIssuedReorders` / `UbRoutedActivation` / `ReorderGmm2TileAsync` | P6 / P7 | 28 | 28（0 / 28） | AIC 28 生产 FIX tile<br>全部 28 个 AIV1 block 按配对关系消费 FIX |
| `WaitGmm2RingSlots` | P7 | 28 | 0（0 / 0） | 由 AIC 在 GMM2 前检查 ring slot 信用 |
| `SharedActivationState::TryOne` | P6 / P7 / P8 | 0 | 28（0 / 28） | 全部 28 个 AIV1 block 作为低优先级任务分担 shared 激活 slice<br>DSV4.1 bs≥8192 时 28 核都有任务 |
| `SharedGmm2` / `RunSharedGmm<false>` | P8 | 28 | 0（0 / 0） | 仅 AIC 执行<br>DSV4.1 bs≥8192 时 28 个 AIC 都有 tile |
| `PairedReorderedPrefix` / `TryRemote` / `TrySelf` | P8 | 0 | activeComm（0 / activeComm） | 远端 Combine owner 为 activeComm<br>self CV 由 primary comm 个 owner 轮转处理 |
| `SharedGmm1` / `SharedGmm2` 的 FIX 输出归属 | P1 / P3 / P8 | 28 | 0（0 / 0） | shared 路径 AIC 直接写 GM，不经过配对 AIV1 FIX mailbox |
| `ReduceGeneric` / `ReduceColumns` / `WaitPackInverseReady` | P9 | 0 | S=1：56（28 / 28）<br>S=0：56-comm（28 / 28-comm） | S=1 全部 AIV0+AIV1 参与归约<br>S=0 排除 comm 个通信 AIV1：EP4=53，EP8=49，EP16=41 |
| `MarkCubeComplete` | P8 | 28 | 0（0 / 0） | 每个 AIC block 在 routed 完成后加 1 |
| `MarkReorderComplete` | P8 | 0 | comm（0 / comm） | 仅 primary AIV1 owner 在 self CV 完成后加 1<br>EP4=3，EP8=7，EP16=15 |
| `TraceLocalSync` / 最终 `SyncAll` | P10 | 28 | 56（28 / 28） | 全部 84 个 AIC/AIV 核参与本地 join |
| `epoch` 写回 / 解耦 sync 清零 | P10 | 0 | 1（1 / 0） | 仅 block0 AIV0 写 `SYM.epoch` 并清 `SYM.sync1/2` |
| `RankBarrier` | — | 0 | 0（0 / 0） | 定义存在但当前主路径未调用 |

---

## 3. Phase 总览

> Phase 按**因果依赖阶段**排列；P4–P9 在真实运行中按 CV/M256 group 交错并发，不是顺序屏障。

| Phase | 名称 | Cube (AIC) | AIV0 | AIV1 | 主要跨 rank 事件 | 阶段出口事件 |
| --- | --- | --- | --- | --- | --- | --- |
| **P0** | Prologue / Epoch | 读 epoch | 读 epoch | 读 epoch | — | `EV0-EPOCH` |
| **P1** | Reset + Input Prep + Route Buckets（+ 解耦 SharedGmm1） | 缓存清理 / 本地 SyncAll#1<br>解耦时提前 SharedGmm1 | 清 flag、量化、本地专家桶 | 同 AIV0（全 AIV worker） | —（写本地对称 flag 清零<br>解耦 sync1 是本地对称 atomic） | `EV1-BARRIER1` / `EV1-QUANT` / `EV1-ROUTE-BUCKET` |
| **P2** | Route Prefix + Route Exchange | 参与 SyncAll#2（非解耦） | leader 建前缀<br>worker<EP 发 mailbox | worker<EP 发 mailbox（MTE） | `EV2-ROUTE-TX` → peer `EV2-ROUTE-RX` | `EV2-PREFIX` / `EV2-BARRIER2` / `EV2-ROUTE-SENT` |
| **P3** | Startup：Summary / PeerStart / Pack0 / SharedGmm1 | SharedGmm1（或等待 summary） | AIV0 并行构建 RouteSummary | peer owners 发 start（MTE）<br>helpers Pack round0<br>入口 acquire summary | `EV3-START-TX` → peer start<br>`EV2-ROUTE-RX` 消费 | `EV3-SUMMARY` / `EV3-PACK0-RDY` / `EV3-START-SENT` / `EV3-SHARED1-DONE` |
| **P4** | Dispatch + Steady Pack | 等待 inputScale / 背景 W4 prologue | 背景 W4 prologue | peer owners：PUT X/Scale + SO dispRdy<br>helpers/owner：稳态 Pack | `EV4-DISP-X/S/RDY-TX` → peer P5 `RX` | `EV4-PACK-RDY` / `EV4-DISP-RDY-TX` |
| **P5** | Receive Ready + Scale Gather | 等 `inputScaleDone[g]`（GMM1 前） | 背景 | helper：检查 `dispRdy==epoch` / self `packReady`，搬 `rxS`→`gather`，写 `inputScaleDone` | 消费 P4 `EV5-DISP-RDY-RX` | `EV5-GROUP-INPUT` / `EV5-GS-DONE` |
| **P6** | Routed GMM1 + Activation | 等 `inputScaleDone`，GMM1，FIX full/empty | W4 GMM1 dequant | 配对 FIX 消费 → clamp10+SwiGLU+MX quant 写 act/actS<br>低优先级 SharedActivation | — | `EV6-FIX-G1-FULL/EMPTY` / `EV6-ACT-DONE` |
| **P7** | Routed GMM2 + Direct Scatter | 等 `actDone`/ring slot，GMM2，FIX | W4 GMM2 dequant | 配对 FIX 消费 → scatter `gmm2Out`/self `retY`，写 `gmm2Done` | ring 信用来自 P8 `EV8-SLOT-FREE`（本地） | `EV7-FIX-G2-FULL/EMPTY` / `EV7-SCATTER-DONE` |
| **P8** | Combine Return + SharedGmm2 | 标记 AicDone<br>启动 SharedGmm2 | 释放 prologue flag<br>写 SharedGmm2 可能需 AIV 释放 | peer owner：等 ready prefix，PUT BF16 Y + SO combRdy<br>self 本地 combRdy<br>发 P1-FIN<br>CQE 还 ring | `EV8-COMB-Y/RDY-TX` → 源 P9<br>`EV8-P1-FIN-TX` → 源 P10 | `EV8-COMB-RDY-TX` / `EV8-P1-FIN-TX` / `EV8-SHARED2-DONE` / `EV8-SLOT-FREE` |
| **P9** | Reduce + SharedAdd | SharedGmm2 尾部 | 全 AIV0 reducer | 全 56 AIV reducer（S=1）：等 combRdy/sharedOut，读 retY，写 `y` | 消费 P8 `EV9-COMB-RDY-RX` / SharedGmm2 | `EV9-REDUCE-OUT` |
| **P10** | Observe / Quiet / Epoch Commit | 最终 SyncAll | 写 epoch（block0）、清解耦 sync、最终 SyncAll | peer owner：读 p1 finished、累计 IncomingDone、Quiet<br>最终 SyncAll | `EV8-P1-FIN-TX` → `EV10-P1-FIN-RX` | `EV10-EPOCH-WRITE` / `EV10-FINAL-SYNC` |

### 3.1 Phase 因果/并发关系

```mermaid
flowchart LR
    P0["P0 Epoch"] --> P1["P1 Reset+Quant+RouteBuckets"]
    P1 --> P2["P2 Prefix + RouteExchange (MTE)"]
    P1 -. "decoupled: SharedGmm1 可提前" .-> P3S["SharedGmm1 (P3 track)"]
    P2 --> P3["P3 Summary / Start / Pack0"]
    P3 --> P4["P4 Dispatch + Steady Pack"]
    P3 --> P5["P5 ReceiveReady + ScaleGather"]
    P4 --> P5
    P5 --> P6["P6 GMM1 + Activation"]
    P6 --> P7["P7 GMM2 + Scatter"]
    P7 --> P8["P8 Combine + SharedGmm2"]
    P8 --> P9["P9 Reduce + SharedAdd"]
    P9 --> P10["P10 Finish/Observe/Quiet/Epoch"]
    P8 -. "phase1 finished" .-> P10

    P3S --> P6
    P3S --> P6S["SharedActivation (低优先级, P6/P7/P8)"]
    P6S --> P8S["SharedGmm2 (P8)"]
    P8S --> P9
    P7 -. "gmm2Done prefix 可提前触发" .-> P8
    P8 -. "gmm2SlotFree 信用" .-> P7
```

---

## 4. 分 Phase 详情

> 每个 Phase 在 Actor 任务表之后增加 `函数/操作说明` 表：解释该 Phase 涉及函数/模块的触发方式、内部操作步骤、GM/对称端口、事件产出；同一函数跨 Phase 复用时标注“见 Px”。
>
> **实际核数标注**：默认平台 28 AIC / 56 AIV（28 AIV0 + 28 AIV1）。各模块实际使用的 AIC/AIV 核数、EP4/EP8/EP16 取值以及 `activeComm/helpers` 公式见 **§2.5**。

### Phase 0 — Prologue / Epoch

**入口**：kernel launch；所有 AIC/AIV 执行 `MegaMoeUrmaPrologue`。
**出口**：`EV0-EPOCH`（本地 scalar `args.config.epoch`）。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | `InitSocState/FFTS`、读取 epoch | `SYM.epoch`（bypass DCache） | — | — | — | `EV0-EPOCH`（本地） |
| **AIV0** | 同上 | `SYM.epoch` | — | — | — | `EV0-EPOCH` |
| **AIV1** | 同上（peer/helper 相同） | `SYM.epoch` | — | — | — | `EV0-EPOCH` |

**关联**
- `SYM.epoch` 是上一 invocation P10 由 block0 AIV0 写回的持久值；本轮所有 `== epoch` / `>= epoch` 判定都引用 `EV0-EPOCH`。

**函数/操作说明**
- `MegaMoeUrmaPrologue`
  - 初始化核内状态、FFTS 和系统工作区。
  - 读取 `SYM.epoch` 并 `+1`，写入本地 `args.config.epoch`。
  - 目的：每个 invocation 需要统一的 generation 基准。设备端读写持久 epoch 可以保证 ACLGraph 重放和多轮调用时 flag 比较不重复，同时避免每次调用都让 host 参与同步。
- `ReadGmByPassDCache`
  - 绕过标量缓存读取 epoch 和 flag。
  - 目的：epoch、跨核 flag、对端写入的信号可能不经过本核标量 D-Cache。若读到旧缓存值，可能出现假就绪或永久等待。

---

### Phase 1 — Reset + Input Prep + 本地 Route Buckets（以及解耦 SharedGmm1）

**入口**：`EV0-EPOCH`。
**出口**：`EV1-BARRIER1`（非解耦 `SyncAll#1`；解耦 AIV-only sync1）、`EV1-QUANT`、`EV1-ROUTE-BUCKET`。
**说明**：S=1 `ProcessShared`：
- `decoupledShared = (shared_is_bf16 ? input_is_bf16 : !input_is_bf16)`；DSV4.1 为 FP8 输入时解耦，BF16 输入时非解耦；
- AIC 在非解耦路径参与 `SyncAll#1` 并在 P3 等 summary；在解耦路径可立即启动 `SharedGmm1`（见本表 Cube 行）。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | 非解耦：`InvalidateRouteSummary`（DCCI 无效化 routeInfo）→ 参与 `SyncAll#1`<br>解耦：不参与 SyncAll，直接进入 `SharedGmm1`（P1 内完整执行，P3 再等 summary） | `WS.routeInfo`（仅 DCCI）<br>解耦 SharedGmm1：`EXT.x/xScale`（FP8 输入）或 `EXT.x`（BF16 shared 输入）、`EXT.sharedW1/W2`、`EXT.sharedS1/S2`（或 shared 地址表） | 解耦 SharedGmm1：`WS.sharedGmm1`（gate/up）<br>`WS.sharedGmm1Done[tile]`（每 tile，写前等 `SYM.sync1 >= vectorCores`）<br>完成后 `WS.localFlags[SharedL1Released+block]=1`、`WS.localFlags[SharedGmm1Done] += 1`（aggregate） | — | 非解耦：等本地 `SyncAll#1`（`EV1-BARRIER1`）<br>解耦：`SharedOutputBackend<true>` 写 `sharedGmm1Done` 前等 `SYM.sync1 >= vectorCores` | 非解耦：`EV1-BARRIER1`<br>解耦：`EV1-SHARED1-DONE(tile)`、`EV1-SHARED-L1-RELEASED`、`EV1-SHARED-GMM1-ALL-DONE`（aggregate，后续 P4 小 bs Dispatch 闸门） |
| **AIV0** | `ResetInvocationFlags` + 输入准备 + `RouteOwnedExperts`<br>参与 SyncAll#1 或解耦 AIV sync1 | `EXT.x`（BF16 输入时）、`EXT.topkIds`<br>解耦 SharedGmm1 若跑在 AIC，无需 AIV0 读输入<br>`WS.routeInfo`（DCCI） | **对称清零**：`SYM.dispRdy`、`SYM.combRdy`、`SYM.p1`（第 2 半 barrier）、`SYM` 其他本轮 flag<br>**workspace 清零**：`WS.inputScaleDone/actDone/gmm2Done/gmm2SlotFree/directEpoch/gmmIssued/packReady/localFlags*`、shared flags<br>`WS.quantX/quantXScale`（BF16 输入量化）<br>`WS.expRoutes`、`WS.hist`（`RouteOwnedExperts`） | 本地 AIV-only 解耦 sync1：`SYM.sync1 += 1` / poll<br>无跨 rank payload | 解耦：`SYM.sync1 >= vectorCores`<br>非解耦：到达 `SyncAll#1` | `EV1-RESET` / `EV1-QUANT` / `EV1-ROUTE-BUCKET` / `EV1-BARRIER1`（或 `EV1-SYNC1-AIV`） |
| **AIV1** | 同 AIV0（所有 AIV worker 均分专家桶与清零区间<br>peer/helper 此时尚未分工） | `EXT.x`（BF16 量化）、`EXT.topkIds` | 同上：`SYM` flags 清零、`WS` flags 清零、`WS.quantX/quantXScale`、`WS.expRoutes`、`WS.hist` | 同上（解耦 sync1） | 同上 | 同上 |

**关键端口/内容**
- `ResetInvocationFlags` 写 `SYM.dispRdy/combRdy/p1` 是整个跨 rank 协议的“接收端已准备好”前置条件：只有这些清零完成后，P3 才允许向 peer 发布 `p0 start`；peer 必须等 `p0 >= epoch` 才可向本 rank 写 Dispatch/Combine。
- `RouteOwnedExperts` 把 `EXT.topkIds` 中命中本卡专家的 flat route（`token*K+slot`）写入 `WS.expRoutes[expert][row]`，`WS.hist[expert]` 为本卡各专家计数；它不依赖其他 rank，后续 P2 交换。
- BF16 输入量化写 `WS.quantX`/`WS.quantXScale`，这是 P3/P6 SharedGmm1/Routed GMM1 的输入读取来源。预量化 FP8 输入时 `WS.quantX` 不使用，输入指针直接指向 `EXT.x/xScale`。

**关联**
- `EV1-RESET`（对称 `dispRdy/combRdy` 清零完成）⇢ 被 `EV3-START-TX` 的发布顺序保证在 peer 的 Dispatch/Combine 写入之前；对应 `EV4-DISP-RDY-TX` / `EV8-COMB-RDY-TX` 的接收端槽已为 0。
- `EV1-QUANT` → P3/P6 SharedGmm1 / Routed GMM1 的输入读（`WS.quantX/quantXScale`）。
- `EV1-ROUTE-BUCKET` / `EV1-BARRIER1` → P2 `RoutePrefix` 读 `WS.hist`。

**函数/操作说明**
- `ResetInvocationFlags` / `ResetFlagRegion`
  - 全部 AIV 分工清零本轮 dispatch/combine/phase1 flag、workspace 计数和 shared flag。
  - 不清 `epoch`、`routeReady`、`phase0 start`。清零完成后才允许 P3 发布 start。
  - 目的：这些 flag 和计数区会在多次 invocation 间复用。接收方必须先清掉上一轮残留，再通知 peer 可以发送，否则旧 ready 会误触发本轮计算或让发送方覆盖尚未消费的数据。
- `RouteOwnedExperts`
  - 每个 AIV 领取一段本地专家。
  - 扫描 `topkIds`，把命中自己专家的 `flat = token*K+slot` 写入 `WS.expRoutes`。
  - 汇总每个专家的计数到 `WS.hist`。
  - 目的：输入路由是 token-major 的，而计算和通信需要按本地专家聚合。先把每条 route 倒排到专家桶，才能知道每个专家收到多少行、按什么顺序展开，也才能让 Pack 按专家桶取行和让 Reduce 通过 inverse 找回原 token。
- `QuantizeInputBf16ToMxfp8`
  - BF16 输入按 32 元素块动态量化成 MXFP8 和 E8M0。
  - 输出到 `WS.quantX` / `WS.quantXScale`，供后续 SharedGmm1 和 Routed GMM1 读取。
  - 目的：GMM 计算要求 MXFP8 激活配 E8M0 scale。若输入是 BF16，需要在进入路由和 Pack 前量化一次，之后 routed 和 shared 共用同一份量化输入，避免逐路由重复量化并保持数值一致。
- `PrepareDeviceRoutes` / `PrepareDeviceRoutesAivOnly`
  - 前者完成 reset、量化、路由桶后做两次本地 `SyncAll`，再路由交换。
  - 后者用 AIV-only 同步，允许 AIC 立即开始 SharedGmm1（仅解耦路径）。
  - 目的：路由桶计数和 reset 必须在 prefix、RouteExchange 和任何对端写入之前全部可见。AIV-only 版本用于输入已直接匹配 shared 权重的场景，让 AIC 不必等完整路由准备就能提前算 shared，从而隐藏延迟。
- `RunSharedGmm<true>`（解耦路径提前跑）
  - 计算 shared 专家 gate/up，写 `WS.sharedGmm1`。
  - 每个 tile 发 `WS.sharedGmm1Done`，完成后发 aggregate 计数。
  - 目的：shared 专家处理的是本卡全部 token，不依赖跨卡路由，因此可以在路由交换期间提前计算。提前产出 gate/up 可以让 shared 激活和后续路由通信重叠，但写完成 flag 前必须等 AIV reset 计数，避免被清零覆盖。

---

### Phase 2 — Route Prefix + Route Exchange

**入口**：`EV1-BARRIER1`（或 AIV sync1）。
**出口**：`EV2-PREFIX`、`EV2-BARRIER2`（非解耦 `SyncAll#2` 或 AIV sync2）、`EV2-ROUTE-SENT`。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | 非解耦：参与 `SyncAll#2`<br>解耦：无 AIV barrier<br>可停留在 P1 SharedGmm1 或等 summary | 若已开始 `AcquireRouteSummary`：`WS.routeCfg`/`WS.routeInfo`（DCCI 后读） | — | — | 非解耦等 `SyncAll#2`<br>解耦无 | `EV2-BARRIER2`（本地） |
| **AIV0** | leader（block0/sub0）：`RouteExpertPrefix`（仅非解耦 SyncAll#1 后执行<br>解耦 leader 在 AIV sync1 后执行）<br>所有 AIV0 worker：`RouteExchange`（若 `LocalWorkerIndex < EP`）、`RouteLocalConfig` | leader：`WS.hist`（E×u32）<br>`RouteExchange`：`WS.offsets + w*L*8`（base/counts）<br>`RouteLocalConfig`：`WS.routeInfo.outgoing` | leader：`WS.counts`（E×int64）、`WS.offsets`（E+1×int64）、`WS.routeInfo.outgoing[E+1]`<br>解耦：`SYM.sync2 = 1`<br>`RouteExchange`：目标对称 `SYM.rin[rank]`（payload）、`SYM.rRd[rank] = epoch`<br>**包括 self（w==rank）也是本 rank 对称写** | `W-ROUTE (MTE)`：向 worker=`w` 写 `SYM.rin[rank]` + `SYM.rRd[rank]`<br>`RouteLocalConfig` 不发网络 | 非解耦：`EV1-BARRIER1`<br>解耦：等 leader `SYM.sync2==1` 后再 RouteExchange | `EV2-PREFIX` / `EV2-BARRIER2` / `EV2-PREFIX-DONE-AIV` / `EV2-ROUTE-SENT(w)` |
| **AIV1** | `RouteExchange`（若其 `LocalWorkerIndex < EP`）<br>其余 AIV1 worker 等 barrier 后进入 P3 | `WS.offsets`（同 AIV0） | 操作 `SYM.rin[rank]` / `SYM.rRd[rank]` 目标为 peer=worker（含 self）<br>其余无 | 同 AIV0 `W-ROUTE (MTE)` | 同 AIV0 barrier / sync2 | `EV2-ROUTE-SENT(w)`（若 worker<EP） |

**重要细节**
- `RouteExchange` 的 worker 编号是 `LocalWorkerIndex(block, subblock)=2*block+subblock`，所以 **AIV0 与 AIV1 都可能成为发送者**（`worker < EP`）；不能仅把 RouteExchange 画在 AIV1 上。
- **`w==rank` 的自 mailbox**：源 rank 也会用 MTE 向本 rank 对称窗口写自己的 `SYM.rin[rank]` 与 `SYM.rRd[rank]=epoch`，使 P3 AIV0 的 `ReadRouteSource(c=rank)` 可以像其他源一样处理；它不产生网络包。
- mailbox 内容：`uint64 base = WS.offsets[w*L]`（源 rank 展开行空间中该 peer 专家块的起始行）；`uint32 counts[0..L]`（本卡 `L` 个专家桶计数）；payload 最多 `8+(L+1)*4 <= 524B`，每源固定 slot 1024B。
- `RouteLocalConfig` 从 `WS.routeInfo.outgoing` 计算 `packRoundCount/sendChunkCount/selfSendRow/selfRows/selfRecvRow`，写入本地 `Arguments/Config`（寄存器/参数块，不写 GM）；这使 AIV1 在 P3/P4 不需要等接收摘要即可启动发送侧。

**跨阶段/跨 rank 关联**
- `EV2-PREFIX`（leader 写 `WS.offsets` + `WS.routeInfo.outgoing`）→ `EV2-ROUTE-SENT` 的读源。
- `EV2-ROUTE-TX(rank r → peer w)` 写入 peer `w` 的 `SYM.rin[r]` 和 `SYM.rRd[r]`；对端在 **P3** 由 `EV3-ROUTE-RX(w from r)` 消费：
  - `TX: EV2-ROUTE-TX` → `RX: EV3-ROUTE-RX`（`routeReady[r]==epoch`）→ `ReadRouteSource` 写 `WS.routeInfo.incoming/returnBase` → `RouteSummary`；
  - 对端后续 `returnBase[r]` 用于 **P8** Combine 回传到源 rank 的 `SYM.retY` 行地址。
- `EV2-BARRIER2` / AIV sync2 确保 `WS.offsets` 对所有发送者可见后才 RouteExchange。

**函数/操作说明**
- `RouteExpertPrefix`
  - 读取 `WS.hist`，累加生成 `outgoing[e]` 前缀。
  - 写出 `WS.counts`、`WS.offsets` 和 `WS.routeInfo.outgoing`。
  - 目的：RouteExchange 不能只传每个专家“有多少行”，还需要知道这些行在源 rank 展开行空间中的起始位置。前缀和把离散计数变成每个专家块的连续行区间 `base + counts`，对端据此构建 receive segment、returnBase 和 CV 边界，Pack、GMM、Combine、Reduce 才能使用同一套行号。没有这个前缀，对端不知道回传行该写到 `returnY` 的哪一行，也无法按 CV 划分通信块。
- `RouteExchange`
  - 每个 `worker < EP` 的 AIV 负责一个目标 peer。
  - 从 `WS.offsets` 取该 peer 专家块的 `base` 和 `L+1` 个前缀计数。
  - 组装 `{base, counts[L+1]}`。
  - 用 MTE 写入对端 `SYM.rin[rank]`，再写 `SYM.rRd[rank] = epoch`。
  - `worker == rank` 时写本 rank 的对称窗口，用来补齐 self 源的路由信息。
  - 目的：每个源 rank 的路由分布只有它自己知道，而目标 rank 必须知道“哪些源会给我发多少行、每行落在哪个专家块”才能安排接收、scale gather 和 Combine 回传。这里用固定 slot 和精确 epoch 做推送元数据，避免 GET 和全局队列，同时让目标 rank 可以独立并行地构建接收摘要。
- `RouteLocalConfig`
  - 根据 `WS.routeInfo.outgoing` 算出本卡发送侧的 `packRoundCount`、`selfRows` 等配置。
  - 只更新本地 Config。
  - 目的：发送侧只需要自己的 outgoing 前缀就可以开始 Pack 和 Dispatch，不必等待所有 peer 的接收摘要。这样发送起点被解耦出来，AIV1 可以在路由摘要还在构建时提前发第一批数据。
- `PublishDone`
  - 用 MTE 向对端对称 slot 写 32B 控制值。
  - 用于 `routeReady` / `phase0 start`，不是 URMA 数据通道。
  - 目的：路由元数据和 start 信号很小，不需要走 URMA 数据队列。通过 MTE 直写对端对称 slot 并带精确 epoch，可以在不占用数据 QP 的前提下发布控制面变化，保证“payload 已写完后再写 ready”的可见顺序。

---

### Phase 3 — Startup：RouteSummary / PeerStart / PackRound0 / SharedGmm1

**入口**：`EV2-ROUTE-SENT`（发送端）/ `EV2-BARRIER2`；接收端需已收到 `EV3-ROUTE-RX`。
**出口**：`EV3-SUMMARY`、`EV3-START-SENT`、`EV3-PACK0-RDY`、`EV3-SHARED1-DONE`。
**并发**：P3 中 AIV0、AIV1、Cube 同时推进；S=1 没有启动全核 join，AIV1 peer owners 可在路由摘要完成前开始 Dispatch（只要 peer start 与 Pack ready 满足）。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | 非解耦：`WaitRouteSummary`（读 `WS.localFlags` 等 `RouteSummaryDone=1`）→ `AcquireRouteSummary` → `RunSharedGmm<true>` SharedGmm1<br>解耦：SharedGmm1 已在 P1 完成，P3 仅 `WaitRouteSummary(skipRouteInfoFlush=true)` 后进入 routed | SharedGmm1：`EXT.x/xScale`（量化后或 FP8）或 `EXT.x`（BF16 shared）、shared 权重/scale（`EXT.sharedW*` 或表）<br>`WS.routeCfg`/`WS.routeInfo`（Acquire 时） | SharedGmm1（非解耦）：`WS.sharedGmm1`<br>`WS.sharedGmm1Done[tile]=1`<br>完成后 `WS.localFlags[SharedL1Released+block]=1`、`WS.localFlags[SharedGmm1Done] += 1`（aggregate，供 P4 小 bs Dispatch 闸门） | — | `EV3-SUMMARY`（`RouteSummaryDone`）<br>decoupled：`EV1-SYNC1-AIV`（P1 已等）<br>SetFlag/WaitFlag 本地 | `EV3-SHARED1-DONE(tile)` / `EV3-SHARED-GMM1-ALL-DONE` / `EV3-ACQUIRE-SUMMARY` |
| **AIV0** | `RunAiv0RouteSummary`：`ReadRouteSource`（core<EP）→ `BuildOwnedRouteExperts`（28 core 分专家 shard）→ core0 `FinishParallelRouteSummary` | 本地对称 `SYM.rRd[core]`（wait）、`SYM.rin[core]`（payload）<br>`WS.routeInfo.incoming`（shard 构建）<br>core0 读回全 `WS.routeInfo` | `WS.routeInfo.incoming/returnBase`（由 inbox 拷入）<br>`WS.routeInfo.sources/groupBase/compactBase/gmm1Base`<br>core0：`WS.routeInfo` 前缀部分、`EXT.expertCounts`（L×int32）、`WS.batches`、`WS.tasks`、`WS.routeCfg`<br>`WS.localFlags[RouteSourcesDone/RouteExpertsDone/RouteSummaryDone]` | **本地对称读** `SYM.rin/rRd`（接收 P2 的 MTE mailbox）<br>无跨卡发送 | core<EP：`SYM.rRd[core]==epoch`<br>所有 AIV0：`RouteSourcesDone==EP`<br>core0：`RouteExpertsDone==cubeCores` | `EV3-ROUTE-RX(rank from source)` / `EV3-SUMMARY`（`RouteSummaryDone=1`） |
| **AIV1 peer owner** | `PublishPeerStart`（block<comm）→ 进入 `RunCooperativeAiv1`<br>Direct 时初始化 `WS.directEpoch` 模板 | Direct：读 `EXT.directChannels`/ChannelHandle 表（`args.directUrmaChannels`，host aclrtMalloc 表）<br>读本地 `SYM.p0[peer]`（后续 TryStart）<br>后续可能读 `WS.localFlags[SharedGmm1Done]` | 目标每个 peer 的 `SYM.p0[rank]`（128B start slot）=epoch（MTE 32B 写入）<br>Direct：`WS.directEpoch + core*8*128` 每 128B 写 epoch<br>`WS.localFlags` 计数 | `W-START (MTE)`：向每个 peer 的 `SYM.p0[rank]` 写 epoch | 不等待 summary<br>之后等 PackReady/p0<br>小 bs S=1 时 P4 Dispatch 还等 `WS.localFlags[SharedGmm1Done]==cubeCores`（P1/P3 aggregate） | `EV3-START-SENT(rank→peer)` |
| **AIV1 helper** | 启动 `PackBatch`：`PackOneRound(round=0)`（`workers=cubeCores-comm`）<br>完成后进入 `RunCooperativeAiv1` | `EXT.x/xScale`、`EXT.x_sf`<br>`WS.expRoutes`（读本卡专家桶 flat route）<br>`WS.routeInfo.outgoing`（chunk 映射） | 逐行写：self 行→`SYM.rxX/rxS`（`selfRecvRow`）<br>远端行→`WS.expX/expS`<br>`WS.inv[flatRoute]=expandedRow`<br>按 CV 原子加 `WS.packReady[rank][cv]` | —（本地写对称窗口 self 区域，不是跨卡发送） | 无（启动 round 0 在 barrier 后独立执行<br>无 S=1 startup join） | `EV3-PACK0-RDY(peer,cv,rows)` |
| **AIV1 全部（loop 入口）** | `RunCooperativeAiv1` 初始化：`acquire RouteSummary`（若 ready）<br>`TryDispatch` 初探<br>`RoutedCompletionConsumer::Init` 释放 FIX empty 信用 | `WS.routeCfg`（ready 后）<br>`WS.localFlags` | `WS.localFlags[PackDone]`（helper 完成 Pack 时）<br>Direct 队列初始化<br>FIX 初始化 | — | `EV3-SUMMARY`（可选）<br>`EV3-PACK0-RDY`（可选） | `EV3-LOOP-ENTER` |

**关联**
- **P3 路由摘要链路**：
  `EV2-ROUTE-TX(rank→peer)` → `EV3-ROUTE-RX(peer from rank)`（`SYM.rRd[r]==epoch`）→ AIV0 `ReadRouteSource` 写 `WS.routeInfo` → `RouteSourcesDone`（`EV3-SOURCE-DONE`）→ 28 core `RouteExpertsDone`（`EV3-EXPERT-DONE`）→ core0 `WS.routeCfg`/`WS.batches/WS.tasks`/`RouteSummaryDone=1`（`EV3-SUMMARY`）→：
  - Cube `AcquireRouteSummary`：后续 `RoutedGmm1/Gmm2` 调度使用 `WS.batches/tasks`、`WS.routeInfo`；
  - AIV1 peer/helper：`GatherInputScale`（P5）读 `WS.routeInfo`，`PairedReorderedPrefix`/`TryCombine`（P8）读 `WS.routeInfo`，`Reduce`（P9）读 `WS.routeInfo.outgoing`；
  - `WS.routeCfg` 动态配置 `fragmentCount/computeTaskCount/packRoundCount/self*`。
- **P3 启动链**：
  `EV3-START-SENT(rank→peer)` → peer 的 `TryDispatch`（P4）和 `TryCombine`（P8）读其本地 `SYM.p0[来源rank] >= epoch`（`EV4-START-RX`/`EV8-START-RX`）；接收端清零完成是 `EV1-RESET`，在 start 发布前。
- **SharedGmm1 链**：
  `EV3-SHARED1-DONE(tile)`（`WS.sharedGmm1Done[tile]=1`）→ AIV1 低优先级 `SharedActivation` 等待（P6/P7/P8 期间）→ `WS.sharedGmm1` 被读取；`WS.sharedGmm1` 写入（AIC FIX/输出）位于 P3（或 P1 解耦）。**无跨卡通信**。
- **AIV1 Pack0 链**：
  `EV3-PACK0-RDY` → P4 `TryDispatch` 检查 `WS.packReady`；同时 P5 self 段 `AreGroupInputsReady` 用 `WS.packReady` 作为 self 输入就绪；`WS.inv` 写入将供 P9 Reduce 使用。

**函数/操作说明**
- `RunAiv0RouteSummary`
  - AIV0 收齐所有源的 route mailbox。
  - 各 AIV0 并行统计自己负责的本地专家。
  - core0 汇总前缀，生成 `WS.routeInfo`、`WS.batches`、`WS.tasks`、`WS.routeCfg`，最后发 `RouteSummaryDone`。
  - 目的：目标 rank 只有把全部源的 mailbox 汇总后，才能得到完整的接收行布局、M256 分组和通信 CV 边界。把这个工作拆给 AIV0 并行做，可以不阻塞 AIV1 的 Pack 和 Dispatch，同时让所有计算核拿到同一份任务顺序与 tile 归属，避免各核自行推断导致不一致。
- `ReadRouteSource`
  - 等 `SYM.rRd[source] == epoch`。
  - 读 `SYM.rin[source]`，写 `WS.routeInfo.incoming` 和 `returnBase`。
  - 目的：每个源的 mailbox 必须按精确 epoch 获取并复制到本地 workspace，后续计算只读本地摘要，不再访问对端内存。`returnBase` 会决定 Combine 回传到源 rank `SYM.retY` 的具体行号，是源端 Reduce 找回路由结果的关键索引。
- `BuildOwnedRouteExperts` / `FinishParallelRouteSummary`
  - `BuildOwnedRouteExperts` 计算每个专家的 `sources`、`groupBase`、`compactBase`、`gmm1Base`。
  - `FinishParallelRouteSummary` 做前缀和，生成 M256 group 和交错计算任务。
  - 目的：专家摘要如果由单核计算会成为启动瓶颈，所以按 AIV0 block 分片并行。计算任务表提前把 GMM1 排在 GMM2 前面并控制 ahead group 数，是为了让 AIC 先产出 GMM1 激活，保持整个连续专家流水不断粮。`expertCounts` 同时供统计输出使用。
- `PublishPeerStart`
  - peer owner 向每个 peer 的 `SYM.p0[rank]` 用 MTE 写 `epoch`。
  - 告诉对方本卡已清完 flag，可以发送。
  - 目的：对端在向本卡写 Dispatch/Combine 之前必须确认本卡的接收 flag 和 receive 区已经准备好。用点对点 start slot 替代全 rank barrier，每个 peer 可以独立确认，也允许快 peer 提前进入下一轮。
- `WaitRouteSummary` / `AcquireRouteSummary`
  - 等 `RouteSummaryDone`，读取 `WS.routeCfg` 和 `routeInfo`。
  - 目的：接收侧计算、scale gather、Combine 和 Reduce 都依赖汇总后的 segment/chunk/task 信息。Acquire 会 flush 本地缓存并重新加载动态配置，确保消费者看到的是本轮唯一发布的最新值，而不是上一轮残留。
- `SharedGmm1`（非解耦时在 P3 执行）
  - 读 shared 输入和权重，写 `WS.sharedGmm1` 与 `WS.sharedGmm1Done`。
  - 目的：shared 专家结果需要与 routed 结果在最终输出相加。提前算出 shared gate/up 后，后续 shared 激活和 SharedGmm2 可以按 group 事件独立推进，并且和 routed 通信、GMM 流水重叠。

---

### Phase 4 — Dispatch + Steady Pack

**入口**：`EV3-START-SENT`/`EV3-PACK0-RDY`/`EV3-SUMMARY`（各自条件满足即可开始，不等待彼此全部完成）。
**出口**：`EV4-PACK-RDY(peer,cv)`、`EV4-DISP-RDY-TX(rank,peer,cv)`。
**说明**：本阶段是发送侧持续流；与 P5/P6/P7/P8 在真实执行中重叠。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | 背景：若 SharedGmm1 未完成则继续<br>routed schedule 到达首个 GMM1 前等待 `WS.inputScaleDone[g]`（该 flag 由 P5 写）<br>无 Dispatch 网络操作 | 可能读 `WS.tasks`/`WS.routeInfo`（load fragment 准备）<br>`WS.inputScaleDone[g]` | — | — | `EV5-GS-DONE`（`inputScaleDone>=1`，进入 P6） | — |
| **AIV0** | 背景：进入 `RunCubeAndPrologue`，与 Cube 配对 W4 prologue/dequant（P6/P7 实际消耗）<br>可预取 weight tile 到 L1 B 槽<br>无 Dispatch | `EXT.w1/s1`（或 routed 地址表）<br>`WS.routeInfo`/`WS.tasks`（fragment/group 映射）<br>`WS.inputScaleDone`（若进入 gmm 流程） | 写片上 L1 B 槽（非 GM）<br>不写 Dispatch 区 | W-L1-B cross-core sync（本地） | 等待 L1 B empty/调度<br>`WS.inputScaleDone` 在 Cube 侧 GMM1 前 | `EV6-W4-L1-B`（预取完成，局部流水） |
| **AIV1 peer owner** | `TryDispatch`：每轮发 1 CV（S0）或按 S=1 ramp 1,1,2,4,8 合并相邻 CV（最多 8 CV）<br>先等 start<br>Direct 用 WQE 批（X+Scale+多 CV flag），标准用 QP0 逐 CV SO<br>小 bs S=1 时受 SharedGmm1 完成闸门约束 | `SYM.p0[peer]`（wait）<br>`WS.packReady[rank][cv]`（wait rows）<br>`WS.localFlags[SharedGmm1Done]`（小 bs 闸门）<br>`WS.expX/expS`（源数据）<br>`WS.routeInfo` chunk 映射（`RuntimeSendChunk`）<br>Direct：`WS.directEpoch`、ChannelHandle 表、SQ/CQ/WQE | 目标对称：`SYM.rxX + remoteRow*H`、`SYM.rxS + remoteRow*scaleStride`<br>目标对称 flag：`SYM.dispRdy[rank][cv] = epoch`（SO/Direct WQE）<br>Direct 本地写 `SQ/WQE/DB`、读 CQ | `W-DISP-X (URMA RO/WQE)`<br>`W-DISP-S (URMA RO/WQE)`<br>`W-DISP-RDY (URMA SO/WQE)` | `SYM.p0[peer] >= epoch`（`EV4-START-RX`）<br>`WS.packReady >= rows`（`EV4-PACK-RDY`）<br>小 bs S=1：`SharedGmm1Done == cubeCores`（`EV3-SHARED-GMM1-ALL-DONE`，或 allow startup `max(1,bs/1024)` 步）<br>SO/Direct 需同 QP 顺序 | `EV4-DISP-X-TX(rank→peer,cv)` / `EV4-DISP-S-TX` / `EV4-DISP-RDY-TX`（每 CV/批） |
| **AIV1 helper / 部分 owner** | 稳态 `PackOneRound(nextPackRound, worker, workers)`（`offloadCommPack` 为真时 helpers 做<br>否则按 `cubeCores` 分摊）<br>有界 Pack 配额，避免长期饿死通信/FIX 消费 | `EXT.x/xScale`、`WS.expRoutes`、`WS.routeInfo`<br>若 FIX 消费并行则读 FIX UB（非 GM） | 远端行→`WS.expX/expS`<br>self 行→`SYM.rxX/rxS`（`selfRecvRow`）<br>`WS.inv[flatRoute]`<br>`WS.packReady[rank][cv]` 原子累加<br>`PackBatch.RetirePending()` 等 MTE3_S 后发布 | —（self 行是本地写对称窗口，不是跨卡发送） | Pack event 信用<br>`WS.routeCfg` ready 前只做有界 Pack，避免 `packRoundCount` 临时 0 导致漏轮（见 P3/P4 循环） | `EV4-PACK-RDY(rank,cv)`（每 CV rows） |
| **AIV1 全部（FIX/辅助）** | 同时可在循环中做 `ConsumeIssuedReorders`（进入 P6/P7 的实际 tile 消费）、P5 gather（helpers）、SharedActivation 低优先级<br>本阶段主要通信是 peer owner 的 Dispatch | 视各子任务 | 视各子任务 | 视各子任务 | 各子任务事件 | 各子任务事件 |

**Dispatch 数据/信号关联（逐 CV）**

```mermaid
sequenceDiagram
    autonumber
    participant SRC as 源 rank r AIV1 peer owner
    participant SW as 源 WS/输入
    participant DST as 目标 rank p 对称窗口
    participant DP as 目标 p AIV1 helper/AIC

    Note over SRC,DP: EV2-ROUTE-TX → EV3-ROUTE-RX 已完成；EV3-START-TX 已写 DST.p0[r]=epoch
    SRC->>DST: 读本卡 SYM.p0[p] >= epoch (EV4-START-RX)
    SW->>SRC: WS.packReady[rank,cv] >= rows (EV4-PACK-RDY)
    SRC->>DST: URMA RO PUT X → SYM.rxX[remoteRow] (EV4-DISP-X-TX)
    SRC->>DST: URMA RO PUT Scale → SYM.rxS[remoteRow] (EV4-DISP-S-TX)
    SRC->>DST: URMA SO / WQE: SYM.dispRdy[r,cv] = epoch (EV4-DISP-RDY-TX)
    DST->>DP: P5 读 SYM.dispRdy[r,cv] == epoch (EV5-DISP-RDY-RX)
    DP->>DP: AreGroupInputsReady → GatherInputScale（读 SYM.rxS）
```

**关联要点**
- `EV4-DISP-X-TX`/`EV4-DISP-S-TX` 写入目标 `SYM.rxX/rxS` 的 `remoteRow = rank*sourceRowCapacity + cv*cvRows + offset`；目标 P5/P6 读的是**同一对称窗口内按源分区**的行。
- `EV4-DISP-RDY-TX` 是 `W-DISP-X/S` 的完成事件：标准路径 SO atomic add 与同 QP 前序 RO 强序；Direct 为一个 SO+CQE WQE 批量写多 CV flag。目标 P5 以 `EV5-DISP-RDY-RX` 等待 `== epoch`。
- **self 行不产生 W-DISP 事件**：Pack 在 P3/P4 写本 rank `SYM.rxX/rxS` 并只发 `EV4-PACK-RDY`；P5 的 self segment 直接检查 `WS.packReady[rank][cv] >= rows`，不检查 `SYM.dispRdy`。
- **小 bs S=1 的 SharedGmm1 闸门**：`TryDispatch` 在 `bs<4096` 且 `sharedHeadReady_` 未满足时，前 `max(1, bs/1024)` 个 Dispatch step 允许先发；之后必须等 `WS.localFlags[kLocalFlagSharedGmm1Done] == cubeCores`（P1/P3 Cube 每个 block `AtomicAdd` 的 aggregate）。该事件仅用于小 bs 防通信压过 shared GMM1，与 `WS.sharedGmm1Done[tile]`（供 SharedActivation）是两个不同 flag。
- 每个源 rank 的每个远端 peer 有一个独立 owner；一个 token 的 K 条路由被按专家所在 rank 分区，不同 peer 的 Dispatch 是独立 fan-out（见 §2.4）。目标 rank 接收来自所有源 rank 的若干 CV，每个 CV 一个 `dispRdy[src][cv]` 槽。

**函数/操作说明**
- `CooperativePeer`
  - 初始化 peer owner 的发送游标、CV 数量、Direct lane 和 `WS.directEpoch` 模板。
  - `TryStart` 等 `SYM.p0[peer] >= epoch`。
  - 目的：每个远端 peer 必须只有一个 owner 独占其 QP 或 Direct lane，保证同一 peer 的发送顺序并避免多核并发访问 SQ/CQ。初始化时把 epoch 模板准备好，Direct 路径才能用一次 WQE 批量发布多个 CV flag。
- `TryDispatch`
  - 检查 start、`packReady` 和小 bs 的 SharedGmm1 闸门。
  - 取当前 CV，按 ramp 合并相邻 CV。
  - 等 packReady 后发 X/Scale PUT，再发 `dispRdy` 信号。
  - Direct 路径把 X、Scale 和多 CV 发布合并成 3 个 WQE。
  - 目的：把 Pack 好的行送到目标对称窗口并让对端知道数据已到。合并相邻 CV 能减少 WQE 和 flag 操作，提升吞吐。X/Scale 用 RO 写，flag 用同 QP 的 SO 发布，保证接收方看到 flag 时数据已经有序到达。小 bs 的闸门用于避免通信抢在 SharedGmm1 前面耗尽计算资源。
- `PackOneRound` / `PackBatch` / `PackPipeline`
  - 每轮把各 peer 的第 N 个 CV 拼成虚拟行区间，分给 Pack worker。
  - 按路由把输入 X/scale 复制到 `WS.expX` / `WS.expS`，self 行直接写 `SYM.rxX` / `SYM.rxS`。
  - 同时写 `WS.inv[flat] = expandedRow`。
  - MTE3 完成后累计 `WS.packReady`。
  - 目的：输入是 token-major，而 Dispatch、GMM 和回传都需要按 peer/专家展开后的行布局。Pack 完成这次布局转换。self 行直接写对称接收区，省掉一次网络传输。`inverse` 把原始 route 映射到回传行号，最终 Reduce 才能把结果还原到原 token。等 MTE3 完成再发布 packReady，避免发送方读到尚未落盘的 GM 数据。
- `MarkPackWorkerComplete`
  - Pack worker 全部轮次结束后累加 `PackDone`，供 P9 Reduce 等待。
  - 目的：Reduce 需要完整的 `WS.inv` 才能按原 token 找结果。只等某个 round 完成不够，必须等所有 Pack worker 都退出，才能安全读取整张 inverse 表。
- `Put` / `PublishOrdered` / `Quiet`
  - `Put` 发 URMA RO 数据。
  - `PublishOrdered` 在同 QP 上强序发布 flag。
  - `Quiet` 等本端 QP 提交完成。
  - 目的：RO 写本身不保证跨 WQE 顺序。把 flag 作为同 QP 的 SO 操作放在数据写之后，接收方才能用 flag 作为数据可见的边界。Quiet 用于退出前回收本端提交资源，但 quiet 只代表本端完成，远端消费仍靠 finished 协议确认。
- `DirectUrmaLane`
  - 手工维护 SQ/CQ，写 64B WQE、敲 doorbell、轮询 CQE。
  - 目的：在 POD full-mesh 场景下直接操作 UBC_CTP 队列可以省去通用 UDMA API 的封装开销，并支持批量 doorbell、多 CV 合并发布和 CQE 回收 ring slot。标准 SHMEM UDMA 路径没有 CQE 信用接口，因此大容量 ring 只在 Direct 路径启用。

---

### Phase 5 — Receive Ready + Scale Gather

**入口**：`EV4-DISP-RDY-TX`（远端）或 `EV4-PACK-RDY`（self）；`EV3-SUMMARY`（routeInfo）；`EV3-PACK0-RDY`。
**出口**：`EV5-GROUP-INPUT-READY`（谓词）、`EV5-GS-DONE`（`WS.inputScaleDone[g]=1`）。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | 在 `RunComputeFragment(gmm1)` 前等待 `WS.inputScaleDone[fragment] >= 1`<br>本阶段可能尚未进入 GMM1 或停在 `WaitComputeFlag`<br>同时 SharedGmm1/GMM2 低优先级背景 | `WS.inputScaleDone[g]`<br>若 Cube 空闲读 `WS.tasks` | — | —（`W-FIX` 等 AIV 释放空槽） | `EV5-GS-DONE`（P5 的 AIV1 helper 发布） | 进入 `EV6-GMM1` |
| **AIV0** | 背景 W4 prologue<br>等待 Cube 的 L1 B 槽/任务调度<br>无接收数据操作 | `EXT.w1/s1`、`WS.routeInfo` | 写 L1 B（非 GM） | 本地 W-L1-B | — | — |
| **AIV1 helper** | `TryGather(nextGather)`：读 fragment 元数据，检查 `AreGroupInputsReady` + `IsGatherRingSlotFree`，执行 `GatherInputScale` | `WS.routeInfo`/fragment cursor：`RuntimeSegments`<br>`SYM.dispRdy[src,cv]`（wait == epoch，远端）<br>`WS.packReady[rank,cv]`（self）<br>`SYM.rxS + receiveRow*scaleStride`（scale 行，MTE2）<br>type=1 读 `SYM.rxS` 尾部 4B 权重<br>ring 检查 `WS.actDone[g-64]` | `WS.gather[ringRow]`（紧凑 `H/32` scale 行）<br>type=1 写 `WS.gatherW`<br>`WS.inputScaleDone[g]=1`（bypass DCache）<br>UB scratch | **本地对称读**（不是 URMA 接收调用<br>数据由 P4 PUT 已写入 `SYM.rxS`）<br>无发送 | `EV5-DISP-RDY-RX`（`SYM.dispRdy == epoch`）<br>self `EV4-PACK-RDY`<br>ring 信用 `WS.actDone[g-64]`<br>等待 `pack.Close()` 释放事件 | `EV5-GROUP-INPUT-READY(fragment)` / `EV5-GS-DONE(group)` |
| **AIV1 peer owner** | 不在 helper `nextGather` 序列中（`nextGather=UINT32_MAX`）<br>主循环继续 Dispatch/Pack/Combine/FIX 消费候选<br>`SharedIncoming::Poll` 可观察 peer 完成 | 自己的通信所需区域 | 自己的通信所需区域 | 继续 W-DISP/W-COMB | 自身子事件 | 自身子事件 |

**关联**
- `EV5-DISP-RDY-RX(rank p from src r, cv)` = P4 `EV4-DISP-RDY-TX(r→p,cv)`：每个 fragment 的所有 `RowSegment` 都要满足：
  - 远端 source：`SYM.dispRdy[src][cv] == epoch`；
  - self source：`WS.packReady[rank][cv] >= rows_in_cv`；
  - 任一不满足则不产生 `EV5-GROUP-INPUT-READY`，AIV1 helper 返回主循环做 Pack/backoff。
- `EV5-GS-DONE(group)`（`WS.inputScaleDone=1`）→ **P6 Cube** `RunComputeFragment` 的 `WaitComputeFlag(WS.inputScaleDone, fragment, 1)`；这是 Cube 启动 GMM1 的硬前置。
- `WS.gather` 写入 → P6 GMM1 的 `aScaleGlobal` 读取；`WS.actDone[g-64]` 回边来自 P6/P7（activation ring 复用：旧 M-group 的 GMM1 已消费完 scale）。
- `GatherInputScale` 只在 helper AIV1 上执行；peer owner 不执行（保持通信 owner 的 QP 公平性）。

**函数/操作说明**
- `RuntimeSegments`
  - 从 `WS.routeInfo` 按 source 和 CV 分段，供就绪检查、scale gather、GMM 读取和 Combine 使用。
  - 目的：一个 M256 计算组可能跨多个源 rank、多个 CV 和多个专家边界。把分段逻辑做成运行时惰性视图，就不用在 host 或设备上物化庞大的 Segment 表，同时保证发送、接收、计算和回传使用同一套行段语义。
- `AreGroupInputsReady`
  - 对 fragment 的每个段检查输入是否准备好。
  - 远端查 `SYM.dispRdy[src][cv] == epoch`。
  - self 查 `WS.packReady[rank][cv] >= rows`。
  - 目的：GMM1 绝不能读取只到一半的接收行。按段检查每个源/CV 的 flag，可以确保整个 M256 group 的 X 和 scale 都已写入，同时允许不同 group 在数据到齐后尽早开始计算，而不需要等所有 group 全收完。
- `IsGatherRingSlotFree`
  - activation/scale ring 回绕前检查上一圈 group 的 `WS.actDone` 已完成。
  - 目的：DSV4.1 大容量下不能用全量接收行作为 activation/scale 缓冲，必须使用 64 组 ring。覆盖一个旧 ring 行之前，要确认该 group 的 GMM1 已经消费完 gather 出来的 scale，否则会破坏仍在使用的输入。
- `GatherInputScale`
  - 从 `SYM.rxS` 读取每个段的 scale（type=1 时附带权重）。
  - 压缩写 `WS.gather` / `WS.gatherW`。
  - 完成后写 `WS.inputScaleDone[group] = 1`。
  - 目的：接收到的 scale 行分散在多个源/CV 段中，行距和起始偏移不连续。而 CATLASS 的 MX scale loader 需要按 group 紧凑、对齐的 scale 行。gather 把分散 scale 聚成 GMM1 可直接读取的连续布局，并用 `inputScaleDone` 向 AIC 表明该 group 的 scale 和输入都准备好了。

---

### Phase 6 — Routed GMM1 + Activation（以及低优先级 SharedActivation）

**入口**：`EV5-GS-DONE`（`WS.inputScaleDone[g]=1`）；`EV3-SUMMARY`（`WS.tasks`/`WS.routeInfo`）。
**出口**：`EV6-ACT-DONE[g]`（`WS.actDone[g]++`，满 18 个逻辑 tile）、FIX `full/empty` 事件。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | `RunCubeAndPrologue` 中 GMM1 任务：`BuildGmm1ProblemConfig`，GMM1 计算<br>结果通过 FIX 写配对 AIV1 UB（低 128KiB mailbox）<br>`gmm1Tile` 循环 | `WS.tasks`/`WS.routeInfo`（`LoadFragment`：expert/rowBegin/gmm1TileBegin）<br>`SYM.rxX`（SegmentedRowIO 按多 RowSegment gather 直接进 L1）<br>`WS.gather`（gathered scale）<br>`EXT.w1/s1`（通过 AIV0 dequant 到 L1，Cube 读 L1 B）<br>`WS.inputScaleDone[g]`（wait） | `WS.gmmIssued[core] = ++seq`（FIX full enqueue 后）<br>**不写 routed GMM1 结果到 GM**（FIX→UB）<br>FIX UB（非 GM） | `W-FIX full/empty`（Cube↔配对 AIV1）<br>`W-L1-B`（Cube↔配对 AIV0）<br>无跨 rank | `WS.inputScaleDone[g] >= 1`（`EV5-GS-DONE`）<br>`EV7-FIX-EMPTY` 释放槽 | `EV6-GMM1-FIX-FULL(core,tile)`<br>`EV6-GMM1-ISSUED(core)`（`WS.gmmIssued`） |
| **AIV0** | 与配对 Cube 的 GMM1 W4 prologue/dequant：读 FP4 权重，FP4→FP8 写 L1 B 槽<br>每 K tile 与 Cube 做 L1 B full/empty 握手 | `EXT.w1/s1`（按 expert 或 `routed_table` 间接读 int64 表）<br>`WS.tasks`/`WS.routeInfo`（fragment 调度） | 写 UB/L1 B（片上，非 GM）<br>不写 GM 输出 | `W-L1-B`：向 Cube 发 B full / 等 B empty（`CrossCoreSetFlag/WaitFlag`） | L1 B empty / `WS.tasks` 调度 | `EV6-W4-L1-B-FULL` / 等 `EV6-W4-L1-B-EMPTY` |
| **AIV1（所有 block，FIX 配对消费者）** | `ConsumeIssuedReorders` 消费 GMM1 FIX tile：`UbRoutedActivation::Run` → clamp10 + SwiGLU + BF16 round + MXFP8 quant<br>释放 FIX mailbox<br>同时维护低优先级 `SharedActivationState::TryOne` | `WS.gmmIssued[core]`（IssuedCount）<br>`WS.routeInfo`（fragment/group）<br>FIX UB（gate/up BF16，非 GM）<br>activation ring 检查 `WS.gmm2Done[g-64] >= H/256`<br>type=1 读 `WS.gatherW`<br>SharedActivation：`WS.sharedGmm1Done[tile]`、`WS.sharedGmm1` | `WS.act[ringRow]`（FP8 E4M3，N=256 列 tile）<br>`WS.actS[ringRow]`（E8M0）<br>`WS.actDone[g] += 1`（MTE3 输出 drain 后）<br>SharedActivation：`WS.sharedAct`/`WS.sharedActS`，`WS.sharedActDone[g] += 1` | `W-FIX full/empty`（与配对 Cube）<br>无跨 rank | `EV6-GMM1-FIX-FULL`（等 Cube）<br>`WS.gmm2Done[g-64]`（ring 信用）<br>SharedActivation：`WS.sharedGmm1Done[tile]` | `EV6-ACT-DONE(group)`（`WS.actDone++`）<br>`EV6-FIX-EMPTY`<br>Shared：`EV6-SHARED-ACT-DONE` |

**关联**
- **GMM1 输入链**：`EV5-GS-DONE(g)`（`WS.inputScaleDone=1`）+ `SYM.rxX`（P4 已到的 payload，由 `EV4-DISP-X-TX` 写入）+ `WS.gather`（P5 写入）→ Cube GMM1；Cube 的 fragment 调度来自 P3 `WS.tasks`/`WS.routeInfo`（`EV3-SUMMARY`）。
- **FIX 配对**：`EV6-GMM1-FIX-FULL`（Cube→AIV1）与 `EV6-FIX-EMPTY`（AIV1→Cube）是单槽 `RoutedFixChannel` 握手；AIV1 `CompleteIssuedOne` 取 `WS.gmmIssued[core]` 作为提交预算，保证不越过 AIC 实际发过的 tile；AIV1 消费后 `ReleaseCompleted` 回 empty。
- **Activation 输出**：`WS.act`/`WS.actS`（ring 行 = `group%64`）→ **P7 Cube GMM2** 读取；`WS.actDone[group]` 累加 18（`I/128=18` 逻辑 tile）→ `EV7-GMM2-GATE`（Cube `WaitComputeFlag(actDone, g, Gmm1Tiles)`）。
- **Ring 回边**：activation 写 ring group `g>=64` 前等 `WS.gmm2Done[g-64] >= H/256`（P7 scatter 完成旧组所有 20 个 N tile）；scale gather ring 侧等 `WS.actDone[g-64]`（P6 的旧组 GMM1 已消费完 `WS.gather`）。这两条 credit 把 P6/P7 跨 group 连成环形流（不同 group 间无环，同一 ring slot 有先后）。
- **SharedGmm1 链（S=1）**：`EV3-SHARED1-DONE(tile)`（`WS.sharedGmm1Done`）→ AIV1 在协作循环空闲时 `SharedActivationState::TryOne` → 读 `WS.sharedGmm1` → 写 `WS.sharedAct`/`WS.sharedActS`（DSV4.1 shared 为 FP8）→ `WS.sharedActDone[g]++`；`SharedActivation` 可跨 P6/P7/P8 低优先级执行，不占通信 owner 的必须路径。

**函数/操作说明**
- `RunCubeAndPrologue`
  - AIC 和配对 AIV0 共用同一份 `ComputeBatchTask` 调度。
  - AIC 做 GMM，AIV0 做 W4 权重 dequant 到 L1。
  - 每个 tile 的归属通过 group 旋转和反向 core residue 均衡。
  - 目的：一个连续专家流水需要跨 GMM1/GMM2 保持 L1/L0/事件状态，不能每个 stage 重新初始化。AIC 与 AIV0/AIV1 使用同一份任务表和 tile 归属规则，才能保证 FIX tile 类型、顺序和目的核完全对齐。group 相位旋转避免稀疏专家总把首 tile 压到同一个核上。
- `RunComputeFragment`
  - 处理一个 M256 group 的 GMM1 或 GMM2。
  - AIC 等 `inputScaleDone` / `actDone`，读输入并从 FIX 写配对 AIV1 UB。
  - 写完发 `gmmIssued`。
  - 目的：以 fragment 为单位组织问题配置、输入地址、权重反量化和 tile 执行，能够把一个专家内的不同 M256 组独立就绪、独立计算，避免等整专家输入齐全。FIX 直接写配对 UB 省掉 GMM1 中间 GM 落盘，`gmmIssued` 告诉 AIV1 哪些 tile 已经可以消费。
- `RoutedFixChannel`
  - 单槽 FIX mailbox 的 full/empty 握手。
  - AIC 等 empty 再写，AIV1 等 full 再消费，消费后回 empty。
  - 目的：配对 AIV1 的低 UB 只有一个 FIX mailbox slot，AIC 不能等 AIV1 慢下来还继续覆盖。full/empty 信用保证生产者与消费者严格交替。这个握手走片上同步，不走 GM，才能保持 GMM1→Activation 和 GMM2→Scatter 的低延迟。
- `RoutedCompletionConsumer` / `ConsumeIssuedReorders`
  - 按与 AIC 相同的 tile 顺序消费 FIX。
  - GMM1 tile 交给 activation，GMM2 tile 交给 scatter。
  - 目的：AIV1 必须在不知道 AIC 当前 FIX 内容的情况下判断它是 GMM1 还是 GMM2。复用与 AIC 相同的 `ComputeTask` 和 tile ownership cursor 就能静态推出顺序，`gmmIssued` 再限制只能消费已经发出的 tile。每轮限制消费一个 item 是为了让 AIV1 主循环还能公平服务 Dispatch/Combine 和 shared 激活。
- `UbRoutedActivation`
  - 从 FIX UB 读 gate/up。
  - 做 clamp、SwiGLU、BF16 round、MXFP8 量化。
  - 写 `WS.act` / `WS.actS`，并累加 `WS.actDone`。
  - 目的：GMM1 的 BF16 输出需要按 DSV4.1 的 clamp+SwiGLU 语义转成激活，再按 block32 量化成 MXFP8，GMM2 才能消费。放在配对 AIV1 上紧接 FIX 执行，可以避免 gate/up 写回 GM。`actDone` 按 tile 累加，GMM2 等满 18 个逻辑 tile 才启动，确保整组激活完整。
- `SharedActivationState::TryOne`
  - AIV1 空闲时推进一个 shared 激活 slice。
  - 读 `WS.sharedGmm1`，写 `WS.sharedAct` / `WS.sharedActS`，累加 `WS.sharedActDone`。
  - 目的：shared 激活计算量固定且不依赖跨卡通信。把它作为低优先级任务塞进 AIV1 的空闲轮询，可以利用等待 FIX/Dispatch/Combine 的空隙，不阻塞路由主路径。按 slice 完成计数则让 SharedGmm2 可以按 group 提前启动。

---

### Phase 7 — Routed GMM2 + Direct Scatter

**入口**：`EV6-ACT-DONE`（`WS.actDone[group] >= Gmm1Tiles`，满 18）；Direct ring 信用 `EV8-SLOT-FREE`（旧 CV slot）；`EV3-SUMMARY`。
**出口**：`EV7-SCATTER-DONE[group]`（`WS.gmm2Done[group]++`，每 N tile 加 1，满 20）、FIX `full/empty`。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | `RunCubeAndPrologue` 中 GMM2：`BuildGmm2ProblemConfig`，计算<br>结果 FIX 写配对 AIV1 UB<br>每个 fragment 的 GMM2 前做 ring slot 等待（`WaitGmm2RingSlots`） | `WS.tasks`/`WS.routeInfo`（fragment）<br>`WS.act`/`WS.actS`（ring 输入）<br>`EXT.w2/s2`（经 AIV0 dequant 到 L1）<br>`WS.actDone[group]`（wait）<br>`WS.gmm2SlotFree[peerOrd,slot]`（wait ring） | `WS.gmmIssued[core] = ++seq`<br>FIX→AIV1 UB<br>不写 routed GMM2 GM（scatter 在 AIV1） | `W-FIX full/empty`<br>`W-L1-B`<br>无跨 rank | `EV6-ACT-DONE`（满 18）<br>`EV8-SLOT-FREE`（若 ring）<br>`EV7-FIX-EMPTY` | `EV7-GMM2-FIX-FULL`<br>`EV7-GMM2-ISSUED` |
| **AIV0** | 配对 GMM2 W4 prologue/dequant：读 FP4 `weight2/scale2`，FP4→FP8 写 L1 B<br>与 Cube L1 B 握手 | `EXT.w2/s2`（或地址表）<br>`WS.tasks` | 写 L1 B（非 GM） | `W-L1-B` | L1 B empty / 调度 | `EV7-W4-L1-B-FULL` |
| **AIV1（所有 block，FIX 消费者）** | `ConsumeIssuedReorders` 消费 GMM2 FIX tile：`ReorderGmm2TileAsync` / `FlushPending`：按 `RowSegment` 直接 scatter 到最终布局<br>MTE3 drain 后 `AtomicAdd(WS.gmm2Done[group],1)`<br>释放 FIX mailbox | `WS.gmmIssued[core]`<br>`WS.routeInfo`（`RuntimeSegments`/`RuntimePeerSpans`）<br>FIX UB tile（BF16 256×256，非 GM）<br>`WS.gmm2SlotFree` 仅在 AIC 等待<br>Direct scatter 目标 | 远端 source：`WS.gmm2Out`（ring：`(peerOrd*16+(cv&15))*cvRows`<br>linear：`receiveRow`）<br>self source：`SYM.retY + returnRow*H*2`<br>`WS.gmm2Done[group] += 1`（每 N tile） | `W-FIX full/empty`<br>无跨 rank | `EV7-GMM2-FIX-FULL`<br>无 FIX 槽信用等待 | `EV7-SCATTER-DONE(group)`（`WS.gmm2Done++`）<br>`EV7-FIX-EMPTY` |

**关联**
- **GMM2 输入链**：`EV6-ACT-DONE[g]`（P6 AIV1 写 18 次）→ Cube `WaitComputeFlag(WS.actDone, g, 18)`；`WS.act`/`WS.actS`（P6 写入）→ Cube GMM2 读取；`EXT.w2/s2`（AIV0 dequant）→ Cube L1。
- **Scatter 输出链**：
  - **远端 source 行**：写 `WS.gmm2Out` ring/linear → P8 `PairedReorderedPrefix` 读 `WS.gmm2Done[group]`（需满 `H/256=20` 个 N tile）→ `EV8-COMB-Y-TX` 读取并 PUT 回源 rank `SYM.retY`；
  - **self source 行**：直接写本 rank `SYM.retY`（`returnRow` 来自 routeInfo `returnBase[rank]+peerRow`）→ P8 `TrySelf` 检查 prefix → 本地写 `SYM.combRdy[rank][cv]=epoch`；
  - **ring 复用**：P8 Direct CQE 越过某 CV 的发布 WQE 后写 `WS.gmm2SlotFree[peerOrd][slot]=cv+1`（`EV8-SLOT-FREE`），P7 Cube `WaitGmm2RingSlots` 等待旧 slot 信用；这构成 P7↔P8 的 credit 回边。
- **`WS.gmm2Done` 三重消费者**：P8 Combine prefix、P6/P7 activation ring credit（旧组 `gmm2Done[g-64]>=20`）、P9 self 路由（经由 P8 `TrySelf` 写 `SYM.combRdy` 后再被 Reduce 等）。
- **P7/P8 重叠**：`paired_reordered_prefix` 按 span 检查 `gmm2Done[group]>=20`，M256 组一满就可以进入 P8 PUT，不必等所有 fragment 完成；未完成组会成为 prefix 边界，已就绪的组/CV 可以先发。

**函数/操作说明**
- `WaitGmm2RingSlots`
  - GMM2 前检查 `WS.gmm2SlotFree`，避免覆盖 Combine 仍在读的 ring slot。
  - 目的：DSV4.1 大容量下 `gmm2Output` 使用每 peer 16 个 CV 的小 ring，而不是全量行。AIC 在写某个 ring slot 前必须确认 Combine 已经完成该 slot 的旧数据发送，否则会覆盖 NIC 正在读或尚未发送完的 BF16 结果。
- `ReorderGmm2TileAsync`
  - 从 FIX UB 读一个 GMM2 tile。
  - 远端行写到 `WS.gmm2Out` ring/linear。
  - self 行直接写 `SYM.retY`。
  - 目的：GMM2 FIX 输出是 tile-major 的，而 Combine 回传需要按源 rank/CV 的最终行布局读取。趁 tile 还在 UB 时直接 scatter 到最终位置，可以省掉一次 GM 重排。self 行直接写对称 `returnY`，无需经过 Combine 网络。异步 ping-pong 让下一 tile 的加载/计算和前一个 tile 的 MTE3 写重叠。
- `Gmm2RemoteRow`
  - 计算远端 source 行在 `WS.gmm2Out` 中的 ring/linear 行号。
  - 目的：同一份 row segment 在通信布局、ring 布局和 self 返回布局中的地址不同。这个映射把 source/CV 映射到 ring 的 `(peerOrd, slot)` 行区，保证 P7 scatter 写的位置正是 P8 Combine 读取的位置。
- `FlushPending` / `gmm2Done`
  - MTE3 完成后累加 `WS.gmm2Done[group]`。
  - GMM2 每个 N tile 加 1，满 20 才表示整个 M256 行可用。
  - 目的：Combine 只能发送整行 H 列都已完成的结果，不能发只算了前几个 N tile 的行。每个 N tile 的 GM 写完成后才递增计数，可以确保 Combine 看到计数达标时所有列的数据已经落盘可见。

---

### Phase 8 — Combine Return + SharedGmm2（+ CQE Ring 信用）

**入口**：`EV7-SCATTER-DONE`（prefix 可按组逐步就绪）、`EV4-PACK-RDY`/`DispatchDone`、`EV3-START-RX`、`EV3-SUMMARY`（recv chunks/routeInfo）。
**出口**：`EV8-COMB-RDY-TX`、`EV8-SLOT-FREE`、`EV8-P1-FIN-TX`、`EV8-SHARED2-DONE`。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | 完成 `RunCubeAndPrologue` 后 `MarkCubeComplete`（`WS.localFlags[AicDone]++`）<br>等每 core `RoutedPrologueReleased` 后进入 `SharedGmm2`（按 group 等 `WS.sharedActDone`，计算 N=H） | SharedGmm2：`WS.sharedAct/WS.sharedActS`、`EXT.sharedW2/sharedS2`<br>`WS.sharedActDone[group]`（wait）<br>`WS.localFlags[RoutedPrologueReleased]`（wait）<br>`WS.tasks`（routed 末段） | `WS.sharedOut`（BF16 输出）<br>`WS.sharedRoutedOut[group] += 1`（每 N256 tile）<br>`WS.localFlags[AicDone]` | — | `EV7-SCATTER-DONE` 后的 routed prologue 释放 flag<br>`EV6/EV7-SHARED-ACT-DONE`（`WS.sharedActDone >= (I_s/256)*ceil(rows/128)`） | `EV8-AIC-DONE`<br>`EV8-SHARED2-DONE(group)`（`WS.sharedRoutedOut++`） |
| **AIV0** | 完成 `RunCubeAndPrologue` 配对 W4 prologue（GMM2 尾段）<br>释放本 core UB/事件后写 `WS.localFlags[RoutedPrologueReleased + block]=1`<br>随后准备进入 Reduce | `EXT.w2/s2`（尾段）<br>`WS.routeInfo`<br>`WS.sharedRoutedOut`（Reduce 前不读，P9 读） | `WS.localFlags[RoutedPrologueReleased+block]=1`（每 block）<br>`WS.sharedRoutedOut` 等由 Reduce 读 | W-L1-B 尾段<br>无跨 rank | 等 Cube 最后 L1 slot<br>无 `SyncAll` | `EV8-PROLOGUE-RELEASED` |
| **AIV1 peer owner** | `TryCombine`：等 PackDone + DispatchDone(peer) + Start<br>按 CV 轮转查 `paired_reordered_prefix`<br>每批 ≤128 行 PUT BF16 到源 rank `SYM.retY`<br>CV 尾发 SO `combRdy[sourceSlot=本专家rank][cv]`<br>self CV 本地写 flag<br>全 CV 完后（含双 QP secondary drain）发 `phase1 finished` | `WS.gmm2Out`（ring/linear 源行）<br>`WS.gmm2Done[group]`/`WS.routeInfo`（prefix）<br>Direct：`WS.directEpoch`、SQ/CQ/WQE/DB<br>`SYM.p0[peer]`（已读）<br>`WS.localFlags[PackDone]`、本 peer 的 DispatchDone 状态 | 目标源 rank 对称：`SYM.retY + (remoteRow+sent)*2H`（URMA RO PUT）<br>目标 source 对称 `SYM.combRdy[本专家rank][cv] = epoch`（SO/WQE）<br>self：本 rank `SYM.combRdy[rank][cv]=epoch`（本地写）<br>目标 peer `SYM.p1[本专家rank]=epoch`（`phase1 finished`）<br>`WS.gmm2SlotFree`（CQE 越过发布点后写）<br>Direct 写 SQ/CQ/WQE/DB<br>`WS.localFlags[ReorderDone]`（selfRemaining=0 时） | `W-COMB-Y (URMA RO/WQE)`<br>`W-COMB-RDY (URMA SO/WQE)`<br>`W-P1-FIN (URMA SO/WQE)`<br>Direct SQ/CQ/DB | `EV7-SCATTER-DONE` prefix<br>`packDone`<br>`DispatchDone(peer)`<br>`EV3-START/RX`<br>Direct `EnsureSpace/PollOne` | `EV8-COMB-Y-TX(peer→source,cv)` / `EV8-COMB-RDY-TX` / `EV8-P1-FIN-TX` / `EV8-SLOT-FREE` / `EV8-REORDER-DONE` |
| **AIV1 helper / 低优先级** | helpers 收尾 Pack（MarkPackWorkerComplete）<br>可能继续低优先级 `SharedActivationState::TryOne` 做 shared 激活<br>进入主循环退出检查<br>`SharedIncoming::Poll` 非阻塞观察 peer finished | `WS.sharedGmm1Done`、`WS.sharedGmm1`（shared act）<br>`WS.packRoundCount`/`WS.batches` | `WS.sharedAct/sharedActS`<br>`WS.sharedActDone`<br>`WS.localFlags[PackDone]`<br>`WS.localFlags` observers | 无跨 rank 发送（peer owner 才发 Combine） | sharedGmm1Done<br>无 progress 时 backoff<br>`peer.Done()` 等退出条件 | `EV8-SHARED-ACT-DONE`（若低优先级任务完成）<br>`EV8-PACK-DONE` |
| **AIV1 全部 (FIX 配对)** | 继续消费 P7 末尾残留 GMM2 FIX tile 并 scatter<br>与 peer owner Combine 并发 | FIX UB / routeInfo / gmm2Out | `WS.gmm2Done`<br>self `SYM.retY` | W-FIX | `EV7-GMM2-FIX-FULL` | `EV7-SCATTER-DONE` / `EV7-FIX-EMPTY` |

**Combine 逐 CV 关联（含跨 rank）**

```mermaid
sequenceDiagram
    autonumber
    participant P7 as 专家 rank p AIV1 FIX/scatter
    participant P8 as 专家 rank p AIV1 peer owner (源 r)
    participant LOCAL as 专家 rank p WS
    participant SRC as 源 rank r 对称窗口
    participant R9 as 源 rank r Reduce

    P7->>LOCAL: scatter 到 WS.gmm2Out ring/linear 或 self SYM.retY
    P7->>LOCAL: gmm2Done[group]++ (每个 N tile, 共 20 满)
    P8->>LOCAL: paired_reordered_prefix 检查 gmm2Done[group]>=20 (EV7-SCATTER-DONE)
    P8->>SRC: URMA RO PUT BF16 Y ≤128 行/chunk → SYM.retY[remoteRow+sent] (EV8-COMB-Y-TX)
    P8->>SRC: URMA SO/WQE SYM.combRdy[p,cv] = epoch (EV8-COMB-RDY-TX)
    R9->>R9: Reduce 等 SYM.combRdy[p,cv]==epoch (EV9-COMB-RDY-RX)
    R9->>SRC: 读 SYM.retY 对应 expandedRow 行
    P8->>SRC: 所有 CV 完成后 URMA SO SYM.p1[p]=epoch (EV8-P1-FIN-TX)
    P8->>LOCAL: Direct CQE 越过发布 WQE → gmm2SlotFree[pPeer,slot]=cv+1 (EV8-SLOT-FREE)
    LOCAL-->>P7: P7 GMM2 后续 ring slot 等待 EV8-SLOT-FREE
```

**关联要点**
- `EV8-COMB-Y-TX` 写源 rank `SYM.retY` 的 `remoteRow+...`，其中 `remoteRow = routeInfo.returnBase[src]+peerRow`，即源 rank 的本地展开行号；源 P9 Reduce 从 `SYM.retY + inverse[flatRoute]*H*2` 读取同一行。`EV8-COMB-RDY-TX` 严格晚于同一 CV 的所有 Y PUT（同 QP SO 强序）。
- `EV8-P1-FIN-TX` 是一个 peer owner 对**其 peer** 的所有 Combine CV 发完的完成事件：仅在 `remaining_==0` 且双 QP secondary 已 drain（EP4 hybrid）后发出；它对应源 rank P10 的 `EV10-P1-FIN-RX`。
- self CV 无 `EV8-COMB-Y-TX`，由 P8 `TrySelf` 等 prefix 满后本地写 `SYM.combRdy[rank][cv]`（`EV8-SELF-COMB-RDY`）；P9 self 路由等同一个 `SYM.combRdy`，不需要网络。
- `EV8-SLOT-FREE` 仅 Direct WQE + ring 模式存在：Combine 数据 WQE 的 CQE 越过发布 WQE 的 `slotTargetHead` 后，写 `WS.gmm2SlotFree[peerOrd][slot]`；P7 `WaitGmm2RingSlots` 在 GMM2 前等它。标准 UDMA fallback 无 ring，无此事件，使用 linear `WS.gmm2Out`。
- `SharedGmm2` 无跨 rank：`EV6/EV7-SHARED-ACT-DONE` → `WS.sharedActDone` → Cube `SharedGmm2` 读取 `WS.sharedAct/sharedActS` → 写 `WS.sharedOut` + `WS.sharedRoutedOut[group]` → P9。

**函数/操作说明**
- `PairedReorderedPrefix`
  - 按 peer span 检查 `WS.gmm2Done[group] >= H/256`。
  - 返回连续可发送的 BF16 行数。
  - 目的：一个接收 CV 的行可能跨越多个 expert M256 group。Combine 必须发送“从起始行开始连续就绪的前缀”，因为接收方的 `returnY` 和 Reduce 按行号查找结果。如果跳过未完成洞去发后面的行，接收方无法判断中间缺失何时补齐。按 span 检查让组一完成就能推进，同时保证发送前缀无空洞。
- `InitReceive` / `TryCombine`
  - `InitReceive` 建立本 peer 的 recv CV 和 self CV 任务表。
  - `TryCombine` 等 Pack/Dispatch 完成和 start，推进 `TryRemote` / `TrySelf`。
  - 所有 CV 完成后发布 `phase1 finished`。
  - 目的：Combine 不能在 Dispatch 或 Pack 未完成时误发或漏发数据，所以需要等发送侧完成并进入接收侧。InitReceive 把本 owner 负责的 CV 和 self CV 静态分配好，保证每个 CV 只由一个 owner 发一次。全部 CV 发完后发布 finished，告知源 rank 本轮对该 peer 的回传已经完成，便于安全复用缓冲。
- `TryRemote` / `TrySelf`
  - `TryRemote` 每次最多发 128 行 BF16 到源 rank，CV 末尾发 `combRdy`。
  - `TrySelf` 不发网络，只等 self prefix 完成后本地写 `combRdy`。
  - 目的：远端结果必须通过 URMA PUT 回源 rank 的 `SYM.retY`，并且 CV 尾部的 `combRdy` 只能在该 CV 全部行写完之后发布，这样源端 Reduce 才能以 CV 为粒度等待。分成 128 行小批可以控制消息大小并尽早开始回传。self 行已经由 scatter 写在本 rank，直接本地置 flag 可以省掉无意义的自发送。
- `PollSlotCompletions`
  - Direct 路径读取 CQE，发布 WQE 完成后归还 `WS.gmm2SlotFree`。
  - 目的：gmm2Output ring slot 的复用必须等 Combine 的 RDMA 写真正从本地缓冲发出。Direct CQE 提供这个本地完成证据，所以用它释放 slot，既能限制工作集大小，又不会过早覆盖数据。
- `SharedGmm2`
  - AIC 等 `WS.sharedActDone` 后计算 shared 输出，写 `WS.sharedOut`。
  - 每个 N tile 累加 `WS.sharedRoutedOut[group]`。
  - 目的：shared GMM2 的输入是 shared 激活，必须等对应 group 的激活 slice 完成才能算。它的结果不需要经过通信，只要在本地按 group 发布完成计数，最终 Reduce 就能在 token 所属 group 就绪时把 shared 输出加到 routed 结果上。这样 shared 计算和 routed Combine/Reduce 可以并行。

---

### Phase 9 — Reduce + SharedAdd

**入口**：`EV8-COMB-RDY-TX`（逐 CV）、`EV8-SELF-COMB-RDY`（self）、`EV8-SHARED2-DONE`（shared group）、`EV4-PACK-RDY`（PackDone 全量）、`EV8-REORDER-DONE`/`EV10` 观察（可选）。
**出口**：`EV9-REDUCE-OUT`（写 `EXT.y`），无网络发送。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | 完成 SharedGmm2 的所有 group（可能与本阶段重叠）<br>写 `WS.sharedRoutedOut[group]`<br>无 output 写 | `WS.sharedAct/ActS`、`EXT.sharedW2/S2` | `WS.sharedOut`、`WS.sharedRoutedOut` | — | `WS.sharedActDone[group]` | `EV8-SHARED2-DONE(group)` |
| **AIV0** | `ReduceGeneric<S,true>`（S=1 全 56 AIV 中属于 AIV0 的 28 个）：按 token 等待依赖行，读 `retY`/`sharedOut`，FP32 加权累加 + shared → BF16 RINT 写 `EXT.y` | `WS.localFlags[PackDone]`（WaitPackInverseReady）<br>`WS.inv`（`inverse`）<br>`WS.routeInfo.outgoing`（依赖计算）<br>`EXT.topkIds`、`EXT.topkWeights`<br>`SYM.combRdy[peer,cv]`、`WS.localFlags[IncomingDone]`<br>`SYM.retY[row]`（BF16）<br>`WS.sharedRoutedOut[g]`、`WS.sharedOut`（BF16） | `EXT.y`（BF16 输出，`CAST_RINT` 后写<br>`inputScale`? 不再写） | **本地对称读** `SYM.retY`/`combRdy`（由 P8 URMA 写入）<br>无发送 | `WS.localFlags[PackDone]==vectorCores`（S=1）<br>每 route `SYM.combRdy==epoch` 或 `IncomingDone==EP` 快速路径<br>shared group `WS.sharedRoutedOut>=H/256`<br>`WS.gmm2Done` 仅 self 经 P8 已转 combRdy | `EV9-REDUCE-READY`（谓词）/`EV9-REDUCE-OUT`（写 y） |
| **AIV1（S=1 全 28 block 参与）** | 同 reducer 逻辑<br>同时通信 owner 轮询 `SharedIncoming::Poll`（非阻塞观察 peer finished）<br>完成 Reduce 后进入 P10 等 finished/Quiet | 同上<br>额外 Direct/标准通信完成状态在 P10 | 同上 `EXT.y`<br>低优先级可能已写 `WS.sharedAct` | 同上（读 `SYM`）<br>不新增发送 | 同上<br>`SharedIncoming::Poll` 读取 P8 `SYM.p1`/本地计数 | `EV9-REDUCE-OUT` / `EV9-OBSERVE-PROGRESS` |

**关联**
- **远端 route**：`EV8-COMB-RDY-TX(p→r,cv)` → 源 r `SYM.combRdy[p][cv] == epoch`（`EV9-COMB-RDY-RX`）→ Reduce 读 `SYM.retY[expandedRow]`（由 `EV8-COMB-Y-TX` 的 URMA RO PUT 写入）；每个 token 的 K 条路由可来自不同 peer/不同 CV，需全部满足；`IncomingDone==EP` 快速路径可在所有 peer finished + self 完成后跳过逐 route 轮询（`WS.localFlags[IncomingDone]` 由 P10/loop Poll 写入）。
- **self route**：`EV8-SELF-COMB-RDY`（`SYM.combRdy[rank][cv]`）+ `SYM.retY`（P7 self scatter 直接写入）→ Reduce 同一路径；无网络。
- **shared 融合**：`EV8-SHARED2-DONE[group]`（`WS.sharedRoutedOut[group]>=20`）→ Reduce 等待该 token 所属 M256 group；读 `WS.sharedOut`；与 routed 累加做一次 FP32 加和再 RINT；shared 不乘 `topk_weights`，不参与 `EV9-REDUCE-OUT` 以外的通信。
- **输入依赖**：`WaitPackInverseReady` 等 `WS.localFlags[PackDone]`（P3/P4/P8 Pack worker 全部完成）后才能读 `WS.inv`；因此 `EV9` 依赖 Pack 闭环。

**函数/操作说明**
- `ReduceGeneric` / `ReduceColumns`
  - 全部 AIV 分担 token。
  - 按 route 依赖等 `SYM.combRdy == epoch`，读 `SYM.retY`。
  - S=1 时等 `WS.sharedRoutedOut[group]`，读 `WS.sharedOut`。
  - FP32 加权累加并加 shared，最后只舍入一次 BF16 写到 `EXT.y`。
  - 目的：每个 token 的 K 条专家结果分散在 `SYM.retY` 的不同源/CV 行中，必须按 inverse 找回并按 route 权重在 FP32 中累加，最后和 shared 结果一起只做一次 BF16 RINT 舍入，才能满足 DSV4.1 数值契约。把依赖检查和归约融合在一个流水里，避免额外 finalize kernel 或全核 barrier。token 按 shared group 交错分配可以让早完成的 shared group 立即参与归约。
- `WaitPackInverseReady`
  - 等 Pack worker 全部完成 `PackDone`，确保 `WS.inv` 可读。
  - 目的：Reduce 需要用 `WS.inv[flatRoute] -> expandedRow` 找每一条路由的 `returnY` 行。若 Pack 尚未完成，inverse 可能只写了一部分，Reduce 会读到错误或旧的行号。达标后的 `S_MTE2` fence 还保证之前 MTE3 写的 inverse 对本次 MTE2 读取可见。
- `GenericTryReduceToken`
  - 检查一个 token 的 K 条路由 flag，并用 bitmap 缓存已观察结果。
  - 目的：如果每轮都从头阻塞等待某一条路由，会卡住该 worker 处理其它已就绪 token。无阻塞探测加 bitmap 缓存让 worker 能跳过多轮重复检查，先归约已经 ready 的 token，流水不会因为一条慢路由停摆。
- `ReduceRoutePipeline`
  - 双 stage 搬入 returnY/sharedOut 行，做向量归约并写出结果。
  - 目的：归约需要读 K+1 行大张量再写一行输出，单缓冲会让 MTE2、Vector 和 MTE3 串行。双 stage 让下一块的搬运与当前块计算/写回重叠，提高带宽利用率。读入和写回都在 UB 中完成，减少 GM 中间量。
- `ReduceTokenVF` / `AddSharedOnlyVF`
  - 将 BF16 转 FP32 累加，必要时加 shared，再转回 BF16。
  - 目的：DSV4.1 的累加必须在 FP32 中完成，BF16 只作为最终存储。向量函数一次处理整列并只做一次 RINT 舍入，`AddSharedOnlyVF` 用于 routed 已先算完但 shared 尚未就绪的情况，使两种情况都不需要重读全部 routed 行。
- `IncomingDone` 快速路径
  - 所有 peer finished 后跳过逐路由 flag 轮询，只做一次 acquire fence。
  - 目的：如果所有 peer 都已经发布 phase1 finished，说明它们对本卡的所有 Combine 发送都已完成，逐条检查 `combRdy` 不再必要。一次 acquire fence 就能建立可见性，减少最后阶段的大量 GM 轮询。

---

### Phase 10 — Observe / Quiet / Epoch Commit

**入口**：P9 Reduce 完成；peer owner 的 `SharedIncoming::Poll` 可能已在 loop 中提前累计部分 `IncomingDone`。
**出口**：`EV10-EPOCH-WRITE`、`EV10-FINAL-SYNC`。

| Actor | 模块/任务 | GM 读 | GM 写 | 通信 / 通道 | 等待 (W) | 发出 (E) |
| --- | --- | --- | --- | --- | --- | --- |
| **Cube** | 最终 `TraceLocalSync(3)` 本地 MIX join<br>无网络收尾（AIC 已在 P8 标记 `AicDone`） | — | — | — | `EV10-FINAL-SYNC` | — |
| **AIV0** | 最终本地 join<br>block0/sub0 写 epoch 并复位解耦 sync，然后最终 `SyncAll` | `SYM.epoch`?（写回使用本地 epoch<br>写后 DDR barrier）<br>`SYM.sync1/sync2`（仅清 0） | `SYM.epoch = epoch`（block0 AIV0，bypass DCache + DDR barrier）<br>若 decoupled：`SYM.sync1=0`、`SYM.sync2=0` | — | 两段最终 `SyncAll`（所有核） | `EV10-EPOCH-WRITE` / `EV10-FINAL-SYNC` |
| **AIV1 peer owner** | `while !ObserveIncomingCompletion(owner)` 等所有 peer 的 `SYM.p1[peer]>=epoch` + 本地 `AicDone`/`ReorderDone` 满足<br>然后 `DirectUrmaQuiet`/`Quiet` 等本端 QP/CQ 完成 | `SYM.p1[peer]`（wait >=epoch）<br>`WS.localFlags[AicDone]`（==cubeCores）<br>`WS.localFlags[ReorderDone]`（==communicationWorkers）<br>`WS.localFlags[IncomingDone]`<br>Direct `CQ`（PollOne） | `WS.localFlags[IncomingDone] += 1`（每观察到一个 peer 或 self 完成）<br>Direct CQ/SQ 状态（`cqTail/sqTail` 更新）<br>无远程 GM 写 | `W-P1-FIN-RX`（读本 rank 对称 p1）<br>`URMA quiet`：`sh.quiet_lowlevel(peer, qp=0, UDMA)` 或 Direct `lane.Drain()` | `EV8-P1-FIN-TX`（peer→r）<br>`EV6/7-FIX`/`EV8-REORDER-DONE` 本地 self 完成 | `EV10-P1-FIN-RX`（计数）/`EV10-INCOMING-DONE` / `EV10-QUIET-DONE` |
| **AIV1 helper / 非 owner** | 最终本地 `SyncAll`<br>无 peer quiet（仅 peer owner 可轮询/quiet 自己的 QP） | — | — | — | `EV10-FINAL-SYNC` | — |
| **AIV1 全部** | 最终 `SyncAll` 之后与所有核同序返回<br>下一次 kernel 启动重新读 `SYM.epoch` | — | — | — | 最终 `SyncAll` | `EV10-FINAL-SYNC` |

**关键闭环与下一轮安全**

```mermaid
sequenceDiagram
    autonumber
    participant P8 as 专家 rank p AIV1 peer owner
    participant SRC as 源 rank r 对称窗口
    participant P10 as 源 rank r AIV1 peer owner
    participant LOC as 源 rank r WS localFlags
    participant ALL as 所有本地核
    participant NEXT as 下一 invocation

    P8->>SRC: 所有 Combine CV 完成 → URMA SO SYM.p1[p]=epoch (EV8-P1-FIN-TX)
    P10->>SRC: ObserveIncomingCompletion 读本卡 SYM.p1[p] >= epoch (EV10-P1-FIN-RX)
    P10->>LOC: IncomingDone += 1 (EV10-INCOMING-DONE)
    LOC->>P10: AicDone==cubeCores && ReorderDone==comm (self)
    P10->>P10: Direct lane drain / quiet(QP0) (EV10-QUIET-DONE)
    P10->>ALL: TraceLocalSync(3) SyncAll (EV10-FINAL-SYNC)
    ALL->>SRC: block0 AIV0 写 SYM.epoch=epoch，清 sync1/2
    ALL->>ALL: 第二次 SyncAll，kernel 返回
    ALL->>NEXT: 下一轮 P0 读 SYM.epoch 新值，P1 清零 flags，P3 发布新 p0
```

**关联要点**
- **P8→P10**：`EV8-P1-FIN-TX`（每个 peer owner 对其 peer）→ `EV10-P1-FIN-RX`（源 rank peer owner 读本卡 `SYM.p1[peer] >= epoch`）。`>=` 容忍快 peer 已进入下一轮；每个观察者只累计一次。
- **self 完成**：`AicDone` 由每个 AIC 在 P8 `MarkCubeComplete` 计数；`ReorderDone` 由每个 primary peer owner 在 P8 `TrySelf` 完成 self CV 后 `MarkReorderComplete` 计数；`ObserveIncomingCompletion` owner0 等 `AicDone==cubeCores && ReorderDone==communicationWorkers` 后才将 self 计入 `IncomingDone`。不能只等 AIC（scratch 完成不代表 self scatter 完）。
- **Quiet 语义**：标准路径 `aclshmemx_udma_qp_quiet(peer,0)` 仅保证本端该 QP 的所有提交本地完成（不代表远端应用已消费）；Direct `lane.Drain()` 等 CQ 完成。跨 invocation 对称接收区/routeInbox 的安全由 `EV8-P1-FIN-TX`/`EV10-P1-FIN-RX` 的远端观察闭环 + 最终本地 join 保证。
- **epoch 发布**：block0 AIV0 写 `SYM.epoch = epoch`，DDR barrier；第二次 `SyncAll` 保证同卡内所有核/后续 launch 可见；下一轮 P0 读 `epoch+1`。ACLGraph 场景下 host 不参与 epoch 递增。
- **`IncomingDone`**：由 P10（以及 loop 中 `SharedIncoming::Poll` 的非阻塞观察）累加；P9 Reduce 的 `AllReduceInputsReady` 快速路径读取 `WS.localFlags[IncomingDone]==EP`，可在所有 peer finished 时省去逐 route flag 轮询；它不是网络发送事件。

**函数/操作说明**
- `ObserveIncomingCompletion`
  - 观察每个 peer 的 `SYM.p1[peer] >= epoch`。
  - owner0 同时等 `AicDone` 和 `ReorderDone`，确认 self 完成。
  - 满足后累加 `IncomingDone`。
  - 目的：kernel 返回或下一轮复用对称接收区之前，必须确认每个 peer 对本卡的回传都已完成，且本卡 self 路径也已经落到 `returnY`。peer finished 用 `>= epoch` 允许空边快 peer 提前进入下一轮，本地 AicDone 加 ReorderDone 则避免只等 Cube 就误以为 self scatter 已完成。
- `DirectUrmaQuiet`
  - Direct 路径 drain CQ，标准路径 quiet QP0。
  - 只保证本端提交完成，不代表远端已消费。
  - 目的：退出前必须让本端已提交的 SQ/WQE 和 CQ 完成，否则 kernel 结束后工作区可能仍被 NIC 访问。对端是否消费完由 phase1 finished 握手保证，所以 quiet 只用于本端收尾，不能替代跨 rank 完成观察。
- `MarkReorderComplete`
  - primary peer owner 完成所有 self CV 后累加 `ReorderDone`。
  - 目的：self 路由没有网络回传，GMM2 scatter 写 `SYM.retY` 后还需要确认每个 self CV 都已完成并写 flag。单独记录 ReorderDone 可以让 owner0 在 self 全部安全后再计入 IncomingDone，避免与 AIC 完成或其它 worker 的 scatter 竞态。
- `TraceLocalSync` / `SyncAll`
  - 收尾本地 MIX join。
  - block0 AIV0 写回 `SYM.epoch` 并清解耦 sync。
  - 再做一次 final SyncAll。
  - 目的：第一次 join 确保所有本地 reducer、owner 观察和 quiet 都完成，随后才能更新持久 epoch。block0 写回新 epoch 后，第二次 join 保证同卡所有核和后续 launch 都看到新的 generation，下一轮 flag 判定才会基于新 epoch。清解耦 sync 则是防止跨窗口复用残留。

---

## 5. 跨阶段/跨 rank 关联总表（TX → RX → 下游）

| 关联 ID | TX（阶段 / Actor） | 传输 / 目标 | RX（阶段 / Actor / 条件） | RX 后直接下游 | 备注 |
| --- | --- | --- | --- | --- | --- |
| **L1** | P2 AIV worker<EP `RouteExchange` | MTE → peer `SYM.rin[src]`<br>`SYM.rRd[src]=epoch`（含 self） | P3 AIV0 core<EP `ReadRouteSource`：`SYM.rRd[src]==epoch`，读 `SYM.rin[src]` | 写 `WS.routeInfo.incoming/returnBase` → `RouteSummary` → `WS.tasks/routeInfo/routeCfg` | single mailbox 无 double buffer<br>靠 P10 finished 闭环复用 |
| **L2** | P3 AIV1 peer `PublishPeerStart` (MTE) | 向每个 peer `SYM.p0[rank]=epoch` | P4 `TryDispatch` / P8 `TryCombine`：读本地 `SYM.p0[peer]>=epoch` | 允许发 Dispatch/Combine<br>接收端保证已 `EV1-RESET` | self 不含（peer owner 只给 remote peers 发） |
| **L3** | P4 AIV1 peer `TryDispatch`: X/Scale RO PUT + SO `SYM.dispRdy[rank][cv]=epoch` | URMA → peer `SYM.rxX/rxS` + `SYM.dispRdy`<br>Direct WQE 3 WQE/批 | P5 AIV1 helper `AreGroupInputsReady`：逐 segment `dispRdy[src][cv]==epoch`，读 `SYM.rxS` | `GatherInputScale` → `WS.gather` + `WS.inputScaleDone[g]=1` → P6 Cube GMM1 | self 行由 Pack 写 `SYM.rxX/rxS` + `WS.packReady`，不经 L3 |
| **L4** | P4/P3 Pack 稳态/启动 | 写 `WS.packReady[rank][cv]`<br>self 写 `SYM.rxX/rxS`<br>写 `WS.expX/expS`/`WS.inv` | P4 peer `TryDispatch` 等 `packReady>=rows`<br>P5 self segment 等 `packReady>=rows`<br>P9 Reduce 等 `PackDone` | self 输入就绪 / Dispatch 可用 / `inverse` 可用 | `PackBatch` 在 MTE3_S 后发布 |
| **L5** | P6 Cube GMM1 → paired AIV1 | `W-FIX` full/empty（UB mailbox）<br>`WS.gmmIssued[core]` | AIV1 `ConsumeIssuedReorders` 等 FIX full，读 UB，回 empty | activation 写 `WS.act/actS`，`WS.actDone[g]++`（18 满） | 所有 AIV1 block 都参与配对<br>非仅 peer owner |
| **L6** | P6 AIV1 activation | 写 `WS.act/actS` ring<br>`WS.actDone[g]++` | P7 Cube GMM2 等 `WS.actDone[g]>=18`，读 `WS.act/actS`<br>P5 scale ring 等旧 `actDone[g-64]` | GMM2 开始<br>旧 group scale ring 复用 | ring 行 = `g%64` |
| **L7** | P7 Cube GMM2 → paired AIV1 | `W-FIX` full/empty<br>`WS.gmmIssued`<br>ring slot 等 `WS.gmm2SlotFree` | AIV1 scatter 读 UB，写 `WS.gmm2Out`（远端）/ `SYM.retY`（self），`WS.gmm2Done[g]++` | P8 `PairedReorderedPrefix` 等 `gmm2Done>=20`<br>P6 activation ring 复用等旧 `gmm2Done[g-64]>=20` | 每 N tile 加 1，满 20 才整行可发 |
| **L8** | P8 peer `TryRemote`: URMA RO PUT Y + SO `SYM.combRdy[peer][cv]=epoch` | URMA → source `SYM.retY[remoteRow]` + `SYM.combRdy` | P9 source Reduce：逐 route `SYM.combRdy[peer][cv]==epoch`（或 `IncomingDone==EP`）<br>读 `SYM.retY[expandedRow]` | FP32 加权累加 + shared → `EXT.y` | Y 行号 = source 展开行<br>flag 与同 QP data 强序 |
| **L9** | P8 peer `TrySelf` | 本地写 `SYM.combRdy[rank][cv]=epoch`（无 PUT）<br>P7 self scatter 已写 `SYM.retY` | P9 Reduce self route 等 `SYM.combRdy[rank][cv]==epoch` | 与 remote route 同样归约 | self flag 由 P8 `TrySelf` 在 prefix 满后写 |
| **L10** | P8 Direct CQE（Combine WQE） | 写 `WS.gmm2SlotFree[peerOrd][slot]=cv+1` | P7 Cube `WaitGmm2RingSlots` 等 `>= cv-16+1` | 释放 gmm2Output ring slot 供后续 GMM2 scatter | 仅 Direct + ring<br>标准 UDMA 无此环 |
| **L11** | P8 peer `TryCombine` 末尾 SO `SYM.p1[rank]=epoch` | URMA → source `SYM.p1` | P10 source peer owner `ObserveIncomingCompletion` 等 `SYM.p1[peer]>=epoch`<br>本地 `AicDone`/`ReorderDone` | `IncomingDone++`<br>全 EP+self 后可 Quiet / 最终 join | `>=` 容忍快 peer<br>空边也发 finished |
| **L12** | P3/P8 SharedGmm1/Activation/SharedGmm2（S=1） | 本地 workspace：`WS.sharedGmm1Done` → `WS.sharedAct`/`sharedActDone` → `WS.sharedOut`/`sharedRoutedOut` | AIV1 低优先级 SharedActivation<br>P8 Cube SharedGmm2<br>P9 Reduce | `Reduce` 等 `sharedRoutedOut[g]>=20`，读 `sharedOut` 加和 | 无跨 rank 通信<br>shared 不乘 topk weight |
| **L13** | P1 Reset | 本地/对称清零 `SYM.dispRdy`、`SYM.combRdy`、`SYM.p1` | P4/P8 发送端写入前由 `EV3-START` 保证接收端已清零<br>P5/P9 等待 `==epoch` | 防止上一轮 flag 误触发 | start 发布在 reset 完成后 |
| **L14** | P10 epoch commit | block0 AIV0 写 `SYM.epoch=epoch` + DDR barrier<br>最终 SyncAll | 下一 invocation P0 读 `SYM.epoch` → `epoch+1` | 所有 `==/>=epoch` 判定刷新 | ACLGraph 安全，host 不写 |
| **L15** | P1/P3 AIC `SharedGmm1` 完成（每 block 一次） | 本地 `WS.localFlags[SharedGmm1Done]` atomic add（aggregate，`==cubeCores`） | P4 小 bs S=1 `TryDispatch` 闸门（`sharedHeadReady_`）<br>与 `WS.sharedGmm1Done[tile]` 分属两个 flag | 小 bs 前 `max(1,bs/1024)` 步可先发，之后等 aggregate 满 | 仅 `bs<4096` 生效<br>`sharedGmm1Done[tile]` 仍供 P6 SharedActivation |

### 5.1 事件依赖图（含跨 rank 连线）

```mermaid
flowchart TB
    subgraph R_RANK["Rank r (源/专家均可能)"]
        E1["P1 EV1-RESET/QUANT/ROUTE-BUCKET"]
        E2["P2 EV2-ROUTE-TX<br/>MTE rin/rRd"]
        E3["P3 AIV0 EV3-ROUTE-RX<br/>→ RouteSummary → EV3-SUMMARY"]
        E4["P3 PeerStart<br/>EV3-START-TX (MTE p0)"]
        E5["P4 Dispatch<br/>EV4-DISP-X/S-TX<br/>EV4-DISP-RDY-TX (SO)"]
        E6["P4/P3 Pack<br/>EV4-PACK-RDY<br/>SYM.rxX/rxS self"]
        E7["P5 EV5-DISP-RDY-RX<br/>Gather → EV5-GS-DONE"]
        E8["P6 GMM1+FIX+Act<br/>EV6-ACT-DONE (18)"]
        E9["P7 GMM2+FIX+Scatter<br/>EV7-SCATTER-DONE (20)"]
        E10["P8 Combine<br/>EV8-COMB-Y/RDY-TX<br/>EV8-P1-FIN-TX"]
        E11["P9 Reduce<br/>读 SYM.retY<br/>EV9-REDUCE-OUT → y"]
        E12["P10 Observe+Quiet<br/>EV10-P1-FIN-RX<br/>Epoch write"]

        E1 --> E2
        E2 --> E3
        E3 --> E8
        E3 --> E10
        E6 --> E5
        E6 --> E7
        E4 --> E5
        E5 --> E7
        E7 --> E8
        E8 --> E9
        E9 --> E10
        E10 --> E11
        E10 --> E12
        E11 --> E12
    end

    subgraph R_PEER["Peer rank p (同一套逻辑)"]
        PE7["P5 Gather Input<br/>等 dispRdy[r,cv]==epoch"]
        PE8["P6/P7 Compute"]
        PE9["P8 回传 Y + combRdy"]
        PE10["P10 ..."]
    end

    E5 -. "URMA RO X/S + SO dispRdy[r,cv]" .-> PE7
    E2 -. "MTE rin/rRd[r]" .-> PE7
    PE7 --> PE8 --> PE9
    PE9 -. "URMA RO Y + SO combRdy[p,cv]" .-> E11
    E10 -. "SO p1 finished" .-> PE10
```

### 5.2 关键“发送-接收”配对清单（按任务粒度）

| 发送任务 (A) | 发送内容 | 目标地址/信号 | 对应接收任务 (B) | B 的等待/读取 |
| --- | --- | --- | --- | --- |
| P2 `RouteExchange` (source r, worker w) | `{base u64, counts[L+1]}` MTE | peer w `SYM.rin[r]`，`SYM.rRd[r]=epoch` | P3 AIV0 `ReadRouteSource(w)` | `SYM.rRd[w]==epoch`，读 `SYM.rin[w]` |
| P3 `PublishPeerStart` (r) | 32B `{epoch,0,0,0}` MTE | peer `SYM.p0[r]` | P4 `TryDispatch` / P8 `TryCombine` (peer) | `SYM.p0[r] >= epoch` |
| P4 `TryDispatch` X | FP8 X rows | peer `SYM.rxX + remoteRow*H` | P6 GMM1 `Gmm1Addresses` 读 `SYM.rxX`（经 segmented gather） | 由 P5 `dispRdy==epoch` 门控 |
| P4 `TryDispatch` Scale | E8M0 scale rows | peer `SYM.rxS + remoteRow*stride` | P5 `GatherInputScale` 读 `SYM.rxS` | 由 P5 `dispRdy==epoch` / self `packReady` 门控 |
| P4 `TryDispatch` SO flag | `epoch` | peer `SYM.dispRdy[r][cv]` | P5 `AreGroupInputsReady` | `SYM.dispRdy[src][cv] == epoch` |
| P8 `TryRemote` Y | BF16 rows (≤128/批) | source `SYM.retY + (remoteRow+sent)*2H` | P9 Reduce 读 `SYM.retY + expandedRow*2H` | 先等 `SYM.combRdy[p][cv]==epoch` |
| P8 `TryRemote` SO flag | `epoch` | source `SYM.combRdy[p][cv]` | P9 Reduce dependency | `SYM.combRdy[p][cv] == epoch` |
| P8 `TrySelf` local | `epoch` | 本 rank `SYM.combRdy[rank][cv]` | P9 self route | 同 `== epoch`<br>数据由 P7 self scatter 写 `SYM.retY` |
| P8 `TryCombine` end | `epoch` | peer `SYM.p1[r]`（phase1 finished） | P10 `ObserveIncomingCompletion` | `SYM.p1[peer] >= epoch` |
| P3 AIC `SharedGmm1` | shared gate/up | `WS.sharedGmm1` + `WS.sharedGmm1Done` | AIV1 `SharedActivationState::TryOne`（低优先级） | `WS.sharedGmm1Done[tile]`<br>读 `WS.sharedGmm1` |
| P6/P7 AIC `GMM1/GMM2` | FIX 输出 tile（UB） | paired AIV1 FIX mailbox full/empty | AIV1 `ConsumeIssuedReorders` | `FIX full`<br>回 `FIX empty`<br>`WS.gmmIssued[core]` 预算 |
| P6 AIV1 Activation | FP8 activation + scale | `WS.act/actS` + `WS.actDone[g]++` | P7 AIC GMM2<br>P5 ring 复用 | `WS.actDone[g] >= 18`<br>旧 `actDone[g-64]` |
| P7 AIV1 Scatter | BF16 tile rows + `gmm2Done[g]++` | `WS.gmm2Out` / self `SYM.retY`<br>`WS.gmm2Done` | P8 `PairedReorderedPrefix`<br>P6 ring 复用 | `WS.gmm2Done[g] >= 20`（每 span） |
| P8 CQE slot free | CV+1 | `WS.gmm2SlotFree[peerOrd][slot]` | P7 AIC `WaitGmm2RingSlots` | `>= cv-16+1`（仅 Direct ring） |
| P8 AIC SharedGmm2 | BF16 shared out + 计数 | `WS.sharedOut`<br>`WS.sharedRoutedOut[g]++` | P9 Reduce（FuseShared） | `WS.sharedRoutedOut[g] >= 20`<br>读 `sharedOut` |

---

## 6. 用该模型做工程化开发/验证的建议

1. **先定义静态 Wire 表，再写 kernel/Plan**：
   - 每个事件必须能填满：`event_id / producer(actor,phase) / address(base, stride, slot) / value_domain(epoch|counter|bit) / compare(eq|ge) / consumer(actor,phase) / ack_or_credit`；
   - 像本报告 §5 的表可直接作为单测生成的“连接性矩阵”，避免硬编码 offset 漏配或两个 actor 读同一写者冲突。
2. **把模块边界做成可替换 stub**：
   - 计算模块 `Gmm1/Activation/Gmm2/Reduce/Shared*` 只需满足端口契约（读哪些 GM、写哪些 GM、发哪些事件）；可在 CPU/仿真上用 stub 验证通信协议与事件闭环；
   - 通信模块（`Dispatch/Combine/RouteExchange`）也可单独用 mock peer 验证 event 顺序（尤其 `RO PUT → SO publish`、`wait == epoch`、`quiet` 语义）。
3. **把 phase/actor 编译成事件调度器（Verilog-like 模拟器）**：
   - 每个 module 记录 `preconditions` 与 `effects`；事件变量是 `(region, index, generation)` 的偏序；可检查：
     - 所有 `wait` 是否都有可达的 `emit`（无死锁）；
     - 是否存在在 `EV1-RESET` 前写 `dispRdy` 的路径；
     - ring credit 是否可能被提前消费/泄漏；
     - self 路径是否被误画成网络依赖；
     - 下一轮 `routeInbox`/`retY` 复用前是否所有 peer 已 finished。
4. **显式标注 transport 属性，避免“画成一条线但语义不同”**：
   - `URMA RO`、`URMA SO`、`MTE PublishDone`、`FIX full/empty`、`L1 B slot`、`local atomic` 不能混为同一种 arrow；
   - 任何 payload wire 都需要配套的 acquire/consume 或 cache-bypass 读语义；否则事件对了但数据可见性错。
5. **Triton 迁移建议**：按 Phase/事件表逐条映射到 `dl.wait`/`dl.notify`/`sh.putmem_nbi_lowlevel`/`sh.quiet_lowlevel`，保留事件名和 epoch/counter 语义；对 AscendC Direct WQE 能力（批量多 CV 发布、CQE ring credit）在 Triton 侧如果缺失，先用标准 UDMA + linear buffer（关闭 gmm2 ring）跑通事件图，再优化 WQE/ring。

---

## 7. 附：S=0 `ProcessRouted` 与 P1/P3/P8/P10 的差异

| 项 | S=1 `ProcessShared`（DSV4.1） | S=0 `ProcessRouted` |
| --- | --- | --- |
| P1/P3 Shared 阶段 | AIC 跑 SharedGmm1<br>AIV1 低优先级 SharedActivation<br>P8 SharedGmm2<br>P9 Reduce 融合 SharedAdd | 无 SharedGmm1/Activation/Gmm2/SharedAdd<br>无 shared 相关 flags/workspace（`shared*` 不分配） |
| P1/P3 启动 | AIV1 helpers Pack round0<br>peer owners PublishStart<br>**无 startup 全核 join**（ProcessShared 直接进入 loop） | 所有 AIV 参与启动 Pack round0，然后 `TraceLocalSync(0)` 本地 `SyncAll` 后才三引擎分流（ProcessRouted） |
| 解耦 route prep | 输入 dtype 与 shared 权重匹配时 `PrepareDeviceRoutesAivOnly`（AIV-only sync1/sync2） | 恒走 `PrepareDeviceRoutes`（`SyncAll#1/#2`）<br>无 decoupled 分支 |
| P9 Reduce 参与者 | 所有 56 AIV（AIV0 28 + AIV1 28） | `ReduceWorkerIndex` 排除通信 AIV1（`EP-1`），仅 AIV0 + 非通信 AIV1 参与 Reduce |
| P9/P10 完成顺序 | 全 AIV Reduce 后，peer owner 再 wait `ObserveIncomingCompletion` + Quiet | peer owner 在 `RunCooperativeAiv1` 末尾 `FinishRouted`/`FinishCombinePeer`（观察并等待 finished）后再由非通信 AIV 做 Reduce<br>peer owner 最后 Quiet |
| epoch/收尾 | P10 相同：`ObserveIncomingCompletion`、Quiet、双本地 join、epoch 写回 | 同左（共同框架） |

---

## 8. 源文件与函数索引

- P0/P10 epoch 与入口：`mega_moe_urma_entry.hpp`、`mega_moe_urma.hpp::ProcessShared/ProcessRouted`、`MegaMoeUrmaPrologue`
- P1：`stage/mega_moe_route_prepare.hpp`（`ResetInvocationFlags`, `ResetFlagRegion`, `RouteOwnedExperts`, `PrepareDeviceRoutesAivOnly`）
- P2：`stage/mega_moe_route_prepare.hpp`（`RouteExpertPrefix`, `RouteExchange`, `RouteLocalConfig`）
- P3：`stage/mega_moe_route_prepare.hpp`（`RunAiv0RouteSummary`, `ReadRouteSource`, `BuildOwnedRouteExperts`, `FinishParallelRouteSummary`）；`mega_moe_urma.hpp::PublishPeerStart`；`stage/mega_moe_shared_expert.hpp::RunSharedGmm`、`SharedOutputBackend`
- P4：`stage/mega_moe_dispatch_combine.hpp::CooperativePeer::TryDispatch`；`stage/mega_moe_pack.hpp::PackOneRound/PackBatch/PackPipeline`
- P5：`stage/mega_moe_gmm.hpp::AreGroupInputsReady/GatherInputScale`；`common/mega_moe_route_views.hpp`
- P6/P7：`stage/mega_moe_gmm.hpp::RunCubeAndPrologue/RunComputeFragment/RunReadyActivationTile`；`stage/mega_moe_reorder.hpp::ReorderGmm2TileAsync`；`common/mega_moe_completion.hpp::RoutedFixChannel/RoutedCompletionConsumer`；`catlass_gmm/block_prologue_a8w4.hpp`
- P8：`stage/mega_moe_dispatch_combine.hpp::CooperativePeer::TryCombine/TrySelf/PollSlotCompletions`；`stage/mega_moe_shared_expert.hpp::SharedActivationState/SharedMxGmm`；`common/mega_moe_transport.hpp::Put/PublishOrdered/DirectUrmaLane/PublishDone`
- P9：`stage/mega_moe_reduce.hpp::ReduceGeneric/ReduceColumns/PrepareReduceMetadata/WaitPackInverseReady`；`stage/mega_moe_shared_expert.hpp::SharedAdd`（示意，URMA 融合进 Reduce）
- P10：`common/mega_moe_transport.hpp::ObserveIncomingCompletion/DirectUrmaQuiet`；`mega_moe_urma.hpp` 尾部 join/epoch 写回
- 静态布局：`plan_urma.cpp::UrmaLayout/BuildUrmaWorkspaceLayout`；`common/mega_moe_route_plan.hpp`；`mega_moe_urma_tiling.hpp`
