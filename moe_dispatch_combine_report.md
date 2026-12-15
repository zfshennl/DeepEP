# DeepEP（昇腾版）MoE Dispatch / Combine 算子调研报告

> 调研对象：本仓库 `/home/shenzhaofeng/DeepEP`（DeepSeek DeepEP 的 Ascend NPU 移植与重构版）
> 结论先行：**本仓存在完整的 MoE dispatch 与 combine 算子**，并且它们是整个仓库的核心。

---

## 1. 结论：算子是否存在

| 算子 | 是否存在 | Python 入口 | 设备实现（Ascend C） |
| --- | --- | --- | --- |
| V2 高吞吐 Dispatch（Prefill） | ✅ | `deep_ep/backends/mesh_clos/elastic.py::ElasticBuffer.dispatch()`（L734） | `csrc/kernels/dispatch/dispatch.cpp` |
| V2 高吞吐 Combine（Prefill） | ✅ | 同文件 `ElasticBuffer.combine()`（L1124） | `csrc/kernels/combine/combine.cpp` |
| V2 低时延 Dispatch（Decode） | ✅ | 同文件 `_dispatch_low_latency()`（L483） | DeepJIT 从 `deep_ep/include/deep_ep/impls/ep/dispatch*.hpp` 编译 |
| V2 低时延 Combine（Decode） | ✅ | 同文件 `_combine_low_latency()`（L626） | `csrc/kernels/combine/low_latency.cpp` + `low_latency/combine_server_dedup_kernel.h` |
| Notify 元数据算子（前置） | ✅ | `_notify()` | `csrc/kernels/notify/notify.cpp` |
| UBX RDMA V2 Combine | ✅ | `deep_ep/backends/ubx/elastic.py::combine()` | `csrc/ubx`（独立设备库） |
| V1 `Buffer.dispatch/combine`（Mesh+Clos） | ⚠️ 仅声明 | `deep_ep/backends/mesh_clos/buffer.py`（L131/L158） | 未实现（`_unavailable`），Clos/Global-Clos 路径有实现 |
| MegaMoE 融合前向（实验性） | ✅ | `deep_ep_experimental.megamoe.fp8_fp4_mega_moe()` | `experiments/megamoe` |

统一入口 `deep_ep.ElasticBuffer`（`README.md`：*"Prefill 与 Decode 共用 `deep_ep.ElasticBuffer` 接口，通过 `dispatch()` 和 `combine()` 完成 token 分发与结果归并"*）。Host 侧校验与启动在 `csrc/ops/dispatch.cpp`、`csrc/ops/combine.cpp`、`csrc/ops/notify.cpp`。

---

## 2. 数学公式

### 2.1 符号约定（与 `docs/elastic.md` 一致）

| 符号 | 含义 |
| --- | --- |
| $P$ | EP rank 数（world size） |
| $T$ | 每 rank 实际 token 数（文档亦记 $B$） |
| $M$ | 每 rank token 容量上限 `num_max_tokens_per_rank` |
| $H$ | hidden 维度 |
| $K$ | top-k |
| $E$ | 全局专家数，本地专家数 $E_l = E/P$ |
| $R$ | 本 rank 实际接收（展开）行数 |
| $x^{(s)}_{t} \in \mathbb{R}^H$ | 源 rank $s$ 上 token $t$ 的隐层向量 |
| $e_{t,k} = \text{topk\_idx}[t,k]$ | 路由专家 ID；$-1$（或 $\ge E$）为无效槽 |
| $g_{t,k} = \text{topk\_weights}[t,k]$ | 路由（gate）权重 |

### 2.2 MoE 层完整公式

Dispatch/Combine 共同实现的 MoE 前向为：

$$
y_{t} \;=\; \sum_{k=1}^{K}\; g_{t,k}\cdot \mathrm{FFN}_{e_{t,k}}\!\big(x_{t}\big)\;(+\;\text{shared expert})
$$

两个算子的分工：**Dispatch 把 $x_t$ 复制 $K$ 份并按专家归属发送到对应 rank；专家计算后 Combine 把结果归并回源 rank**。

### 2.3 Dispatch 公式（expanded 布局）

对源 rank $s$ 上 token $t$ 的每个**有效**槽 $k$（$e_{t,k} \ge 0$），生成一条路由，目标 rank：

$$
d(t,k) \;=\; \left\lfloor \frac{e_{t,k}}{E_l} \right\rfloor \;=\; \left\lfloor \frac{e_{t,k}\cdot P}{E} \right\rfloor
$$

接收侧（目标 rank $d$）得到按 $(\text{expert},\ \text{source},\ \text{token},\ \text{slot})$ 字典序分组的展开行：

$$
\text{recv\_x}^{(d)}_{r} \;=\; x^{(\pi_1(r))}_{\pi_2(r)}, \qquad
\text{recv\_w}^{(d)}_{r} \;=\; g^{(\pi_1(r))}_{\pi_2(r),\,\pi_3(r)}
$$

其中 $\pi(r)=(\text{源 rank},\text{token},\text{slot})$ 是行 $r$ 的来源映射。接收行数与各专家行数：

$$
R_d \;=\; \sum_{s=0}^{P-1}\sum_{t=0}^{T-1}\sum_{k=0}^{K-1} \mathbb{1}\!\left[\,0 \le e^{(s)}_{t,k} < E\,\wedge\, d(t,k)=d\,\right],
\qquad
\text{recv\_counts}[j] \;=\; \sum_{(\cdot)} \mathbb{1}\!\left[e_{t,k} \bmod E_l = j\right]
$$

要点（`tests/utils/reference.py::dispatch`、`docs/elastic.md`）：

- 无效专家 ID 不产生行；**重复专家槽位分别保留**（不去重，重复专家也独立计数）；
- FP8 输入为 $(\text{payload}[T,H]\ \text{E4M3FN},\ \text{scales}[T,\lceil H/128\rceil]\ \text{FP32})$，dispatch 按位搬运 scales，不做量化/反量化；
- dispatch **不对 hidden 乘 gate 权重**，weights 单独搬运；
- LL 路径容量行数 $C = P\cdot M\cdot \min(K, E/P)$，精确 $R$ 由 EP group `all_reduce` 计数获得。

### 2.4 Combine 公式

**HT（高吞吐）——纯归约，不乘权**（权重由模型在专家计算时应用一次）：

$$
\text{out}^{(s)}_{t,h} \;=\; \text{BF16}\!\left(\;\text{FP32}\!\sum_{r:\,(\pi_1(r),\pi_2(r))=(s,t)} \text{expert\_out}^{(\pi_1(r))}_{r,h}\;\right)
$$

两级归约（先 server 内、再源端，均为 FP32 累加）：

$$
\text{partial}^{(v)}_{t,h} = \text{BF16}\!\Big(\textstyle\sum_{r \in \text{server}(v)} \text{FP32}(\text{expert\_out}_{r,h})\Big)
\quad\Longrightarrow\quad
\text{out}_{t,h} = \text{BF16}\!\Big(\textstyle\sum_{v \in \text{servers}} \text{FP32}(\text{partial}^{(v)}_{t,h})\Big)
$$

**LL（低时延）——combine 内部应用 gate 权重**（dispatch 保存权重，专家输出不得预先乘权）：

$$
\text{out}_{t,h} \;=\; \text{BF16/FP16}\!\left(\;\sum_{k:\,e_{t,k}\ \text{valid}} g_{t,k}\cdot \text{FP32}\big(\text{expert\_out}_{\rho(t,k),h}\big)\right)
$$

$\rho(t,k)$ 为展开行映射。设备实现（`combine_server_dedup_source_aggregate.h` L196–L232）：`Muls(sum, cast, weight)` + `Add(sum, sum, product)`，最后 `CAST_RINT` 舍出。

**权重回传通道（反向训练用）**：combine 可选输入 `topk_weights [R]`，经独立通道回传为源 rank 的 $\text{out\_w} \in \mathbb{R}^{T\times K}$，无效槽填 0，行 ID 编码为：

$$
\text{id}(r) \;=\; (\pi_1(r)\cdot T + \pi_2(r))\cdot K + \pi_3(r)
$$

---

## 3. Dispatch 算子逻辑（伪代码）

### 3.1 数学语义（CPU oracle，`tests/utils/reference.py`）

```python
def dispatch(x, topk_idx, topk_weights, num_experts, world_size, expanded=True):
    # x: [P, T, H];  topk_idx: [P, T, K];  topk_weights: [P, T, K]
    local = num_experts // world_size
    for dst in range(world_size):
        rows = []
        for src in range(world_size):
            for t in range(T):
                for k, e in enumerate(topk_idx[src, t]):        # 槽位顺序
                    if e < 0 or e >= num_experts:               # 无效槽：跳过
                        continue
                    if e // local == dst:                        # 归属判断
                        rows.append(Row(                          # 一行 = 一份拷贝
                            expert   = e,
                            source   = src, token = t, slot = k,
                            x        = x[src, t],                 # 整行复制，不乘权
                            weight   = topk_weights[src, t, k],
                        ))
        rows.sort(key=lambda r: (r.expert, r.source, r.token, r.slot))  # 展开布局
        recv_x[dst], recv_w[dst] = stack(rows)                    # [R_d, H], [R_d]
    return recv_x, recv_w, handle
```

### 3.2 HT 设备流水线（`csrc/ops/dispatch.cpp` + `csrc/kernels/dispatch/dispatch.cpp`）

```text
dispatch(x, topk_idx, topk_weights)                       # Host: csrc/ops/dispatch.cpp
  ├─ 校验 shape/dtype/device（EP2..512, H≤7168 对齐, T≤16384, K≤16, E≤1024）
  ├─ dispatch_layout(): 计算 SHMEM 工作区偏移、address_stride（2 的幂编码）
  └─ 启动 dispatch_kernel（64 AIV，core_ratio 0:1）        # kernels/dispatch/dispatch.cpp
       ├─ core 16..16+W: InitializeTokenScatterPeerSignals  # peer 信号/代次握手
       ├─ PublishPeerAddresses(): 发布本 rank 输出 VA 到 peer_book
       ├─ core 0..6:  DispatchDeepepLocalPeer               # 本 server 内 7 个 peer，MTE 直搬
       ├─ core 7 (W>8): RunClosRelayAssist                  # 跨 server 转发辅助
       ├─ core 8..:    DispatchClosSplitQp                  # 双 QP（3:1 划分）URMA 发送
       ├─ core 8..:    DispatchDeepepLocalCopy              # 本 rank 行展开（dst==self）
       ├─ core ≥32:    DispatchAuxPipeline (weights)        # 权重独立搬运 → output_weights
       ├─ core ≥32:    PeerScales (仅 FP8)                  # scales 独立搬运
       ├─ ForwardPeer(): 按 forward_list/forward_counts 发送行
       ├─ DrainDispatchStores + WaitDispatchIncoming         # 等待所有入站完成
       └─ 无全局 barrier kernel：事件在流上释放消费者
返回 (recv_x [R,H], recv_scales, recv_w [R], EPHandle, event)
```

关键实现细节：`dst` 用 int64 编码 `flat // rows * address_stride + flat % rows`（负值取反作哨兵，`elastic.py` L1027–L1033）；payload 直接写对端框架 GM VA（URMA 目的地址，非远程 MTE 映射）；Server 级去重由 Notify 生成的 `_peer_plan` 路由表驱动，`dedup_group_size=8`（8 rank = 1 逻辑 server；rank 去重时为 1）。

### 3.3 LL Dispatch（Decode，DeepJIT `deep_ep/include/deep_ep/impls/ep/dispatch*.hpp`）

```text
容量 M 决定路径：M ≤ 32 → 不去重；32 < M ≤ 256 → server 去重
不去重: 按原始展平路由分核发送
去重:   同一 token 发往同一 server 的多个槽位只传一份 payload
        行分三类（compiled.hpp:65）：
          Direct=1    不在去重组内，逐槽直发
          FirstHop=2  去重组的 owner 行，携带唯一一份 x_t；
                      relay_read_index 记录成员表 (expert, q, gate 权重)×N
          Terminal=3  去重组的非 owner 行，从转发数据读 x_t
        发送顺序：
        1) 先按原 Token 分类顺序发 FIRST_HOP 包（到目标 server）
        2) 再发缓存的 DIRECT 包（含目标 rank/inbox 基址，tag 匹配才暴露）
        3) EP128+: 复用 Combine 半区交替映射，各半区从本 server 下一相对位置起轮转
        4) 第一跳、DIRECT、server 切换共用连续 packet/lane 序号
        源端同步写两张表供 combine 使用：
          source_mask[t]     直接槽逐位 + 每个去重组仅 owner 位
          source_weights[t]  owner 槽改写为 1.0f（0x3F800000），直接槽 = g_k
返回: [C,H] 容量缓冲（C = P*M*min(K,E/P)）或精确 [R,H]（EP group all_reduce 计数）
      FP8: payload + scales 元组；smooth INT8: int8 payload + 每 row 一个 FP32 scale
```

---

## 4. Combine 算子逻辑（伪代码）

### 4.1 数学语义（CPU oracle，`tests/utils/reference.py::combine`）

```python
def combine(expert_out, handle, topk_weights=None):
    # expert_out: 每 rank [R_d, H]，行序与 dispatch 输出一致
    out  = zeros(P, T, H)
    outw = zeros(P, T, K) if topk_weights is not None else None
    for rows, payloads in zip(handle.layout.ranks, expert_out):   # 逐接收行
        for row, payload in zip(rows, payloads):
            # HT 语义：payload.x 不乘权（权重已由模型应用），纯累加
            out[row.source, row.token, :] += payload.x            # FP32 语义累加
            if topk_weights is not None:
                outw[row.source, row.token, row.slot] += payload.weights[row.slot]
    return out, outw      # out: [T, H] BF16;  outw: [T, K] FP32（无效槽 0）
```

### 4.2 HT 设备流水线（`csrc/kernels/combine/combine.cpp` L2221 起）

```text
combine(x [R,H], handle)                                  # Host: csrc/ops/combine.cpp
  ├─ 校验 handle（本 buffer、expanded、BF16、行序/行数一致）
  ├─ combine_layout(): 工作区四数据区 gather_input / server_partial /
  │                    returned_partial / output + 权重回传区
  └─ combine_kernel（角色分核）
       ├─ local_sender (8 核):  本 server 内 8 rank 的 expert 行搬运（MESH/MTE）
       ├─ cross_sender (跨 server): 每 peer 独占 QP 对，URMA put
       │     发送前先在 server 内归约：
       │       acc = FP32(expert_out[first_row])               # 首贡献
       │       for row in 同 token 的其余贡献:
       │           acc += FP32(expert_out[row])                # AddBf16: BF16→FP32 累加
       │       partial = BF16(acc)        # CAST_RINT，双槽乒乓写出
       │       put partial → 目标 server（按 chunk_ranges/chunk_masks 分块）
       ├─ gateway/reduce 核:  等待 reduce_done，源端聚齐
       │       out = BF32(FP32 累加 Σ_v partial_v)             # 源端 FP32 归并
       ├─ 权重通道（可选）: topk_weights[r] → weight_return_meta 编码
       │       id = (src_rank*T + token)*K + slot → 源端散回 [T,K]，无效槽填 0
       └─ 三个 SO 窗口轮转（T=4096、chunk=256 → 8/4/4 逻辑 chunk）
返回 (out [T,H] BF16, out_weights [T,K] FP32 or None, event)
```

### 4.3 LL Combine（`combine_server_dedup_kernel.h`，64 核）

```text
combine(x [R,H] BF16/FP16, handle)          # 权重取自 handle，输入不得预乘权
  ├─ 使能去重时: CopyLocalPendingTokens()
  │     Terminal(type=3) 行: expert 输出 staging 到本 rank 的 stage 区
  │     （server 内共享对称内存，供 M4 聚合读取）
  ├─ 发送核 (<56): ReturnDirectTokens()
  │     Direct(type=1) 行: expert 输出直接回源，落位 result[t·K + k]
  ├─ 接收核 (≥56): NotifyServerCard()       # server 间通知
  │                WaitServerReady()
  │                M4 ReturnPartialTokens()  # FirstHop(type=2) 行聚合
  │                    A_v = Σ成员 w·FP32(staged_out)   # w 来自 relay_read_index
  │                    发 1 个 packet 回源，落位 result[t·K + owner]
  │                M5 AggregateSourceTokens():  # 源端聚合（FP32）
  │                    for k in source_mask[t] 的置位槽:
  │                        cast = FP32(result[t·K + k])
  │                        w    = source_weights[t][k]   # owner 槽=1.0f，直接槽=g_k
  │                        sum  = sum + w * cast          # Muls + Add
  │                    out[t,:] = BF16/FP16(sum)          # CAST_RINT
  │                DrainSharedOutputs()
  └─ 非去重: AggregateSourceTokensM6()（所有 K 槽逐一乘 g_k）
返回 (out [B,H], None, event)
```

> 去重路径的权重分摊：组内成员权重在 **M4（目标 server 中继侧）** 应用，owner 槽在源端 `source_weights` 中为 **1.0f**，因此全局每个 gate 权重恰好乘一次（见 5.3.4 图）。

---

## 5. Mermaid 逻辑图

### 5.1 MoE 前向总流程（Dispatch → 专家计算 → Combine）

```mermaid
flowchart LR
    subgraph SRC["源 rank s（token 属主）"]
        X["x [T,H]<br/>topk_idx [T,K]<br/>topk_weights [T,K]"]
    end
    subgraph DST["目标 rank d（专家属主）"]
        RX["recv_x [R,H]<br/>recv_weights [R]"]
        EX["专家计算<br/>expert_out[r] = FFN_e(recv_x[r])"]
    end
    OUT["out [T,H]"]

    X -->|"Dispatch：x_t 复制 K 份<br/>d = ⌊e·P/E⌋，按 (expert,source,token,slot) 排序"| RX
    RX --> EX
    EX -->|"Combine：HT 纯求和（模型先乘权）<br/>LL 由 combine 乘权 Σ g·expert_out"| OUT
```

### 5.2 Dispatch 逻辑图

#### 5.2.1 Token 级数据流示例（`tests/utils/cases.py` 的 `tiny` 用例）

P=2、E=4（每 rank 本地 2 个专家）、K=2、H=1。rank 0 拥有 e0/e1，rank 1 拥有 e2/e3，目标 rank $d=\lfloor e/E_l\rfloor$：

```mermaid
flowchart TB
    subgraph SRC["输入：源 rank 各自持有 token"]
        direction LR
        S0["源 rank 0<br/>t0: x=2, 路由 (e0, e1), 权重 (0.25, 0.5)<br/>t1: x=3, 路由 (e2, -1), 权重 (0.75, 9.0)"]
        S1["源 rank 1<br/>t0: x=5, 路由 (e1, e1), 权重 (0.125, 0.625)"]
    end

    S0 -->|"t0·k0: e0 → rank0（x=2, w=0.25）"| D1
    S0 -->|"t0·k1: e1 → rank0（x=2, w=0.5）"| D2
    S0 -->|"t1·k0: e2 → rank1（x=3, w=0.75）"| E1
    S0 -->|"t1·k1: e=-1 无效槽"| DROP["∅ 丢弃（不产生行）"]
    S1 -->|"t0·k0: e1 → rank0（x=5, w=0.125）"| D3
    S1 -->|"t0·k1: e1 → rank0，重复专家槽保留（x=5, w=0.625）"| D4

    subgraph DST0["接收 rank 0（本地专家 e0/e1）：R=4，counts=(1,3)"]
        direction TB
        D1["行1 (e0, src0, t0, k0)：x=2, w=0.25"]
        D2["行2 (e1, src0, t0, k1)：x=2, w=0.5"]
        D3["行3 (e1, src1, t0, k0)：x=5, w=0.125"]
        D4["行4 (e1, src1, t0, k1)：x=5, w=0.625"]
    end
    subgraph DST1["接收 rank 1（本地专家 e2/e3）：R=1，counts=(1,0)"]
        E1["行1 (e2, src0, t1, k0)：x=3, w=0.75"]
    end
```

上图对应 `tests/test_reference.py` 的手算锚点：接收行按 **(expert, source, token, slot) 字典序**分组展开；dispatch 不乘权、不去重（HT）、无效槽跳过、重复槽独立成行。

#### 5.2.2 dispatch_kernel 核角色分工（HT，64 AIV）

```mermaid
flowchart TB
    START["Host（csrc/ops/dispatch.cpp）：校验 shape/dtype/device<br/>dispatch_layout 计算 SHMEM 偏移与 address_stride"]
    PS["PublishPeerAddresses：本 rank 输出 VA 写入 peer_book<br/>payload 直接写对端框架显存（URMA 地址，非远程 MTE）"]
    subgraph K64["dispatch_kernel：64 AIV，事件驱动，无全局 barrier"]
        direction LR
        subgraph MAIN["core 0–31：hidden payload 主通道"]
            C06["core 0–6：本 server 内 7 个 peer<br/>DispatchDeepepLocalPeer（MTE 直搬）+ ForwardPeer"]
            C7["core 7（world 大于 8）：<br/>RunClosRelayAssist<br/>跨 server 转发辅助"]
            C823["core 8–23（world 大于 8）：<br/>DispatchClosSplitQp<br/>QP0/QP1 双 QP（3:1）URMA 发送"]
            C2431["core 24–31（EP8 时为 7–31）：<br/>DispatchDeepepLocalCopy<br/>本 rank 行展开 + ForwardPeer"]
        end
        subgraph AUX["core 32–63：辅助流水线（与主通道并行）"]
            WA["DispatchAuxPipeline：<br/>topk_weights 独立搬运<br/>→ output_weights [R]"]
            SA["PeerScales（仅 FP8）：<br/>scales [R, H/128] 独立搬运"]
        end
    end
    FIN["DrainDispatchStores + WaitDispatchIncoming：<br/>本地收尾并等待全部入站完成，事件才释放消费者"]
    START --> PS --> K64 --> FIN
```

#### 5.2.3 Server 级去重：token 只跨 server 传一次（LL 去重路径 / HT Notify 计划）

token 类型（`deep_ep/include/deep_ep/common/compiled.hpp:65`）：`Direct=1`（不去重，逐槽直发）、`FirstHop=2`（去重组 owner 行，携带唯一一份 payload）、`Terminal=3`（去重组非 owner 行，读转发数据）。HT Notify 计划中同类标记为 `7=valid|direct|primary`、`9=valid|relay`。

```mermaid
flowchart TB
    subgraph SA["源 server A（8 rank）"]
        RS["源 rank s 的 token t：<br/>k1 → 专家 e_a（server B 的 r2）<br/>k2 → 专家 e_b（server B 的 r3）"]
    end
    subgraph SB["目标 server B（8 rank）"]
        RL["中继 rank r1：FirstHop 行（type=2）<br/>· 收到唯一一份 x_t<br/>· relay_read_index 记录成员表<br/>　(expert, q, gate 权重) × N"]
        R2["rank r2：Terminal 行（type=3）<br/>读转发数据 x_t → 计算 FFN_e_a"]
        R3["rank r3：Terminal 行（type=3）<br/>读转发数据 x_t → 计算 FFN_e_b"]
    end

    RS -->|"FIRST_HOP：x_t 跨 server 只传 1 次<br/>（不去重则 k1、k2 各传一次）"| RL
    RL -->|"server 内分发 / gateway 转发"| R2
    RL --> R3
```

### 5.3 Combine 逻辑图

#### 5.3.1 Token 级归并示例（接 5.2.1 的 `tiny` 用例）

专家输出沿用测试的合成函数 $\mathrm{FFN}_e(x)=x\cdot(e{+}1)$（实际模型中 HT 输入行为 $g_k\cdot \mathrm{FFN}_{e_k}(x_t)$，模型已乘一次权）：

```mermaid
flowchart TB
    subgraph IN0["rank 0 的专家输出（行序 = dispatch 接收序）"]
        A1["行1 (e0, s0, t0)：FFN_e0(2) = 2"]
        A2["行2 (e1, s0, t0)：FFN_e1(2) = 4"]
        A3["行3 (e1, s1, t0)：FFN_e1(5) = 10"]
        A4["行4 (e1, s1, t0)：FFN_e1(5) = 10"]
    end
    subgraph IN1["rank 1 的专家输出"]
        B1["行1 (e2, s0, t1)：FFN_e2(3) = 9"]
    end
    subgraph OUT["源端输出（HT：纯求和，不乘权）"]
        O1["rank0 t0：out = 2 + 4 = 6"]
        O2["rank0 t1：out = 9"]
        O3["rank1 t0：out = 10 + 10 = 20"]
    end

    A1 -->|"同 (src=0, t=0) 累加"| O1
    A2 --> O1
    B1 -->|"同 (src=0, t=1) 累加"| O2
    A3 -->|"同 (src=1, t=0) 累加"| O3
    A4 --> O3
```

数值即 `tests/test_reference.py::test_hand_calculated_combine_keeps_value_channel_separate` 的手算期望 `(((6,), (9,)), ((20,),))`。

#### 5.3.2 HT 两级 FP32 归约（跨 server）

token t（源 rank s，server A）4 个有效槽分布在 3 个 server 的场景：

```mermaid
flowchart TB
    TOK["源 rank s（server A）token t 的 4 个有效槽<br/>（HT 输入行已由模型乘权：g·FFN_e(x)）"]
    G1["server A 内贡献：r1 行 g1·FFN₁，r2 行 g2·FFN₂"]
    G2["server B 内贡献：r3 行 g3·FFN₃"]
    G3["server C 内贡献：r4 行 g4·FFN₄"]
    P1["server A gateway：<br/>partial_A = BF16(FP32(g1·FFN₁) + FP32(g2·FFN₂))"]
    P2["server B gateway：<br/>partial_B = BF16(FP32(g3·FFN₃))"]
    P3["server C gateway：<br/>partial_C = BF16(FP32(g4·FFN₄))"]
    FIN["源 rank s 源端归约：<br/>out[t] = BF16(FP32(partial_A) + FP32(partial_B) + FP32(partial_C))"]

    TOK --> G1
    TOK --> G2
    TOK --> G3
    G1 --> P1
    G2 -->|"本 server 内 8 rank 行先 MTE 汇聚到 gateway"| P2
    G3 --> P3
    P1 -->|"源 server 直读（MTE）"| FIN
    P2 -->|"URMA put（按 chunk_ranges 分块）"| FIN
    P3 -->|"URMA put"| FIN
```

#### 5.3.3 combine_kernel 核角色分工（HT）

```mermaid
flowchart TB
    subgraph KC["combine_kernel：角色分核（core 0–63）"]
        direction LR
        LS["core 0–7：local_sender<br/>本 server 8 rank 的 expert 行搬运<br/>（MESH/MTE 汇聚到 gateway 的 gather_input 区）"]
        CS["core 8…8+N：cross_sender<br/>（N = num_cross_put_cores，EP≤8 时为 0）<br/>每 peer 独占 QP 对；发送前先做 server 内归约<br/>BF16 partial 经 3 个 SO 窗口轮转 URMA put"]
        RC["归约核（reduce_core_begin…63）：<br/>AddBf16 将 BF16 贡献行转 FP32 累加<br/>双输出槽乒乓写 server_partial<br/>发布 reduce_done → 源端 FP32 归并 → out"]
        WC["权重回传通道（可选）：<br/>weight_return_meta 编码 id=(src·T+t)·K+k<br/>源端散回 FP32 [T,K]，无效槽 = 0"]
    end
    OUT["返回 (out [T,H] BF16, out_w [T,K] FP32 或 None, event)"]
    KC --> OUT
```

#### 5.3.4 LL 去重路径的权重分摊（每个 gate 权重恰好乘一次）

```mermaid
flowchart TB
    subgraph SB["目标 server B（combine M4：FirstHop 行聚合）"]
        ST["Terminal 行所在 rank：<br/>expert 输出 staging 到本 rank 的 stage 区<br/>（server 内共享对称内存，CopyLocalPendingTokens）"]
        M4["M4 ServerDedupPartial（接收核，按半区轮转扫描 server）：<br/>A_v = FP32 累加 Σ成员 w·staged_expert_out<br/>（w 来自 dispatch 写入 relay_read_index 的 gate 权重）"]
        SND["发送 1 个 packet 到源 rank 的 result 区<br/>落位 (t·K + owner_slot)，flags 置 1"]
        ST --> M4 --> SND
    end
    subgraph SA["源 server A（combine M5：源端聚合）"]
        DR["Direct 行：直接回源，落位 (t·K + k)"]
        M5["M5 AggregateSourceTokens：<br/>source_mask[t]：直接槽逐位 + 每个去重组仅 owner 位<br/>source_weights[t]：owner 槽 = 1.0f，直接槽 = g_k<br/>out_t = Σ_mask FP32(w · result[t,k]) → BF16/FP16"]
    end
    DR --> M5
    SND -->|"跨 server 只传 1 次"| M5
    M5 --> OUT2["out [B,H]：<br/>= Σ_direct g_k·FFN + Σ_group A_v<br/>（每个 gate 权重全局恰好乘一次）"]
```

关键证据：`dispatch_ep16.hpp:314-318` 中 `kEp16UnitWeightBits = 0x3F800000`（即 1.0f），去重组的 owner 槽在 `source_weights` 中被改写为 1.0，其余槽保留原始 gate 权重；M4 在中继侧用 `relay_read_index` 中的成员权重完成组内加权求和——两侧合计恰好一次乘权。

### 5.4 V2 接口路径选择（`ElasticBuffer.dispatch/combine`）

```mermaid
flowchart TD
    D["dispatch(x, topk_idx, topk_weights, num_experts, M)"] --> FRESH{"fresh 且<br/>0 < B ≤ M ≤ 256<br/>且选项满足 LL？"}
    FRESH -->|"是（EP16 RoCE 上限 512）"| LL["低时延路径 LL<br/>要求工作区恰 8 GiB<br/>P=16/32/64/128/256"]
    FRESH -->|"否"| HT["高吞吐路径 HT<br/>EP2..512，URMA+Notify"]
    LL --> LLM{"M ≤ 32？"}
    LLM -->|"是"| LLRAW["不去重：按展平路由分核"]
    LLM -->|"否 (M≤256)"| LLDEDUP["server 去重：FIRST_HOP + DIRECT"]
    HT --> NOTIFY["Notify 元数据交换"]
    NOTIFY --> PAYLOAD["Dispatch payload kernel"]
    C["combine(x, handle)"] --> HLL{"handle.is_low_latency？"}
    HLL -->|"是"| CLC["LL combine（内部乘权）"]
    HLL -->|"否"| CHT["HT combine（两级归约）"]

    subgraph KERNELS["设备算子（libdeepep_kernels.so）"]
        NOTIFY
        PAYLOAD
        CHT
        CLC
    end
```

### 5.5 全链路时序（Notify → Dispatch → Combine，HT）

```mermaid
sequenceDiagram
    participant R as 源 rank s
    participant N as Notify kernel
    participant D as Dispatch kernel
    participant P as 目标 rank d（peer）
    participant E as 专家计算（模型侧）
    participant C as Combine kernel

    R->>N: topk_idx [T,K]
    N->>N: 直方图/前缀和：每 expert 计数、bases、rank_rows
    N->>N: server_mask[t] 第 v 位 = token t 是否发往 server v
    N->>N: 去重决策：每 (token,server) 选 primary 直发，其余 relay（7=direct/9=relay）
    N-->>P: 交换 forward_list/counts（发送计划）、backward_list/counts（归并计划）
    N-->>R: dst 编码（int64，flat→address_stride 编码）、chunk_ranges
    R->>D: x、dispatch_dst、forward_list、weights
    D->>P: MTE（server 内 7 peer）/ URMA 双 QP（跨 server）行搬运
    D->>P: 权重与 FP8 scales 独立通道
    D-->>R: recv_x [R,H]、recv_w [R] + EPHandle（含路由缓存）
    R->>E: expert_out = FFN(recv_x)，乘一次 recv_w（HT）
    E->>C: expert_out [R,H]
    C->>P: server 内 FP32 归约 → BF16 partial → URMA put
    P->>C: partial 回源
    C->>C: 源端 FP32 累加 partial → BF16 out [T,H]
    C->>R: out（+ 可选权重通道 out_w [T,K]）
```

### 5.6 训练反向（HT，复用同一 handle）

```mermaid
flowchart TD
    subgraph FWD["前向"]
        X["x, topk_idx, topk_weights"] --> D1["dispatch"]
        D1 --> EX["专家 FFN + 乘一次 recv_weights"]
        EX --> C1["combine → out"]
    end
    subgraph BWD["反向（同一 handle）"]
        GO["grad_out"] --> D2["dispatch(grad_out, handle=handle)<br/>（combine 的反向）"]
        D2 --> EXB["专家反向"]
        EXB --> C2["combine(grad_recv_x, handle,<br/>topk_weights=grad_recv_weights)<br/>→ grad_x, grad_topk_weights"]
    end
    C1 -.->|"handle（路由缓存）"| D2
```

---

## 6. 关键引用

| 主题 | 文件:行 |
| --- | --- |
| Dispatch/Combine Python 入口 | `deep_ep/backends/mesh_clos/elastic.py:734`（dispatch）、`:1124`（combine） |
| LL dispatch/combine 入口 | `deep_ep/backends/mesh_clos/elastic.py:483`、`:626` |
| 数学参考实现（oracle） | `tests/utils/reference.py:39`（dispatch）、`:104`（combine） |
| 手算锚点（示例图数值来源） | `tests/test_reference.py:43`、`:62` |
| 语义断言 | `tests/utils/checks.py:12` |
| HT dispatch kernel | `csrc/kernels/dispatch/dispatch.cpp:464`（主流程）、`:594`（入口） |
| dispatch 核角色划分 | `csrc/kernels/dispatch/peer_order.hpp:21`（LocalFirst/Qp1Workers） |
| HT combine kernel | `csrc/kernels/combine/combine.cpp:2221`（主流程）、`:1028`（两级归约注释） |
| LL combine（去重） | `csrc/kernels/combine/low_latency.cpp:18`、`low_latency/combine_server_dedup_kernel.h:110` |
| LL M4 组内加权聚合 | `csrc/kernels/combine/low_latency/combine_server_dedup_partial.h:63-101`、`:208-236` |
| Terminal 行 staging | `csrc/kernels/combine/low_latency/combine_server_dedup_kernel.h:201` |
| LL M5 源端乘权聚合 | `csrc/kernels/combine/low_latency/combine_server_dedup_source_aggregate.h:196-232` |
| 去重 token 类型枚举 | `deep_ep/include/deep_ep/common/compiled.hpp:65` |
| source_mask/source_weights 与 1.0f 权重 | `deep_ep/include/deep_ep/impls/ep/dispatch_ep16.hpp:301-318`、`:607-626` |
| FirstHop 成员表（relay_read_index） | `deep_ep/include/deep_ep/impls/ep/dispatch_ep16.hpp:1279-1290` |
| Notify kernel | `csrc/kernels/notify/notify.cpp`（各 `__simt_vf__` 阶段） |
| Host 绑定 | `csrc/ops/dispatch.cpp:52`、`csrc/ops/combine.cpp`、`csrc/ops/notify.cpp:85` |
| 工作区布局 | `deep_ep/backends/mesh_clos/_elastic_layout.py:73`（dispatch）、`:128`（combine） |
| 官方文档 | `docs/elastic.md`、`docs/api.md`、`README.md` Dispatch/Combine 示例 |
