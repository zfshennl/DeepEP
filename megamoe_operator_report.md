# DeepEP（昇腾版）MegaMoE 算子调研报告

> 调研对象：本仓库 `/home/shenzhaofeng/DeepEP` 的 `experiments/megamoe/`（MegaMoE Prefill / Decode Beta）
> 结论先行：**本仓存在 MegaMoE 融合算子**——把 **Dispatch → GMM1 → Clamp/SwiGLU → 量化 → GMM2 → Combine → 加权归约/共享专家相加** 融合为单次前向调用（实验性、仅推理、无反向）。

---

## 1. 结论：算子是否存在与位置

| 项目 | 内容 |
| --- | --- |
| 是否存在 | ✅ 存在（实验性 Beta；Inference-only） |
| 公开入口 | `deep_ep_experimental.megamoe.fp8_fp4_mega_moe(...)`（主入口，原位写 `y`）；`mega_moe(...)`（显式输入便捷入口） |
| 资源对象 | `SymmBuffer(...)`（对称通信 buffer、路由/输入张量、Plan 缓存）、`StoreGroup` |
| 权重准备 | `transform_weights_for_mega_moe(raw_w1, raw_w2)`；`prepare_weights_for_mega_moe` / `WeightHandle`（EP32 共享计划与权重更新） |
| 支持 dtype | 路由专家 W4A8（`fp8xfp4`，FP4 E2M1 权重 × MXFP8 激活）为主；`fp8xfp8`（A8W8，无共享专家/timer）；无 BF16×BF16 GEMM |
| 激活 | 仅 `swiglu`（`recipe=(1,1,32)`、`fast_math=True` 固定） |
| 后端 | `mte`（默认 Ascend950 产品）、`urma`（UBX 0x44 产品，EP4/8/16，RoCE/URMA）、`ep32`（UBX 双机 2×16=EP32、capacity≤256 的分层 MTE+RoCE Decode） |
| Python 层 | `experiments/megamoe/python/deep_ep_experimental/megamoe/`（api / reference / golden / cascade / numerics / weights / validation / backend / timer） |
| 设备实现 | `experiments/megamoe/csrc/`（MTE 主路径 `kernels/mega_moe/`、URMA `kernels/mega_moe_urma/`、EP32 分层 `kernels/mega_moe_ep32/` + `csrc_ep32/`）；首次调用由 DeepJIT 在运行期编译 |
| 验证入口 | `experiments/megamoe/tests/`（`test_reference.py`、`test_golden.py`、`test_public_api.py` 等）；`scripts/check_ep32_replay.py`、`scripts/batch_launch.py` |

与 DeepEP V2 `ElasticBuffer.dispatch/combine` 的关系：**MegaMoE 不调用独立的 dispatch/combine**，而是把它们作为内部阶段（token 路由、Pack/Dispatch、GMM 间流水、Combine 回传、Unpermute 归约）融合进同一个 kernel；因此没有 `EPHandle`，输入/输出/权重全部由 `SymmBuffer` 与调用方管理。

---

## 2. 数学公式

### 2.1 符号约定（与 `experiments/megamoe/README.md` 一致）

| 符号 | 含义 |
| --- | --- |
| $P$ | EP size（2～128） |
| $B$ | 每卡实际 token 数 `bs`（1～65536；URMA 1～16384；EP32 1～256） |
| $H$ | hidden（1024～8192，64 对齐；URMA 256 对齐） |
| $I$ | SwiGLU 后宽度 `intermediate_hidden`（256～4096，128 对齐） |
| $K$ | top-k（1～32，每题不重复、不允许 −1） |
| $E$ | 全局路由专家数；$L=E/P\le 128$ 为每卡路由专家数 |
| $S$ | 每卡共享专家数（0～8；URMA 0～1） |
| $x_b \in \mathbb{R}^{H}$ | 第 $b$ 个 token（FP8 E4M3 payload + E8M0 MX scale，或 BF16 在 kernel 内量化） |
| $e_{b,k}=\text{topk\_idx}[b,k]$ | 全局专家 ID |
| $g_{b,k}=\text{topk\_weights}[b,k]$ | 路由（gate）权重，FP32，可为负 |

### 2.2 MoE 层完整公式

$$
y_b \;=\; \sum_{k=1}^{K} g_{b,k}\cdot \mathrm{FFN}_{e_{b,k}}\!\left(x_b\right)\;+\;\sum_{s=1}^{S}\mathrm{FFN}^{\text{shared}}_{s}\!\left(x_b\right)
$$

其中单个专家 FFN 为（$W_{1,e}\in\mathbb{R}^{2I\times H}=[W_{gate}\mid W_{up}]$，$W_{2,e}\in\mathbb{R}^{H\times I}$）：

$$
\mathrm{FFN}_e(x) \;=\; W_{2,e}\cdot \mathrm{MXQ}\!\Big(\mathrm{BF16}\big(\mathrm{act}_{\text{clamp}}(W_{1,e}x)\big)\Big)
$$

共享专家**不乘路由权重**，且每卡独立计算本 rank 的 $S$ 个共享专家后加到本地 token 上。

### 2.3 输入量化（MXFP8，block=32，`reference.py::quantize_input`）

对 $x$ 的每个 32 元素块 $b$：

$$
a_b = \max_{j\in b}|x_j|,\qquad
e_b = \max\!\big(\lfloor \log_2 \max(a_b, 2^{-119})\rfloor - 8,\,-127\big),\qquad
s_b = 2^{e_b}
$$

$$
q_j = \mathrm{FP8\_E4M3}\!\left(\mathrm{round\_even}\!\left(\min\!\left(\frac{|x_j|}{s_b},448\right)\right)\cdot \mathrm{sign}(x_j)\right),\qquad
\text{scale}_b = e_b + 127\ (\text{E8M0 码})
$$

- 输入张量：`x` FP8 E4M3 `[B,H]`，`x_sf` packed int16 `[B,H/64]`（每个 int16 含两个 E8M0，即逻辑 `[B,H/32]`）；整体 `recipe=(1,1,32)` 即 1×1×32 块量化。
- 若传 `x` 为 BF16 `[B,H]`：kernel 内先量化成 MXFP8（**不是 BF16 GEMM**）；若传入已量化 FP8：流水中的 `AIV_QUANT` 只做打包不做重新量化。
- 中间激活（SwiGLU 后）同样先舍入 BF16、再按 block=32 量化为 MXFP8（BF16 舍入与量化顺序由测试锚定，`test_route_weight_does_not_commute_with_fp8_quantization`）。

### 2.4 权重反量化（FP4 E2M1 + E8M0，block=32，`reference.py::unpack_weight`）

原始权重按 ND 打包存储：uint8 每字节 2 个 FP4 值，低 nibble 在前：

$$
w_{n,k} \;=\; \mathrm{FP4}\!\left(p_{\lfloor k/2\rfloor}\right)\cdot 2^{\,\mathrm{scale}_{n,\lfloor k/32\rfloor}-127}
$$

FP4 E2M1 取值表：$\{0,\pm0.5,\pm1,\pm1.5,\pm2,\pm3,\pm4,\pm6\}$。E8M0 scale 码 `127` 表示 $2^0=1$。scale 形状 `[..., N, K/64, 2]`（每个 E8M0 码一字节；packed int16/int32 可解包）。

### 2.5 GMM1（gate/up 投影）与激活

$$
\big[\,h_{gate}\ \big|\ h_{up}\,\big] \;=\; \mathrm{BF16}\!\left(\tilde{X}\,\tilde{W}_1^{\top}\right)\in\mathbb{R}^{B\times 2I}
$$

**Clamp + SwiGLU**（FP32 计算，`swiglu_activation.hpp:77-101`）：

$$
C=\text{activation\_clamp}\ (\text{None}\to \mathrm{FLT\_MAX}_{FP32}),\qquad
\hat g=\min(h_{gate},C),\qquad \hat u=\mathrm{clip}(h_{up},-C,C)
$$

$$
a \;=\; \hat g\cdot\sigma(\hat g)\cdot \hat u \;=\; \frac{\hat g}{1+e^{-\hat g}}\cdot \hat u
$$

**路由权重位置（`topk_weights_type`）**：

| 值 | 顺序 | 公式含义 |
| --- | --- | --- |
| `0`（默认） | GMM1 → clamp → SwiGLU → BF16/MX 量化 → GMM2 → **乘 $g$** → reduce | $y_b=\sum_k g_{b,k}\cdot\mathrm{BF16}(\mathrm{FFN}_{e}(x_b))+\text{shared}$ |
| `1` | GMM1 → clamp → SwiGLU → **乘 $g$** → BF16/MX 量化 → GMM2 → reduce | $y_b=\sum_k \mathrm{GMM2}\big(\mathrm{MXQ}(\mathrm{BF16}(a_{b,k}\cdot g_{b,k}))\big)+\text{shared}$ |

两种模式因量化位置不同**不保证数值相同**（`test_route_weight_does_not_commute_with_fp8_quantization` 专门验证 ≠）；所有 rank 必须一致；共享专家不乘 $g$。URMA 的提前模式把 FP32 权重附在 Scale PUT 中（仍两次 data PUT）。

### 2.6 中间量化与 GMM2

$$
\tilde a \;=\; \mathrm{MXFP8}_{\text{block32}}\big(\mathrm{BF16}(a)\big)\qquad(\text{若 type=1，}a\text{ 已乘 }g)
$$

$$
z \;=\; \mathrm{BF16}\!\left(\tilde a\,\tilde W_2^{\top}\right)\in\mathbb{R}^{B\times H}
$$

### 2.7 Combine 与最终归约

每个 token 的 $K$ 条路由结果与 $S$ 个共享专家结果在源 rank 以 **FP32 累加**，最后一次 `CAST_RINT` 舍入为 BF16（`unpermute.hpp:328`、`urma/reduce.hpp:437-484`）：

$$
y_b \;=\; \mathrm{BF16}\!\left(\;\sum_{k=1}^{K} w_{b,k}\,\mathrm{FP32}(z_{b,k})\;+\;\sum_{s=1}^{S}\mathrm{FP32}\!\big(z^{\text{shared}}_{b,s}\big)\right),
\qquad
w_{b,k}=\begin{cases} g_{b,k} & \text{type}=0\\ 1 & \text{type}=1\end{cases}
$$

- 无效槽 `topk_idx=-1` 不支持（`validation.py::check_routing` 明确拒绝）。
- `cumulative_local_expert_recv_stats`（int32 `[L]`）在原值上累加各本地专家接收 token 数（`cumulative_stats.add_(result[1])`）。

---

## 3. 算子逻辑（伪代码）

### 3.1 公开 API 调用流程（`api.py`）

```python
def fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer,
                     shared_l1_weights=None, shared_l2_weights=None,
                     cumulative_stats=None, recipe=(1,1,32),
                     activation="swiglu", activation_clamp=None, fast_math=True,
                     *, x=None, timer=None):
    assert recipe == (1,1,32) and activation == "swiglu" and fast_math is True
    bs = y.shape[0]
    # 默认输入取 SymmBuffer 中已填入的前 bs 行：x(BF16 可直接传或 buffer.x FP8) + x_sf + topk_idx + topk_weights
    _run(x_or_buffer_fp8, topk_idx[:bs], topk_weights[:bs], l1, l2, sym_buffer,
         shared=..., out=y, timer=timer, cumulative_stats=..., activation_clamp=clamp)
    # 原位写 y，返回 None；内部调用 Plan.forward(...) 启动单 kernel

def _run_locked(...):
    # 校验 dtype/shape/device/不重叠；路由权重量化位置决定 l1 布局（fused vs planar）
    # 选路由权重布局：fused = backend=="urma" or bs <= small_batch_max_tokens
    # 串行流：caller 流 -> runtime.stream；b._prepare(bs)；generation += 1
    # result = plan.forward(data, scales, topk_idx, topk_weights, w1, w2, s1, s2,
    #                       timer, *shared, out, generation, clamp, tables)
    # cumulative_stats += result[1]；输出 y = result[0]
```

**权重准备**（`transform_weights_for_mega_moe`）：

```text
输入：raw_l1 (w1, s1), raw_l2 (w2, s2)，原始 ND [gate|up]、FP4 packed uint8 + E8M0 scale
1) 校验 K%64==0、scale 形状、非 NZ
2) routed FP4 GMM1（3D，非 shared）→ 一次准备两份 NZ 权重：
     planar := packed_nz(weight)                         # Prefill: [gate | up]
     fused  := packed_nz(interleave_gate_up_128(weight)) # Decode B≤256: [gate128, up128] 交错
   gmm2 仅一份 NZ
3) shared 2D 权重保持 planar；EP32 额外生成 native FP8 shared GMM1 的交织布局
输出：WeightPair（带版本号，禁止原地修改导致两份布局失配）
```

### 3.2 MTE 主路径流水线（`mega_moe_arch35.hpp::ProcessWave`）

```text
ProcessWave (AIC 28 + AIV 56 的 MIX kernel；A8W4 用 mega_moe_wave_a8w4.hpp)
 1. ProcessInputPreparationStage()                # AIV 双核并行
     ├─ token_quant: BF16→MXFP8 量化 / FP8 打包通信记录（x + scale (+权重prefetch)）
     ├─ route_compact: 按本卡专家稳定压缩路由（每 token/专家唯一；重复专家不支持）
     ├─ send_mask / gather & send compact routes（AIV1 路由广播、跨卡同步）
     ├─ workspace_reset: 清理同步 flag / tile 状态区
     └─ shared_expert_input: 为共享专家准备 token 数据与 scale
 2. SyncAll<false>()                              # AIC 等 AIV 完成输入准备
 3. if S>0: shared GMM1（AIC/AIV0 计算共享 GMM1；AIV1 同时 count/prefix/Dispatch 或 Route）
 4. 跨 rank 同步：
      小 BS(≤256)：逐槽 epoch/count 就绪协议（routeAiv1Only）
      大 BS(>256)：CrossRankSyncInWorldSize 输入/输出握手
 5. derived.ProcessMoeExpertStages()               # 路由专家 wave 流水线（GMM1↔GMM2 交错）
      loop over expert slices / waves:
        a) AIV1 DispatchNextExpertSlice: 按路由把 token 行搬到本卡 GMM1 输入区，发布 ready
        b) AIC GMM1 tiles（逻辑 N128 融合或 N256 配对）→ AIV1 ready activation:
              clamp → SwiGLU → (type=1 时 ×g) → BF16 → MXFP8 量化 → 写 GMM2 输入
        c) AIC GMM2 tiles → combine: 把 GMM2 结果按原 (source token, slot) 回写源端 expandedX
           （src 本地 / 跨卡直接；EP32 RoCE 走分层 Combine）
        d) if S>0: TryRunSharedExpertActivation 优先级调度（共享 SwiGLU 先于 Combine）
 6. if S>0: ProcessSharedExpertTail()              # 共享 GMM2（B≤256: N224；B>256: N256）
 7. ExportCompactExpertTokenCounts() → 统计
 8. CrossRankSyncInWorldSize（输出侧跨卡屏障）
 9. UnpermuteTokens：逐 token 归约并写 y
      acc(FP32) = Σ_{k=0..K-1} w_k · BF16(GMM2 回传行)     # type0: w=g；type1: w=1
      for s in 0..S-1: acc += FP32(sharedResult[s])        # 共享专家不乘权
      y[token] = BF16(CAST_RINT(acc))
```

### 3.3 URMA 路径流水线（`mega_moe_urma.hpp::ProcessRouted / ProcessShared`）

```text
ProcessRouted（UBX 产品 0x44，EP4/8/16）：
 1. PrepareDeviceRoutes()：清 flag；BF16→MXFP8 输入量化；本地路由压缩、peer 路由交换与接收摘要
 2. AIV1(通信 worker): PublishPeerStart；启动 2 轮 Pack（x + scale PUT 到对端）+ 本地 SyncAll
 3. 三引擎并发（无 rank 级全核同步）：
    AIC : WaitRouteSummary → RunCubeAndPrologue（CATLASS GMM1/GMM2 MX MMAD；A8W4 AIV0 负责 FP4→FP8 反量化）
    AIV0: RunAiv0RouteSummary → WaitRouteSummary → GMM 前奏 dequant（FP4→FP8）
    AIV1: RunCooperativeAiv1：
            Pack DMA 流水（按配额 ramp 1,1,2,4,8…）
            Dispatch 行到对端 / 本地；等待 GMM1 tile；paired UB activation（clamp+SwiGLU+quant，type1 乘权）
            GMM2 结果 Reorder 到回传区；Combine 行返回源端（按路由权重）
 4. AIV Reduce（ReduceGeneric / ReduceRoutePipeline）：
      每 token 等待 K 路依赖行就绪；BF16→FP32 累加，type0 乘 g；FuseShared 时加共享结果；
      一次 CAST_RINT 写 y；epoch++
 5. SyncAll 本地 join；DirectUrmaQuiet；epoch 写回

ProcessShared（S>0 的共享专家独立 kernel）：
  PrepareDeviceRoutes → AIC Shared GMM1 → AIV0/AIC routed 计算 + AIV1 通信/激活
  → Reduce（FuseShared 融合相加共享结果） → y
```

### 3.4 EP32 双机分层 Decode（`csrc_ep32/forward.cpp` + `mega_moe_ep32/`）

```text
触发条件：UBX 产品 + EP32 + num_max_tokens_per_rank≤256 + ranks_per_node∈{0,16}
         + FP8×FP4 + topk_weights_type=0；且 rank 按主机连续（0..15 主机0，16..31 主机1）
执行：MTE kernel + DEEPEP_MEGAMOE_ROCE 特化（HNS_1825 RoCE）
  · 28 AIC / 56 AIV；H5120、I2304、K6、12/13 路由 FP4 专家 + 1 原生 FP8 共享专家
    的 BS 24/48/96/120/144 走优化调度
  · Dispatch：8 个 Dispatch QP（QP1..8 由 AIV1 g0..7 拥有）；rail 包按主机内分组
    分层：本机内 rail 转发 + 跨主机 QP；输入屏障后 Combine QP 交接给 AIV0
  · Combine：HierarchicalCombine 收集本机贡献 → gateway 聚合 → 跨主机回传加权 FP32 partial
    (combinePartialRecvPtr) → 源端 Unpermute 累加（延迟归约，原始 top-k 槽不可重复乘权）
  · 两主机通过 commit/reciprocal 确认回收 buffer；workspace 使用 per-view 私有控制域 + 共享 payload
```

### 3.5 共享专家策略（W4A8，按实际 B 自动选择，`mega_moe_shared_policy.hpp`）

| 项目 | $B\le256$ | $B>256$ |
| --- | --- | --- |
| 输入准备 | 双 AIV Quant → AIV 同步 → Route → reset → 共享输入准备 | 双 AIV Quant → reset → 共享输入准备 |
| 本卡全核屏障后 | AIC/AIV0 共享 GMM1；AIV1 count/prefix/Dispatch | AIC/AIV0 共享 GMM1；AIV1 Route/子组及跨卡同步/count/Dispatch |
| 共享 GMM1 | 完整 gate/up 输出 N192 独立任务 | N256 gate/up 配对任务 |
| 共享 GMM2 | N224 | N256 |
| 路由 GMM1 | 逻辑 N128 / 物理 N256 融合布局 `[gate128, up128]` | gate256/up256 配对（planar `[gate\|up]`） |
| Token Combine | 六槽（每物理 AIV 本地推进 epoch） | 两槽（输入/输出跨卡握手） |

### 3.6 GMM 内核要点（`csrc/kernels/mega_moe/catlass_gmm/README.md`）

```text
· CATLASS GMM：PackedMxA8W4TileCopyTla + MX MMAD + NZ 权重反量化
· GMM1 融合：BS≤256 把权重/scale 离线重排为 [gate128, up128]，
    逻辑 N128 tile 一次 ComputeProjection 以 2*n 列偏移算物理 N256；
    BS>256 保留 [gate|up]，逻辑 N256 分别投影两道后共享一个逻辑 tile 标志
· AIV0 prologue：把 B 窗口拆两个半块、4 个 UB stage（16KiB FP4 入 / 32KiB FP8 出，共 192KiB）；
    以 flag 6/7 发布权重就绪，AIC 以 mode4 flag 8/9 发布 L1 B 空闲
· AIC：独立 A/B K 窗口、L0 K128、4096-K scale 窗口；小 M 扩大 A 窗口（K512 条件）
· GMM2 写回行主序；共享专家复用同一 kernel（A8W4 局部 kernel + 独立完成通知）
· 所有 GMM 后端均使用 CATLASS；后处理位于 ../epilogue（activation / quant）
```

---

## 4. Mermaid 逻辑图

### 4.1 MegaMoE 总体前向数据流（单 kernel 融合）

```mermaid
flowchart LR
    X["输入 x [B,H]<br/>FP8 E4M3 + E8M0 scale<br/>或 BF16 → 内部量化"] --> Q["输入量化 / 打包<br/>MXFP8 block=32"]
    R["topk_idx [B,K]<br/>topk_weights [B,K]"] --> RT["路由压缩<br/>SendMask / Dispatch"]
    Q --> RT
    RT -->|"按 token→专家 分发等价行<br/>(本地/对端，融合在 kernel 内)"| G1["GMM1（W4A8）<br/>[gate | up] = x·W1ᵀ<br/>BF16 输出"]
    W1["W1 FP4 E2M1 + E8M0<br/>NZ / [gate128,up128]"] --> G1
    G1 --> ACT["FP32：gate=min(g,C)<br/>up=clip(u,-C,C)<br/>SwiGLU = g·σ(g)·u<br/>(type=1 时 ×g)"]
    ACT --> MQ["BF16 → MXFP8 量化<br/>block=32 + E8M0"]
    MQ --> G2["GMM2（W4A8）<br/>z = a·W2ᵀ<br/>BF16 输出"]
    W2["W2 FP4 E2M1 + E8M0<br/>NZ"] --> G2
    G2 --> CB["Combine：结果回源<br/>按 (token, slot) 落位"]
    CB --> RED["Unpermute：FP32 累加 Σ_k w_k·z_k<br/>(type=0 乘 g；type=1 乘 1)<br/>+ 共享专家结果"]
    SH["共享专家 S 个：<br/>GMM1 → SwiGLU → GMM2<br/>(不乘路由权重)"] --> RED
    RED -->|"CAST_RINT 一次舍入"| Y["y [B,H] BF16"]
    RED -->|"counts [L]"| ST["cumulative stats int32"]
```

### 4.2 `topk_weights_type` 两种乘权位置

```mermaid
flowchart TB
    subgraph T0["topk_weights_type = 0（默认：后乘权）"]
        A0["GMM1 → clamp → SwiGLU"] --> B0["BF16 → MXFP8 量化"]
        B0 --> C0["GMM2 → BF16"]
        C0 --> D0["Combine 回源"]
        D0 --> E0["归约时乘 g：<br/>y = BF16(Σ g·z + shared)"]
    end
    subgraph T1["topk_weights_type = 1（提前乘权）"]
        A1["GMM1 → clamp → SwiGLU"] --> B1["× g（FP32）"]
        B1 --> C1["BF16 → MXFP8 量化"]
        C1 --> D1["GMM2 → BF16"]
        D1 --> E1["Combine 回源"]
        E1 --> F1["归约不乘权：<br/>y = BF16(Σ z + shared)"]
    end
```

### 4.3 MTE 路径 `ProcessWave` 阶段流

```mermaid
flowchart TB
    START["MegaMoeBody → Wave.Process()<br/>（AIC + 双 AIV，MIX kernel）"] --> IP["ProcessInputPreparationStage（AIV）<br/>Quant/Pack · RouteCompact · SendMask<br/>WorkspaceReset · SharedInput"]
    IP --> SYNC1["SyncAll（AIC 等 AIV）"]
    SYNC1 --> SHG1{"S > 0？"}
    SHG1 -->|"是"| SG1["共享专家 GMM1（AIC/AIV0）<br/>AIV1：count/prefix/Dispatch 或 Route"]
    SHG1 -->|"否"| MOE
    SG1 --> MOE["ProcessMoeExpertStages：跨 expert slice / wave 流水线"]
    subgraph WAVE["wave 内循环（GMM1↔GMM2 交错）"]
        D["AIV1 DispatchNextExpertSlice<br/>按路由搬运 token 行 + 发布 ready"]
        G1["AIC GMM1 tiles<br/>（N128 融合 / N256 配对）"]
        AC["AIV1 ready activation<br/>clamp → SwiGLU → (type1 ×g)<br/>→ BF16 → MXFP8 量化"]
        G2["AIC GMM2 tiles"]
        CM["Combine：GMM2 结果回源<br/>(token, slot)"]
        D --> G1 --> AC --> G2 --> CM
    end
    MOE --> WAVE
    WAVE --> SH{"S > 0？"}
    SH -->|"是"| SGT["ProcessSharedExpertTail<br/>共享 GMM2（N224 / N256）"]
    SH -->|"否"| EXP
    SGT --> EXP["ExportCompactExpertTokenCounts"]
    EXP --> SYNC2["CrossRankSyncInWorldSize（输出握手）"]
    SYNC2 --> UNP["UnpermuteTokens：逐 token FP32 累加<br/>Σ w·z + Σ shared → CAST_RINT → y"]
```

### 4.4 URMA 路径三引擎并发（`ProcessRouted`）

```mermaid
sequenceDiagram
    participant H as Host / Plan
    participant AIV1 as AIV1（通信+激活）
    participant AIV0 as AIV0（路由摘要+反量化）
    participant AIC as AIC（Cube GMM）
    participant PEER as 对端 rank（对称 GM）

    H->>AIV1: PrepareDeviceRoutes 完成（量化/路由/交换）
    AIV1->>PEER: PublishPeerStart + Pack（x + scale PUT）
    AIV1->>AIV1: 启动 2 轮 Pack → 本地 SyncAll
    AIV1->>PEER: 持续 Pack/Dispatch 行（配额 ramp 1,1,2,4,8…）
    AIV0->>AIV0: RunAiv0RouteSummary → WaitRouteSummary
    AIV0->>AIC: GMM 前奏 dequant（FP4→FP8→L1）
    AIC->>AIC: GMM1（MX MMAD）→ 发布 tile 完成
    AIV1->>AIV1: paired activation（clamp/SwiGLU/quant）
    AIC->>AIC: GMM2（MX MMAD）
    AIV1->>PEER: Reorder/Combine 结果回源（按权重/type）
    AIV1->>AIV1: ReduceGeneric：FP32 累加 K 路 + FuseShared → BF16 y
    AIV0->>AIV1: ReduceGeneric（AIV0 分担 reducer 行）
    AIV1->>H: SyncAll 本地 join，epoch++
```

### 4.5 GMM1 权重双布局与 B 阈值

```mermaid
flowchart LR
    RAW["原始 ND 权重<br/>[gate | up] FP4 packed<br/>+ E8M0 scale"] --> PREP["transform_weights_for_mega_moe<br/>（离线一次，非计时区间）"]
    PREP --> PLANAR["planar NZ<br/>[gate | up]"]
    PREP --> FUSED["fused NZ<br/>[gate128, up128] 交错"]
    PLANAR -->|"B > 256（Prefill）或 shared"| G1P["GMM1 逻辑 N256<br/>gate、up 分别投影（2*n / n+I）"]
    FUSED -->|"B ≤ 256（Decode）或 urma"| G1F["GMM1 逻辑 N128<br/>一次 ComputeProjection，物理 N256"]
    G1P --> G2["GMM2 N256"]
    G1F --> G2
```

### 4.6 EP32 双机分层 Dispatch / Combine（2×16 = EP32，B≤256）

```mermaid
flowchart TB
    subgraph H0["主机 0（rank 0–15，gateway 分层）"]
        R0["源 rank（token 行）"] --> GW0["本机 gateway / rail<br/>聚合本机贡献 + rail 转发"]
        GW0 --> QP0["Dispatch QP1..8（AIV1）<br/>Combine QP（输入屏障后交 AIV0）"]
    end
    subgraph H1["主机 1（rank 16–31）"]
        GW1["本机 gateway / rail<br/>分层 Combine 聚合"] --> R1["源 rank Reduce<br/>+ combinePartialRecv 加权 FP32 加和"]
        QP1["QP 接收"] --> GW1
    end
    QP0 -->|"HNS_1825 RoCE<br/>rail 包 / 分层"| QP1
    R1 --> Y["BF16 y（CAST_RINT 一次舍入）"]
```

### 4.7 量化与反量化格式（MXFP8 / FP4）

```mermaid
flowchart LR
    subgraph IN["激活量化（每 32 元素一块）"]
        X1["BF16 / FP32 块<br/>amax = max|x|"] --> E1["e = floor(log2(max(amax, 2^-119))) - 8<br/>e = max(e, -127)"]
        E1 --> S1["scale = 2^e<br/>E8M0 码 = e + 127"]
        E1 --> Q1["q = FP8_E4M3(round_even(x / 2^e))<br/>饱和 ±448"]
    end
    subgraph WT["权重量化（每 32 元素一块）"]
        P2["FP4 E2M1 打包<br/>uint8: 低 nibble 先"] --> V2["查表 {0,±.5,±1,±1.5,±2,±3,±4,±6}"]
        S2["E8M0 scale 码"] --> D2["w = v · 2^(scale-127)"]
        V2 --> D2
    end
    Q1 --> G["GMM（MX MMAD）<br/>FP32 累加，BF16 输出"]
    D2 --> G
```

---

## 5. 数值契约与验证

- **CPU Golden**（`reference.py` + `golden.py`）：NumPy oracle，建模 BF16 舍入（ties-to-even）、MXFP8 中间量化、FP4 解包；按专家顺序以 FP32 聚合，最后 `bf16()` 一次舍入；支持 `routing ∈ {balanced, random, skewed, random-balanced}`、`input ∈ {bf16, fp8}`、共享专家（`shared_fixture: fp4-subset / native-fp8`）与 `topk_weights_type` 两种数值契约。
- **NPU cascade 参考**（`cascade.py::CascadeReference`）：用 `npu_moe_init_routing_v2` + `npu_grouped_matmul` + `npu_dynamic_mx_quant` 等算子拼接同构 FFN，用于全量精度对照；缺省、`activation_clamp`、`topk_weights_type` 与 Golden 同契约。
- **验收**：`golden.py::compare` 用绝对/混合阈值（`diff_thd=0.01, pct_thd=0.05, max_diff=0.1`）；`tests/test_reference.py` 锚定量化、FP4 位序、BF16 ties、权重与量化不交换性、路由压力与空专家分解。
- **基准配置**（`configs/deepseek_v4_pro.json`）：H=7168、I=3072、E=384、TopK=6、S=0、BS 96/4096、warmup 10 / iters 20；`deepseek_v4_pro_shared1.json` 在此基础上每卡加 1 个共享专家。
- **测试/性能入口**：`scripts/batch_launch.py`（多机部署 + accuracy/perf + timer 解析）、`scripts/check_ep32_replay.py`（双机 EP32 golden/fixed/replay/small/stress/graph/perf）、`python -m deep_ep_experimental.megamoe.timer` 离线解析 device timer。
- **Timer**：`buffer.allocate_timer()`（需 `DEEPEP_MEGAMOE_TIMER=ON`，仅单独的诊断调用传入，W4A8 有效）；记录 kernel 总耗时、阶段（Quant/Route/Dispatch/GMM1/GMM2/Combine/Shared/Reduce）与 tile 事件。

---

## 6. 关键引用

| 主题 | 文件:行 |
| --- | --- |
| 功能与参数说明 | `experiments/megamoe/README.md` |
| 公开入口（DOM 语义） | `python/deep_ep_experimental/megamoe/api.py:748`（`fp8_fp4_mega_moe`）、`:498`（`mega_moe`）、`:75`（`SymmBuffer`）、`:358`（`transform_weights_for_mega_moe`） |
| 输入/权重准备与执行流 | `api.py:534`（`_run`）、`:546`（`_run_locked`）、`:259`（`_prepare`） |
| 数学参考（NumPy oracle） | `reference.py:45`（`quantize_input`）、`:58`（`dequantize_input`）、`:72`（`unpack_weight`）、`:101`（`expert_forward`）、`:115`（`local_reference`） |
| BF16/量化舍入 | `reference.py:18`（`bf16`）、`:24`（`fp8_decode`）、`:32`（`fp8_encode`） |
| 数值契约/路由权重位置 | `golden.py:186-191`、`:27-56`（`contract`）；`numerics.py:8`（`normalize_clamp`） |
| NPU cascade 参考 | `cascade.py:266-290`（`_activation_quantize`/`_ffn`）、`:312`（`forward`） |
| MTE 主流程阶段 | `csrc/kernels/mega_moe/mega_moe_arch35.hpp:1243`（`ProcessWave`）、`:1105`（`ProcessInputPreparationStage`） |
| MTE A8W4 wave 流水线 | `csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp:640`（`ProcessMoeExpertStages`）、`:830`（`Process`） |
| Clamp + SwiGLU + 乘权 | `csrc/kernels/mega_moe/epilogue/activation/swiglu_activation.hpp:77-101` |
| Unpermute 归约/共享相加/一次舍入 | `csrc/kernels/mega_moe/stage/mega_moe_unpermute.hpp:107-146`（routed 累加）、`:253-293`（shared 累加）、`:328`（CAST_RINT） |
| GMM1/GMM2 与激活 stage | `csrc/kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp`、`csrc/kernels/mega_moe/stage/mega_moe_gmm2_combine.hpp` |
| CATLASS GMM 细节 | `csrc/kernels/mega_moe/catlass_gmm/README.md` |
| URMA 路径 | `csrc/kernels/mega_moe_urma/mega_moe_urma.hpp:79`（`ProcessRouted`）、`:195`（`ProcessShared`）、`mega_moe_urma_entry.hpp:37-57` |
| URMA Reduce（乘权/共享融合） | `csrc/kernels/mega_moe_urma/stage/mega_moe_reduce.hpp:188`（`ReduceRoutePipeline`）、`:437`（`ReduceTokenVF`）、`:615`（`ReduceColumns`） |
| 后端选择 | `python/deep_ep_experimental/megamoe/backend.py:23`（`select_backend`） |
| 路由校验 | `python/deep_ep_experimental/megamoe/validation.py:9`（`check_routing`） |
| EP32 分层 RoCE | `csrc_ep32/forward.cpp:103-147`、`csrc/kernels/mega_moe_ep32/common/mega_moe_roce.hpp`、`stage/mega_moe_hierarchical_dispatch.hpp`、`stage/mega_moe_hierarchical_combine.hpp`、`stage/mega_moe_hierarchical_reduce.hpp` |
| 分层常量 | `csrc/kernels/mega_moe_common/common/mega_moe_peermem.hpp:67-85`（16 rank/主机、EP32、B≤256） |
| Host/Plan 绑定 | `csrc/forward.hpp`（`Plan::forward`）、`csrc/bindings.cpp:37`、`csrc/jit/mega_moe_jit.cpp` |
| 基准配置 | `python/deep_ep_experimental/megamoe/configs/deepseek_v4_pro.json`、`deepseek_v4_pro_shared1.json` |
| 测试 | `experiments/megamoe/tests/`（`test_reference.py`、`test_golden.py`、`test_public_api.py` 等） |
