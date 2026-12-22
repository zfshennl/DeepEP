# MegaMoE Triton（Ascend 950）W8A8 先行实施计划（2026-12-18 增补）

> 本文是 `megamoe_triton_analysis_report.md` 的**最新执行基线**。主报告中关于
> "首选 W4A8 / FP4→E4M3 展开 / 先做 W4A8" 的路线已被本轮决策取代：
>
> 1. **当前 v0 只做 W8A8（`fp8xfp8`，E4M3×E4M3 + E8M0）**；W4A8 等底层
>    `tl.dot_scaled` 支持/性能路径明确后再做，现在只预留权重格式接口。
> 2. **规格目标 EP16/EP32**，调试阶段 **EP4/EP8**。
> 3. Triton 算子按可独立调用的模块封装：`metadata`、`dispatch`、
>    `gmm_swiglu_quant`、`gmm2`、`combine`、`finalize`、`input_quant`、`shared`；
>    **W8A8 共享专家提前到 v0 优先支持范围（S≥1，S=0 兼容）**，并做**模块级测试**。
> 4. 本阶段不修改本仓既有 native 路径；新代码仍在独立实验包
>    `experiments/megamoe/python/deep_ep_experimental/megamoe_triton/`。
> 5. **最终成品硬约束（2026-12-21 追加，不可降级）**：最终交付必须是
>    **与本仓 AscendC MegaMoE 融合范围一致的单个 Triton 融合算子**——
>    单次 `forward` 在设备侧**只发射一个融合 kernel**，在一个 kernel 内完成
>    输入准备/量化(if BF16)/路由与计数交换(跨 rank)/Dispatch/共享专家(W8A8，v0 默认支持)/
>    routed GMM1+SwiGLU+MX 量化/routed GMM2/Combine/Unpermute(或 finalize)/
>    stats（若有），不允许最终版用 `metadata/dispatch/gmm1/gmm2/combine/finalize`
>    多 kernel 串联交付。**模块封装和模块级测试只是源码组织、编译内联和调试
>    手段，不是最终产品形态**；多 kernel pipeline 只能用于 M1/M2 调试脚手架，
>    不能作为最终验收/性能交付路径。
> 6. **实现蓝本对齐（2026-12-22 追加）**：Triton 演进目标是**尽量按本仓
>    AscendC URMA 实现来写**：对齐 `ProcessRouted` / `ProcessShared` 的阶段组织、
>    AIC/AIV0/AIV1 角色与循环结构、host-planned `ComputeBatchTask` / 全局 tile
>    ownership、per-tile/per-group/per-token flag/counter 协议、`SyncAll` 位置和
>    stage/helper 命名。Triton 只替换物理执行原语（CATLASS/UB/L1/FIX →
>    `tl.dot_scaled` / `scope` / `sync_block_*` / UDMA 等）；不得以短期性能为由
>    保留与 AscendC 架构相悖的 phase 屏障或 AIV0 串行链。Triton 暂缺的原语必须
>    用等价协议模拟并记录在 `megamoe_triton_known_issues.md`，继续向对齐方案收敛；
>    详见 §4.4 与 `megamoe_triton_vs_ascendc_phase_diff.md` §6–§8。

---

## 0. 一页结论

- **`~/mojo_opset_x` 的价值**：不是一份可以直接拷贝的成品，而是一套已经踩过
  编译器/数值/布局坑的 GMM1 骨架 + 验证脚本。可复用的是：
  N-major scale 布局、双 `tl.dot_scaled` 累加器、grouped `group_list` 走查、
  `compile_hint("dot_pad_only_k")`、确定性 tile 规则、BF16/RNE/±448 clamp
  的量化 epilogue、以及 `torch.library.custom_op` + fake metadata +
  dual-reference/bitwise 测试方法。
- **必须避开的残留问题**：
  1. dev4 当前 `gmm_swiglu_quant.py` 仍带 `@libentry()`，与 perf 报告 v9
     "摘除后 MTE2 流量/指令减半"结论矛盾，也不同于旧分支 `a8e8b06` 的明确注释。
     复用前在目标 950 编译器重新 A/B，默认先不加。
  2. dev4 的 `rows == 0` 返回 `y_scale` 形状是 `(0, ceil(I/64), 2)`，与接口
     文档、fake 和非空路径的 `(0, ceil(I/32))` 不一致；不要复制这个分支。
  3. `group_list` 只校验 dtype/长度，不校验值（单调、非负、末尾==rows）；
     MegaMoE 必须从可信 metadata 产生，且在 CPU 测试中显式校验。
  4. fp32→fp8 cast 的 RNE/饱和行为在仓内探针与报告间存在矛盾记录；
     **保留显式 ±448 clamp**，不要依赖 cast 自动 satfinite。
  5. 非 2 的幂 `BLOCK_N`/`BLOCK_K` 会 fault/UB overflow；`K % 32 == 0`
     是 scale 精确轴前提；连续方向 mask 落在窄 i8 scale tile 上会退化成
     AIV 逐元素；动态 3D mask 可导致 ~4× 退化。
  6. 没有 grid 级 barrier / 跨核片上共享，`atomic_xchg` 原型编译崩溃，
     float atomics 也不符合最终 FP32 归约的确定性契约；**禁止用无同步保证的
     跨阶段自旋 barrier**。但这不豁免最终单 kernel 约束：最终融合 kernel 必须
     按教程/原生模式采用角色分工 + AIC↔AIV block sync + 全局整数计数/flags/
     credits + 跨 rank UDMA 信号来完成跨阶段同步（参考
     `alltoallv-gmm-udma.py`/`gmm-combine-udma.py`/`dispatch-gmm-udma.py`
     和原生 MegaMoE），不是多 launch 串联。
- **W8A8 先行 + W8A8 共享专家优先的收益**：不需要 FP4 展开和额外 2× 权重存储；
  routed 与 shared 的 GMM1/GMM2 都走 `e4m3×e4m3` 原生 `MatMulMxOp` 路径。
  **W8A8 共享专家从后续项提前到 v0 主线**：shared 是每 rank 本地 dense FFN
  （S 个专家对本地 B 个 token 全量计算，不乘路由权、不参与 dispatch/combine、
  不进入 `cumulative_stats`），复用同一套 FP8 GMM1+activation quant/GMM2 内核；
  每专家输出单独 BF16 舍入后在 finalize 里 FP32 相加。W4A8 后续只需增加权重
  格式 provider，dispatch/combine/metadata/finalize/shared 的协议不变。
- **EP16/EP32 的容量结论**：`ep32_bs96`(S=0) 对称缓冲仅约 0.10 GiB；
  `deepseek_v4_pro` P=32 B=4096 约 5.75 GiB（recv 5.25 + scale 0.16 +
  returned 0.33），低于 40 GiB SHMEM 上限；P=32 B=16384、H=7168 时对称
  约 23 GiB，但本地 `gmm2_out` 约 42 GiB 先爆 HBM。因此：
  **EP16/EP32 常用/中等 B 可先用 full-capacity 缓冲打通正确性**，做严格
  容量校验；ring staging 留给大 B/超大配置性能阶段，而不是 v0 的前置复杂度。
- **模块级测试可行且值得做**：
  - host 规划/布局/权重/数值参考：纯 CPU pytest，零设备依赖；
  - `gmm_swiglu_quant`、`gmm2`、`finalize`、`input_quant`：单卡独立 kernel 测试，
    不初始化 SHMEM；
  - `metadata`/`dispatch`/`combine`：每个模块一个独立 `torchrun` 小脚本
    （EP4/EP8，真实 SHMEM UDMA，一次 init/finalize），用 CPU golden 做字节级
    断言；不需要自己 mock SHMEM runtime；
  - 编译器 IR/ABI 单测（ASTSource/MLIR pass，参考
    `triton_dist/test/ascend/api`）可选，用于确认 `dot_scaled` 落原生 MX 和
    signal/quiet 参数，不作为 v0 阻塞项。

---

## 1. `~/mojo_opset_x` 残留开发过程复核

### 1.1 残留物清单与定位

| 类别 | 位置 / 内容 |
|---|---|
| 当前工作树（dev4） | `mojo_opset/kernels/npu_a5_triton/gmm_swiglu_quant.py`（320 行，已含 grouped `group_list` 与 `@libentry()`） |
| 另一分支（npu_kernels_3） | 同类文件在 `rows==0` 分支返回 2D `[0,ceil(I/32)]`；与 dev4 的 3D 返回不一致 |
| 功能/差距报告 | `gmm_swiglu_quant_gap_vs_v2.md`、`gmm_swiglu_quant_ascendc_gap.md` |
| 性能/流水报告 | `gmm_swiglu_quant_perf.md`（含所有版本时间线/消融/Group v1.1-v1.2）、`gmm_swiglu_quant_mte2_asm_report.md`、`fused_gmm_perf.md` |
| 早期融合设计 | `swiglu_gated_mlp_fusion.md`、`swiglu_gated_mlp_perf.md` |
| 探针脚本 | `scripts/gmm_swiglu_quant_{cast,rint,ir,tile,mask_ablate,raw3d,rawpair,stage4,vecbound_ablate,...}.py`、`scripts/gmm_prod_no_libentry.py`、`scripts/gmm_scale_fetch_probe.py`、`scripts/gmm_swiglu_quant_perf_report.py` 等 |
| 历史分支/提交 | `local` 分支 `a8e8b06` 含 "Removed @libentry" 注释；`dev4` 最终 `e7324e7` 是含 grouped 的重写版，但重新带有 `@libentry()`；`b5bec60` 是 stash |

### 1.2 值得保留/复用的经验

1. **Scale 布局必须 N-major**：`weight_scale [E, N, K/32]` 与
   `tl.dot_scaled` 的 rhs_scale `[BN, BK//32]` 同构；`[K/32, N]` k-major
   在 kernel 里跨步 gather+转置，AIV vec 会饱和（大档 9.5 ms 级差距）。
   MegaMoE 的 `prepare_weights_triton` 必须直接生成 N-major uint8 scale，
   forward 内不做 scale transpose / permute / gather。
2. **双 `tl.dot_scaled` 累加器**：GMM1 的 gate/up 共享同一个 x tile，
   一次加载、两个累加器、SwiGLU/量化 epilogue 自动派发到 vector 核；
   已验证 950 自动混合 CV，无需手写 `scope`。
3. **分组写法**：flat m-block + `group_list` cumsum 走查、`while` 早退
   （该 build 不支持 `break`），`m_blocks_upper_bound =
   min(rows, cdiv(rows,BM)+E-1)`，避免稀疏 decode 的 O(E) 空扫描
   （routed decode 2.19× 提升）。
4. **确定性 tile 规则**：BM cap 128（受融合量化 epilogue UB 约束）、
   BN 2 的幂且 ≥32/建议 128、BK 2 的幂且整除 K、L1/2 预算
   `per_k = align32(BM) + 2*align32(BN)`、decode/rows_eff 规则；
   不能照搬为 autotune 爆炸，先按规则实现，实测后再调档。
5. **epilogue 数值细节**：
   - 量化前 BF16 round-trip（`s.to(bf16).to(fp32)`）与参考的 V3 数值对齐；
   - `e = floor(log2(amax)) - 8`，零块 `-127`，`e = max(e, -127)`，
     OCP no-carry（不向上取整），量化前显式 `clamp(-448, 448)`；
   - `tl.sigmoid` / `tl.floor` / `tl.log2` 在 gmm_swiglu 路径可用；
   - `group_list` 空组（相邻相等）会跳过，不产生空 tile。
6. **性能经验**：
   - `@libentry()` 曾导致 MTE2 指令与 GM→L1 字节全量翻倍
     （4096-6144-12288、BK512：9.977→4.989 GB，7900→15800 instr/core，
     L2-warm 1460→3000 µs）；复用前必须 A/B。
   - MTE2 行取整：b8 行最小 128B、b16 行最小 256B；BN=64 的权重行会
     浪费带宽（thin group 512tok 档 2× padding），MegaMoE 的 GMM tile
     应尽量 BN≥128；scale 窄行也有取整/事件开销，K 大时 BK=512 可减半
     scale load 事件（但需按 shape 实测）。
   - `compile_hint(x_tile, "dot_pad_only_k")` 在 grouped 档实测
     1.04-1.25× 提升（decode 1.25×、full batch 1.12-1.23×）；可保留，
     但先确认目标构建支持。
   - kernel 指令/MTE2 碎片、单窗口 L1、CALL 型 mmad 等剩余 ~1.7-2×
     差距是平台 codegen 项，不要把这些当作本仓算法问题或承诺性能指标。
7. **测试方法**：
   - `torch.library.custom_op` + `register_fake`，用 `opcheck` 检查
     fake metadata / contiguous 输出；
   - dual oracle：FP32 dequant oracle + dequantized 误差上界；
   - bitwise repeatability（两次运行逐字节比）；
   - `compile_hook`/IR probe 检查 dot_scaled 是否落原生 MX。
   注意 mojo 的容差非常宽（`_QUANT_STEP_BOUND=82`），MegaMoE 必须用本仓
   `golden.py::compare` + 更严格的模块级边界断言，不能直接照搬阈值。

### 1.3 必须显式规避的残留问题

| 问题 | 证据 | 对 MegaMoE 的处理 |
|---|---|---|
| **`@libentry()` 回退/矛盾** | dev4 当前文件 line 77 仍有 `@libentry()`；perf 报告 v9 与 `scripts/gmm_prod_no_libentry.py` 证明它使 MTE2 字节/指令翻倍；`a8e8b06` 明确注释已摘除 | 新 Triton kernel **默认不加**；若目标编译/运行需要 libentry，先写受控 A/B（Memory 计数器 + L2-warm kernel 时长），确认无 2× 后再用 |
| **M=0 输出 shape 不一致** | dev4 `gmm_swiglu_quant.py:251` 返回 `(0, ceil(I/64), 2)`；接口/fake/非空路径为 `(0, ceil(I/32))` | 统一 N-major 2D `[0, ceil(I/32)]`；加 CPU 形状单测 |
| **group_list 值未校验** | dev4 只检查 `group_list.dtype==int64 and numel()==e`（line 222）；gap 报告 P0 指出非法值会静默错算 | metadata 生成后保证单调/非负/末尾==rows；CPU planner 单测；可选 debug 模式 host `.cpu()` 校验，不进热路径 |
| **cast 饱和行为记录矛盾** | `gmm_swiglu_quant_cast_probe.py` 期望 449/500→0x7E 并打印 "RTNE + satfinite"；但 gap/perf 报告称 >=464 会落 NaN 码位，生产代码 line 176 保留显式 clamp | **必须保留 `tl.minimum(tl.maximum(q,-448),448)`**；不要省成裸 `.to(fp8)`；上 950 后重跑 cast probe 确认 RNE/NaN/饱和 |
| **非 2 幂 tile / UB** | `tile_probe`：BK=96、BN=160 等非 2 幂 scale 范围 fault；`rows_eff` 非 2 幂 BM 在 BN=128 时量化 epilogue UB overflow；MegaMoE GMM1 还有 BF16 round + 可选 route_w，UB 更紧 | `BLOCK_N/BLOCK_K` 取 2 的幂；grouped 路径 `BM` 也取 2 的幂（16/32/64/128）；先编译试 `(BM=128,BN=128,BK=256)`，UB overflow 时优先降 BM 或 BN，不要用非 2 幂 |
| **K 轴 mask / 动态 3D mask 退化** | gap 报告 G2/G3：8B 窄 scale 的连续 k 轴 mask 使整载逐元素（+5.4ms）；动态 3D mask 66.7 vs 15.9ms；现产要求 `K%32==0`，BLOCK_K 取 pow2 因子精确整除 K | MegaMoE 形状 H/I 本身要求 32 对齐，`prepare` 拒绝不满足；GMM kernel 不引入 K 轴 mask，只保留 m/n 行 mask；若必须支持 K 尾块，用编译期特化/显式 padding，不在热路径动态 mask |
| **`libdevice.rint` 崩溃** | `gmm_swiglu_quant_rint_probe.py` 记录 `tl.extra.cann.libdevice.rint` 打挂 AIC | 不使用 libdevice.rint；用 `.to(tl.bfloat16).to(tl.float32)` 做 BF16 RNE；fp32→fp8 直接 `.to()` + 显式 clamp，但先在目标构建验证 |
| **`break`/grid/扫描限制** | perf 报告：本 build AST 不支持 `break`；group v1 routed decode 的 O(E) scalar 走查曾使 647→295µs 修复 | 用 `while` 提前退出；grid 上界收紧；MegaMoE L≤128，但可用预先算好的 group offsets/表进一步降 scalar 开销 |
| **clamp 语义差异** | gmm_swiglu 用 `swiglu_limit=0` 表示**禁用**；MegaMoE 用 `activation_clamp=None` 表示 `FP32_MAX`，`0` 是**合法 clamp** | host 端 `normalize_clamp(None)->FLT_MAX` 后传入；只有 `None` 可代 `CLAMP_DISABLED`，`0.0` 必须走 clamp 分支；不要复用 `limit>0` 的 if 判断 |
| **精度/数据契约差异** | mojo 只测 quantized dequant 误差（82 步）；MegaMoE 要求 GMM1 输出 BF16 舍入、GMM2 输出 BF16 舍入、type1 乘权位置、共享专家 FP32 求和后单次 BF16 | 在骨架中显式插入 GMM1/GMM2 BF16 round-trip；type1 在 SwiGLU 后/量化前乘；finalize FP32 sum 后一次 bf16 |
| **无 grid barrier / 确定性约束** | `swiglu_gated_mlp_fusion.md` 实验：普通 store 自旋 barrier 读到陈旧数据；`atomic_xchg` MLIR 编译崩溃；float atomics 破坏确定性 | 禁止用无同步保证的 grid barrier/float atomics；但最终单融合 kernel 内仍需用角色分工 + AIC/AIV `sync_block_*` + 全局整数 flags/counters/credits + UDMA 信号实现跨阶段同步（M2.5 主要难点/风险）；调试阶段可用多 kernel 验证子阶段语义，最终必须单 kernel；finalize 按 token 固定 K 顺序 FP32 累加 |

### 1.4 推荐复用方式

- 以 `npu_a5_triton/gmm_swiglu_quant.py` 的 **grouped kernel 主体**（双 dot、
  `group_list`、N-major scale、tile 规则）为蓝本，新建
  `megamoe_triton/modules/gmm_swiglu_quant.py`，做以下改造：
  1. 去掉/重验 `@libentry`；
  2. `HAS_LIMIT` 改为 `CLAMP_DISABLED`（仅 `None`），`limit` runtime float
     （`do_not_specialize`）；
  3. 在 `act/lin` 后显式 BF16 round-trip 再做 clamp/SwiGLU；
  4. `route_w` 可选，`EARLY_ROUTE_WEIGHT` constexpr，仅 type1 加载并乘；
  5. 输出 scale 统一 `[M, ceil(I/32)]` 2D（含 M=0）；
  6. 输入权重固定 prepared `[L,K,N]` FP8 与 `[L,N,K/32]` uint8；
     所有 expert 偏移用 int64；
  7. 增加 CPU/单卡模块测试入口，不复用 mojo 的测试阈值。
- **不要**直接拷贝 dev4 的 `rows==0` 分支和 `group_list` 校验。

---

## 2. W8A8 先行设计

### 2.1 范围裁剪（v0 最小可交付）

| 特性 | v0（本轮） | 后续 |
|---|---|---|
| 路由专家权重 | **W8A8 E4M3 + E8M0** | W4A8（等底层支持） |
| 共享专家 | **W8A8 E4M3 + E8M0，v0 优先支持**；先 S=1、再 S>1/独立 `I_s`（`S=0` 兼容） | W4A8 shared / 与 routed 并行重叠优化 |
| 路由权重位置 | 先 `topk_weights_type=0`（EP32 原生也要求 0） | `type=1` 作为独立单测/模块开关 |
| 输入 | 先 FP8 `x + x_sf`（默认 buffer 路径），保留 `input_quant` 模块 | BF16 `x` 量化输入 |
| `activation_clamp` | 支持 `None/0/非负`，按参考归一化 | 性能调优 |
| EP size | 调试 P=4/8；验收 P=16/32 | P>32/层级 EP32 专用优化 |
| 通信 | UDMA cross-rank + MTE/local self，单 QP/peer 起步 | 多 QP/层级路由/ring |
| 融合 | **调试脚手架可拆 kernel 做模块测试；最终成品必须是单融合 kernel**（单次 forward 1 个 device launch，融合范围对齐 AscendC） | 角色并行/Dispatch-GMM/GMM-Combine 融合在单 kernel 内实现并调优 |
| timer/graph/动态权重更新 | 不做 | 接入产品 API 时再做 |

> 说明：现有 `megamoe/api.py::SymmBuffer` 对 `fp8xfp8`、URMA、EP32、
> shared 有 native 专属门禁（URMA 只允许 EP4/8/16 W4A8；EP32 只允许 W4A8；
> native 的 `fp8xfp8` 当前拒绝 shared）。**这是当前 native 产品门禁，不是
> Triton v0 的范围限制**：独立 `megamoe_triton` v0 必须优先支持 W8A8 shared，
> 不复用这些门禁，也不复用 native `transform_weights_for_mega_moe` 的 NZ/
> interleave 输出；后续接入公开 `SymmBuffer(backend="triton")` 时只为 triton
> 分支放宽 W8A8+shared 校验并补测试，保持 native W4A8 路径与现有断言不变。

### 2.2 权重准备契约（W8A8）

输入原始 ND 权重（本仓参考格式）：

| 投影 | raw data | raw scale |
|---|---|---|
| GMM1 | `[L, 2I, H]` `float8_e4m3fn` | `[L, 2I, H/64, 2]` 或 int16 `[L,2I,H/64]` / int32 `[L,2I,H/128]` E8M0 字节 |
| GMM2 | `[L, H, I]` `float8_e4m3fn` | `[L, H, I/64, 2]` 等 |

`prepare_weights_triton` 输出（一次性离线准备，forward 只读）：

| 张量 | 形状 | dtype | 说明 |
|---|---|---|---|
| `w1_data` | `[L, H, 2I]` | E4M3 | 由 `[L,2I,H]` 转置（K=H，N=2I；前 I 列 gate、后 I 列 up） |
| `w1_scale` | `[L, 2I, H/32]` | uint8 | 字节 view reshape，N-major，禁止数值转换 |
| `w2_data` | `[L, I, H]` | E4M3 | 由 `[L,H,I]` 转置（K=I，N=H） |
| `w2_scale` | `[L, H, I/32]` | uint8 | 字节 view reshape |
| `shared_w1_data` | `[S, H, 2I_s]` | E4M3 | 由 2D `[2I_s,H]`（S=1）或 3D `[S,2I_s,H]` 转置；前 `I_s` 列 gate、后 `I_s` 列 up |
| `shared_w1_scale` | `[S, 2I_s, H/32]` | uint8 | N-major；原 `[S,2I_s,H/64,2]` 字节 view reshape |
| `shared_w2_data` | `[S, I_s, H]` | E4M3 | 由 `[S,H,I_s]` 转置（K=I_s，N=H） |
| `shared_w2_scale` | `[S, H, I_s/32]` | uint8 | N-major；字节 view reshape |

约束与校验：

- `H % 64 == 0`、`I % 128 == 0`（现有 API 对齐），且 `K%32==0` 保证
  scale k 轴精确；`E % P == 0`、L≤128。共享 `S>=1` 时 `H` 与 routed 共用，
  `I_s` 可独立（沿用现有 `shared_intermediate_hidden` 语义，建议先支持
  `I_s % 128 == 0` 的 API 对齐值，再覆盖小尾块测试）；2D shared 权重归一化为
  `[1,...]`，同时支持 `S>1`。
- 所有 scale 只按字节 reinterpret（`int16/int32/uint8/e8m0` → uint8），
  不做浮点/数值 cast；`npu_format_cast` 的 NZ 权重不能进入此路径。
- raw 权重视图/非连续处理：明确要求 contiguous 或一次性 `.contiguous()`；
  权重 owner 缓存 prepared 结果，禁止原地修改（可加 version 校验）。
- **为 W4A8 留接口**：定义 `PreparedWeights`（含 `format: "fp8" | "fp4_expanded_fp8" | ...`
  与 data/scale 表），GMM kernel v0 只接受 E4M3 prepared operands。
  W4A8 落地时：
  - 先加 `fp4_expanded_fp8` provider（`reference.expand_fp4_to_fp8` 逐字节校验），
    dispatch/combine/finalize/GMM kernel 完全不变；
  - 等 `triton-ascend` 原生混合 MX 支持/性能可用，再加独立 kernel variant，
    按 `format` 分派，不改通信模块。
- CPU 单测：对 `reference.make_weights(native_fp8=True)` 同时覆盖 routed
  与 shared 的 raw int16/int32 scale 视图；检查 `prepare` 后与
  `unpack_weight(fp8=True)` 数值一致；验证 routed `w1/w2` 以及 shared
  `shared_w1/shared_w2` 转置后的矩阵乘结果与原始语义一致（CPU float 模拟），
  覆盖 S=1 2D、S>1 3D、独立 `I_s`、非法形状。W4A8 接口预留测试用
  `expand_fp4_to_fp8` 做辅助 oracle，不阻塞 v0。

### 2.3 GMM1/GMM2 数值改造要点

`gmm_swiglu_quant` 模块**不是**直接返回 mojo 的 `(y_fp8, y_scale)` 就完事，
必须按本仓 `reference.py::expert_forward`：

```text
C1 = bf16(x @ W1^T)                     # acc_act/acc_lin 先 BF16 round-trip → fp32
gate, up = split(C1, 2, -1)
gate = min(gate, C)                     # C = clamp; None -> FP32_MAX；0 合法
up   = clip(up, -C, C)
a = gate * sigmoid(gate) * up           # 或显式 gate/(1+exp(clip(-gate,-80,80)))*up
if type1: a = a * route_w[:,None]       # 仅 type1；在 BF16/量化前
a_bf = bf16(a)                          # 再量化前 BF16 舍入
(y_fp8, y_scale) = MXFP8_quant_block32(a_bf)
z = bf16(y_fp8_dequant @ W2^T)          # GMM2 输出必须 BF16 舍入
```

- **GMM1 epilogue**：
  - `act = acc_act.to(tl.bfloat16).to(tl.float32)`，
    `lin = acc_lin.to(tl.bfloat16).to(tl.float32)`；
  - `CLAMP_DISABLED` 仅当 `activation_clamp is None`；否则 runtime `limit`
    参与 `min/max`；
  - SwiGLU 建议先用参考公式显式实现（`exp(clip(-gate,-80,80))`），
    与 `tl.sigmoid` 做 950 精度 A/B；注意极端 gate 的溢出；
  - type1 的 `route_w` 来自接收行布局，和当前行 `offs_m` 同行对齐；
  - 行/列 mask：`n_mask` 的尾列在 MX amax 前置 0；
    `y_scale` 存到 `[total_rows, ceil(I/32)]` 2D；
  - 空专家/空组跳过；`total_rows` 可为 0，返回正确空张量形状。
- **GMM2 模块**：独立 `gmm2` grouped kernel，同样 `tl.dot_scaled`
  `e4m3×e4m3`，输出直接 BF16 写入 `[total_rows,H]`；不做 SwiGLU/quant。
  它和 GMM1 共用 tile/group 遍历辅助函数，但 epilogue 和 UB 预算不同，
  可单独选更大的 BM/BN（例如 GMM2 无量化 epilogue，BM 可能放宽到 256，
  但先以编译/UB 实测为准）。
- **tile 选择**：v0 直接复用 gmm tile 规则，但为了 MegaMoE 形状固定且
  H/I 对齐，建议 host 预先按 `L`/平均行数选择并缓存：
  - `BM` = 2 的幂，`min(next_pow2(max(rows_per_expert,1)), 128)`
    （小行 decode 16，常规 64/128；若 UB overflow 降档）；
  - `BN` = 2 的幂，`min(next_pow2(I), 128)`，不低于 64，优先 128
    以满足权重行 128B 取整；
  - `BK` = 2 的幂且整除 K（H/I），按 L1 预算
    `per_k = align32(BM)+2*align32(BN)`，并考虑 K 大时 BK=512 的
    scale load 收益（先在 950 实测）；
  - `compile_hint(x_tile,"dot_pad_only_k")` 可选保留；
  - `do_not_specialize` 覆盖 `M,N,K,HALF_N,NUM_GROUPS,limit` 等动态参数，
    避免 B/clamp 触发重编译。
- **W8A8 IR 验证**：在 950 环境用 `TRITON_KERNEL_DUMP=1` 或 mojo 的
  `ir_probe.py` 风格，确认 `tl.dot_scaled(..., "e4m3", ..., "e4m3")`
  落到 `hfusion::MatMulMxOp`/`MMAD_MX.e4m3e4m3`，未退化 BF16 分解。

---

## 3. 模块封装设计

### 3.1 目录与职责

```text
experiments/megamoe/python/deep_ep_experimental/megamoe_triton/
├── __init__.py
├── config.py            # TritonPlanConfig: P,L,H,I,K,E,S,mma_type,B_cap,... + 容量/对齐校验
├── buffer.py            # TritonSymmBuffer: SHMEM 会话唯一 owner、对称/本地 workspace、epoch/stream/生命周期
├── weights.py           # prepare_weights_triton + PreparedWeights(格式抽象；v0=FP8)
├── layout.py            # 纯 host 布局/路由规划（CPU 可测）：count matrix、桶偏移、scatter_map、expert/source offsets
├── modules/
│   ├── __init__.py
│   ├── metadata.py      # MetadataModule: device count exchange / offsets 生成；也导出 CPU golden
│   ├── dispatch.py      # DispatchModule: pack + UDMA/MTE self + ready signals
│   ├── gmm_swiglu_quant.py  # GMM1: grouped dot_scaled + BF16 + clamp/SwiGLU + MX quant
│   ├── gmm2.py          # GMM2: grouped dot_scaled → BF16
│   ├── combine.py       # CombineModule: gmm2_out → returned + completion signals
│   ├── finalize.py      # FinalizeModule: returned×route_w(FP32) + shared + stats → BF16 y
│   ├── input_quant.py   # BF16 x → MXFP8（先做单卡模块，可后接入 dispatch）
│   └── shared.py        # v0 优先：W8A8 共享专家 dense GMM1+SwiGLU+quant+GMM2（S loop，独立 I_s）
├── pipeline.py          # TritonMegaMoEPlan: 最终入口只发射 1 个融合 kernel；调试模式可编排多模块
└── api.py               # mega_moe_triton / fp8_mega_moe_triton 兼容包装
```

### 3.2 模块边界与调用契约

**通用原则**：

- 每个模块 = `Plan`/配置对象（host 预计算校验、tile 参数、workspace 切片）
  + `run(...)` 启动 Triton kernel；**显式传入输入/输出/workspace 视图**，
  不依赖全局隐式状态（SHMEM session 仅由 buffer/runtime 持有）。
- 通信模块只依赖 `libshmem_device`/`dl`；计算模块不依赖 SHMEM，可直接单卡测试。
- 所有设备张量 shape/stride 在 host 校验一次；模块内部不 `.contiguous()`
  隐式拷贝热路径数据（prepared 权重或输入先在 host 层处理）。
- workspace 采用命名切片/数据类，pipeline 统一分配；模块测试可构造小 buffer。
- **模块封装的最终形态**：模块的算法逻辑要以 `@triton.jit` 设备端 helper/
  `tl.constexpr` 分支/代码生成片段组织，能够被**同一个融合 kernel** 内联调用；
  不要为每个模块保留独立的最终快路径 kernel 入口。单独 kernel 的模块 wrapper
  只用于 M1/M2 单测/精度定位；最终 `FusedMegaMoE` 入口只发射一个融合 kernel。

**各模块职责**：

| 模块 | 输入 | 输出/副作用 | 独立测试方式 |
|---|---|---|---|
| `metadata` | `topk_idx`、rank/P/L/K、对称 count matrix 区、flags | `count_matrix`, `recv_counts`, `expert_offsets[L+1]`, `source_offsets[L,P]`, `send_bucket_offsets[P,L]`, `scatter_map[B*K]`, `bucket_routes`/`route_pos`；epoch ready | CPU 规划单测 + EP4/8 设备 count exchange 对拍 |
| `dispatch` | `x/x_sf`（FP8）、可选 `route_w`、metadata、packed staging；对称 `recv_x/recv_sf/recv_w` | 按 `(dst,le)` 写入接收布局，发 ready signal；self 用本地 MTE；epoch 单调；可拆 pack/send 或单 kernel | 注入 CPU 预计算 metadata，EP4/8 dispatch-only 字节级 golden |
| `gmm_swiglu_quant` | `recv_x [R,H]` E4M3、`recv_sf [R,H/32]`、`w1 [L,H,2I]`、`w1_scale [L,2I,H/32]`、`expert_offsets`、可选 `recv_w [R]`、clamp | `act_fp8 [R,I]`、`act_sf [R,I/32]`；支持 E=1/多组/空组、clamp None/0/C、type0/1 | 单卡 E=1/多组/空组 vs `reference.expert_forward` 中间值；IR/精度/重复性 |
| `gmm2` | `act_fp8/act_sf`、`w2 [L,I,H]`、`w2_scale [L,H,I/32]`、`expert_offsets` | `gmm2_out [R,H]` BF16；BF16 舍入 | 单卡 vs `reference` GMM2；可复用 grouped dot 辅助 |
| `combine` | `gmm2_out [R,H]`、metadata（接收布局→源桶偏移）、对称 `returned [B_cap*K,H]` | UDMA/MTE 写回各源 `returned` 对应桶，发 completion signal；不等待 | 构造确定性 `gmm2_out`，EP4/8 检查 returned 位置/字节 |
| `finalize` | `returned`、`scatter_map`、`topk_weights`、可选 `shared_out`、可选 stats | `y [B,H]` BF16（全 FP32 累加后一次 BF16）；若 type0 乘权；`cumulative_stats += counts` | 单卡 synthetic returned，验证累加顺序、BF16 边界、负数/零权、stats |
| `input_quant` | BF16 `x [B,H]` | `x_fp8 [B,H]` + `x_sf [B,H/32]` | 单卡 vs `reference.quantize_input`（scale 字节 + FP8 码字/RNE 边界） |
| `shared` | 本地 `x_fp8/x_sf [B,H]`、`shared_w1 [S,H,2I_s]`、`shared_w1_scale [S,2I_s,H/32]`、`shared_w2 [S,I_s,H]`、`shared_w2_scale [S,H,I_s/32]` | `shared_out [S,B,H]` BF16（每专家单独 BF16 舍入；不乘路由权；不写 stats）；input 与 routed 共用同一量化结果 | 单卡 vs `reference.expert_forward` 的 shared 路径；S=1/多 S 合并、2D/3D、独立 `I_s`、clamp、repeatability；与 finalize FP32 相加对拍 |

`pipeline.py` 调试模式可按顺序跑
`metadata -> (input_quant) -> dispatch -> gmm1 -> gmm2 + shared -> combine + finalize`
（shared 与 routed 的 GMM 并行或按资源切分），但**最终验收/交付必须是单融合
kernel**：在一个 `triton.jit` 混合 CV kernel 内按角色并行完成输入准备/route/
count exchange/dispatch/shared W8A8 dense GMM/routed GMM1+SwiGLU+MX quant/
routed GMM2/combine/unpermute/finalize/stats，用 block sync + 全局整数 flags/
counters/credits + UDMA/notify-wait 做时序控制（参考教程的 fused kernel 模式）。
模块级独立 kernel 仅用于模块级单测与中间结果对拍。

### 3.4 最终形态硬约束：单个 Triton 融合算子（与 AscendC 融合范围一致）

**为什么必须单 kernel**：

- 本仓 native AscendC MegaMoE 是单 kernel 融合算子：`csrc/jit/mega_moe_jit.cpp`
  生成并发射单个 `__global__ __mix__(1, 2) void mega_moe_jit` /
  `mega_moe_urma_jit`；`mega_moe_entry.hpp` 在同一个 kernel 内调用一次
  `op.Process()`；`mega_moe_wave_a8w8.hpp::Process()` / `mega_moe_arch35.hpp`
  在一个 `Process()` 中顺序/流水完成 input prepare（token quant、route mask、
  workspace reset、shared input prepare）、GMM 流水（shared/routed GMM1 +
  activation SwiGLU + MX quant、GMM2、combine）、cross-rank output sync、
  unpermute/finalize。URMA entry 注释也明确 "one kernel"。
- `csrc/forward.cpp` 每次 forward 只调用一次 `launch_kernel`；
  `kernel_launch.cpp` 每次走一个 JIT kernel。没有"每阶段一次 launch"的产品路径。
- 因此 Triton 最终交付必须满足：
  1. **单次 forward 只发射 1 个 device kernel**（profiler/trace 中本算子只出现
     一个 kernel event；不得有隐藏的 PyTorch/torch_npu 计算或额外 Triton launch）。
  2. **融合范围对齐**：一个 kernel 内覆盖 input prepare（含 BF16→FP8 quant 若启用）、
     路由/count exchange、token dispatch（UDMA/MTE self）、**W8A8 shared expert
     （v0 默认支持，S≥0）**、routed GMM1+SwiGLU+MX quant、routed GMM2、combine、
     unpermute/finalize（含 type0/type1 权重、shared 相加、stats 累加）。
  3. **内部同步约束**：用 AIC/AIV scope、`sync_block_*` / 角色分工、
     全局整数计数器/flags/credit、UDMA `putmem_nbi`+`quiet`+signal、`dl.wait`
     +`consume_token` 等受支持机制；禁止普通 store 的跨核自旋 barrier
     （旧数据可见性无保证）、`atomic_xchg`（MLIR 崩溃）、浮点 atomics
     （破坏确定性/数值契约）。
  4. **测试/调试豁免仅限模块级**：M1/M2 的单模块 kernel 和 multi-kernel pipeline
     用于定位精度/布局/通信问题；M3 最终验收必须先通过"单 kernel launch 数检查"
     和"单 kernel 下与 golden 对比"，multi-kernel 版本不能进入交付/性能对比。
  5. **W4A8/后续演进**：新增 feature 也必须并入同一融合 kernel（或其
     constexpr 特化版本），不能回退为多 kernel 串联；如果单 kernel 因编译器
     限制暂时无法实现，需要明确记录 blocker/向平台提需求，而不是把多 kernel
     当最终完成品。W8A8 shared 已属于 v0 必选融合范围，不是后续可选 feature。

### 3.3 SHMEM/对称缓冲注意

- 独立模块的 Python `shmem` 会话是进程级单例：同一进程**不要**在
  `deep_ep._native` 已持有 SHMEM 会话时再 `aclshmem_init`；测试脚本单独进程。
- 对称分配 `count_matrix`、`recv_x/sf/w`、`returned`、signal slots 等；
  all ranks 同形同大小、2MiB 对齐、collective create/free；普通中间
  `packed_*`、`act_*`、`gmm2_out`、stats/plan 放本地 GM（UDMA 源可用普通 GM，
  目标必须对称）。
- signal 槽沿用主报告约束：64B/256B 对齐、单写者、epoch 单调 set、
  wait 后 `consume_token`、`quiet_lowlevel` 匹配 transport/QP、
  UDMA 不能 self、`UDMA_MAX_BYTES=256MiB` 分块。

---

## 4. EP 规模、容量与 Plan 优化

### 4.1 目标规模与配置

- **调试**：P=4/8（单机优先），用小配置 `smoke` 类形状
  `H=1024,I=256,E=8,K=2,S=0,B=1/17/96`（注意 `min(K,L)`，P=8时 L=1）。
- **验收**：P=16/32。
  - P=32 小 B 参考 `ep32_bs96` 形状：`H=5120,I=2304,E=416,K=6`；
    原 JSON 为 W4A8 + S=1，v0 需派生 **W8A8 + S=1** 配置，同时回归 S=0；
    `ep32_bs96` 的共享专家形状/独立 `I_s`（若配置有）要在 shared 测试覆盖。
  - P=16/32 大配置参考 `deepseek_v4_pro`（S=0）与 `deepseek_v4_pro_shared1`
    （S=1）：`H=7168,I=3072,E=384,K=6`，B 先用 96/256/1024，4096 在容量
    检查通过后跑；W8A8 shared 优先路径需覆盖 S=1（及至少一个独立 `I_s` 用例）。
- 多机/拓扑：P=16/32 可能跨节点；用 `torchrun`/`StoreGroup` rank-major，
  UDMA 跨节点不依赖 MTE；`ranks_per_node`/`LOCAL_WORLD_SIZE` 参与角色
  调度与连通性校验。不要假设 P≤单机卡数。

### 4.2 容量核算（精确 `Rmax = P * B_cap * min(K,L)`）

| 配置 | P, L, B_cap, H, I | Rmax | recv_x (GiB) | sym≈recv+sf+w+returned (GiB) | 本地 gmm2_out (GiB) | 结论 |
|---|---|---:|---:|---:|---:|---|
| `ep32_bs96` S=0 | 32,13,96,5120,2304 | 18,432 | 0.09 | **0.10** | 0.18 | v0 直接 full buffer |
| `deepseek_v4_pro` P16 B4096 | 16,24,4096,7168,3072 | 393,216 | 2.62 | **3.04** | 5.25 | 可行 |
| `deepseek_v4_pro` P32 B4096 | 32,12,4096,7168,3072 | 786,432 | 5.25 | **5.75** | 10.50 | 可行（注意 HBM） |
| `deepseek_v4_1` P32 B16384 | 32,12,16384,5120,2304 | 3,145,728 | 15.00 | **16.42** | 30.00 | 对称<40G，但本地/HBM 风险 |
| `deepseek_v4_pro` P32 B16384 | 32,12,16384,7168,3072 | 3,145,728 | 21.00 | **22.98** | 42.00 | 本地 gmm2_out 超 40G，需流式/降 B |

- **优化点**：原报告按 EP64 最坏 32GB 例子要求 v0 就上 ring；目标改为
  EP16/32 后，常用 B 的 full-capacity 对称缓冲远低于 40GB。因此 v0
  采用 **full buffer + 严格容量校验**（同时估算本地 GM/HBM 峰值并
  拒绝超限），**不把 ring/credit 作为正确性前置**；达到大 B/大配置边界后
  再做 ring staging（接口已按模块隔离，后续只替换 dispatch/combine 实现）。
- 容量校验必须计算：对称区（recv_x, recv_sf, recv_w(type1), returned,
  count matrix/flags）≤40GiB；本地区（packed_*、act_fp8/sf、gmm2_out、
  `shared_out [S,B,H] BF16`、shared activation、shared weights）给出估算/
  警告，避免 HBM OOM；所有 rank 同配置校验。shared 对对称区无影响（本地
  计算/本地相加），但 `shared_out` 与 shared 权重（每 rank `S*(3*I_s*H)` 字节
  FP8 + scale）需要计入本地预算；示例 H=7168,I_s=3072,S=1：shared_out B=4096
  约 56 MiB，shared weight 约 63 MiB，均远小于 routed/gmm2 占用。

### 4.3 Plan 执行路线（优化后的里程碑）

> **约束提醒**：M1/M2 的独立模块 kernel 与 multi-kernel pipeline 只作为
> 调试/模块级验证脚手架；**最终交付门禁在 M3：单次 forward 单融合 kernel，
> 融合范围对齐 AscendC（见 §3.4），multi-kernel 版本不算完成**。

**M0：CPU 基线（无需 NPU，可立即做）**

1. 建独立包与 `config.py`/`layout.py`/`weights.py`：
   - W8A8 `prepare_weights_triton` + `PreparedWeights(format="fp8")`
     + 容器/形状/scale byte-view 校验；预留 W4A8 格式字段；
   - CPU layout planner：count matrix、`recv_expert_offsets`、
     `source_offsets`、`send_bucket_offsets`、`scatter_map`、`bucket_routes`；
   - CPU oracle：`gmm1_reference`/`gmm2_reference`/finalize/quant。
2. CPU pytest：
   - 权重布局/数值/字节测试；规模/对齐/非法输入校验；
   - balanced/random/skewed/空专家/B=1/重复路由槽?（契约无重复）等
     layout 不变量（offset 连续、scatter_map 双射、returned 映射一致）；
   - 模块接口/假输出 shape 校验（含 M=0）、clamp/type1 数值 oracle。
3. 明确模块 API 和测试入口；更新/固定主报告与本文档。

**M1：单卡计算模块（NPU，无 SHMEM）**

1. `input_quant`（如先做 FP8 输入可后置，但实现简单）：
   BF16→MXFP8，vs `reference.quantize_input`；检查零块 scale=0、
   E4M3 RNE/±448 clamp/NaN、BF16 先舍入；scale 字节逐字节一致。
2. `gmm_swiglu_quant` W8A8 grouped：
   - 覆盖 E=1、多专家、空组、尾行/尾列、clamp None/0/10、
     type0；type1 作为模块开关单测；
   - 与 `reference.expert_forward` 的 GMM1/SwiGLU/量化中间结果对齐；
     `y_scale` 2D 形状；check `dot_scaled` 落原生 MX IR；
   - 测试 repeatability bitwise；记录 tile/UB 结果（先默认无 `@libentry`）。
3. `gmm2` grouped dot_scaled → BF16：vs `bf16(dequant(act)@W2.T)`，
   覆盖空组/尾行/重复调用。
4. `shared` 模块（**v0 优先**）：W8A8 dense shared expert
   - 输入 `x_fp8/x_sf` 与 routed 共用（BF16 x 时同一份 input_quant）；
   - `shared_w1/shared_w2` E4M3 + N-major E8M0；覆盖 S=1（2D 权重归一化）与
     S>1、独立 `I_s`、clamp None/0/10、repeatability；不乘路由权、不写 stats；
   - 对照 `reference.expert_forward`（shared fixture 使用 native_fp8 权重）
     及 shared_out 每个专家单独 BF16 舍入后转 FP32；
   - `dot_scaled` 落原生 MX；M=0/B=1/尾块测试与 routed 共用 helper。
5. `finalize`（+optional stats）：synthetic returned + shared_out，
   验证 FP32 累加顺序、type0 乘权、单次 BF16、negative/zero weight、
   stats 累加；B=1/17/96；硬件 H=1024/5120/7168 列块；S=0/1/多共享舍入对比。
6. **验收**：单卡测试清单全绿，且 GMM1/GMM2/shared 与参考误差在阈值内；
   不要求启动分布式。

**M2：分布式通信模块（NPU+SHMEM，调试 EP4/EP8）**

1. `metadata` 模块：count exchange + offsets；CPU 预计算 plan 作 golden，
   EP4/8 所有 rank 逐元素相等；覆盖空桶/稀疏/skewed/重复调用 epoch。
2. `dispatch` 模块（注入 metadata）：
   - 先 full-buffer 直接发送（pack→UDMA/MTE self→quiet→ready signal）；
   - EP4/8，P=4/8，小 H/I/B；检查每个 rank `recv_x/sf/w` 与 CPU golden
     按 `(expert,source)` 布局**精确字节一致**；覆盖 self-only、跨 peer、
     空目的/空源、B=1、每行都本地/都远端；signal wait/consume 后读。
   - 建议先单 QP；每 `(peer,qp)` 唯一 issuer。
3. `combine` 模块（与 GMM 解耦）：
   - 构造确定性 `gmm2_out`，运行 combine，检查各源 `returned` 位置/字节
     与 scatter_map；覆盖空桶、self、多 peer；完成信号/epoch 检查。
4. 全链路 `pipeline` smoke（**调试脚手架，不是最终形态**）：
   - `metadata → dispatch → gmm1 → gmm2 → combine → finalize`；
   - EP4/8 `smoke` 形状（`B=1,17,96; H=1024,I=256,E=8,K=2`），
     同时覆盖 `S=0` 与 `S=1`/多共享（含独立 `I_s`）；与 CPU golden 对比；
     覆盖多次调用、clamp/随机路由/FP8 输入、stats 精确（shared 不计入）；
     检查无死锁/无残留信号。注意现有 `golden.py` 的 routed 权重 fixture 固定
     FP4，需新增/参数化 W8A8 routed+shared golden/oracle（用
     `make_weights(native_fp8=True)` 生成 routed 与 shared），不能破坏旧 golden 语义。
   - 这一步用于验证各模块语义/布局/通信正确性；随后必须将其收敛进
     单融合 kernel（M2.5/M3），不能把本 pipeline 当交付。

**M2.5：单融合 kernel 收敛（架构门禁，NPU，EP4/EP8）**

1. 把已验证的模块逻辑内联/组合到**单个 Triton 混合 CV 融合 kernel**：
   - AIC/AIV 角色与 task 划分参考原生 MegaMoE + 教程
     `moe-dispatch-udma.py`/`alltoallv-gmm-udma.py`/`gmm-combine-udma.py`/
     `dispatch-gmm-udma.py`；
   - 一个 kernel 内包含 input prepare/route/count exchange/dispatch/
     shared dense GMM1+SwiGLU+quant+GMM2/routed gmm1+activation+quant/routed
     gmm2/combine/finalize（含 W8A8 shared 输出相加、stats）；
   - 仅使用支持的同步原语（AIC/AIV `sync_block_*`、`scope`、整数 flags/
     counters/credits、UDMA quiet+signal、`dl.wait`+`consume_token`）；
   - host 侧仅 prepare/分配/launch，不在 forward 热路径插入额外 kernel
     或同步读取设备结果。
2. **验证单 kernel**：
   - profiler/trace 统计本算子单次 forward 的 device kernel 事件数必须为 1；
   - 不得调用 torch/torch_npu 辅助算子（除预先准备的权重/分配外）；
   - 与 multi-kernel golden 以及 `golden.py` 比对一致；EP4/8 smoke 全过；
   - 检查单 kernel 内 UB/L1 布局、多阶段复用、barrier/flag 无死锁、重复调用
     epoch 递增。
3. 若单 kernel 因平台限制暂时不可行，记录具体 blocker（编译器/同步原语/
   UB 等）并向平台团队确认；**不能以 multi-kernel 版本报完成**。

**M3：EP16/EP32 目标规格验收（必须基于单融合 kernel）**

1. 在 EP16/32 上跑 `ep32_bs96` 派生 W8A8（含 shared=1 场景，如
   `ep32_bs96` 原配置的 S=1 形状）以及 `deepseek_v4_pro`/`deepseek_v4_pro_shared1`
   小/中 B；先单机 P=16，后跨机 P=32（按实际集群拓扑，验证 `ranks_per_node`/
   cross-node UDMA 连通与性能）；生成对应 CPU golden；S=0 作为兼容路径也要回归。
2. 单 kernel 门禁：trace 只有 1 个 kernel event；核启动数/参数与原生融合
   范围一致；无中间 kernel 串联/隐藏拷贝。
3. 容量检查/峰值 HBM 监控；超过限制的 B 明确报错并记录需要 ring 的阈值。
4. 精度/契约：`golden.compare`、`CascadeReference`（如需）、
   `cumulative_stats` 精确、重复调用/B 切换、异常集合报错不挂死；
   `destroy`/finalize 生命周期。
5. 接入 `mega_moe` 兼容入口前先保持独立包和 native 测试不回归。

**M4：W4A8 与优化（后续，等底层支持）**

1. 增加 W4A8 `PreparedWeights` provider：
   - 方案 A（离线 FP4→E4M3 精确展开，逐字节用 `reference.fp8_encode(FP4)`
     校验 16 码）可先复用现有 W8A8 GMM 内核；
   - 若底层提供原生 e4m3×e2m1 MX lowering/性能达标，再增加独立 kernel
     variant，保持通信协议/模块接口不变。
2. 共享专家（W8A8 已在 v0 优先实现；M4 仅做 W4A8 shared 扩展与并行重叠优化）：
   保持与 routed 同一融合 kernel 内运行，不乘路由权，输出分别 BF16 后 FP32
   加入 finalize；注意 `S`/`I_s` 独立于路由 `I`。
3. 优化项按收益排序：ring staging+credit（大 B/超容量时）、
   多 QP/角色并行、Dispatch-GMM/GMM-Combine 融合（按教程模式，仍须在
   单融合 kernel 内）、`type=1`/BF16 输入/timer/动态权重/公开 API backend
   集成。所有新增 feature 仍须满足 §3.4 的单 kernel 门禁，不能回退多 launch。
   2026-12-22 后的演进以 AscendC URMA 写法对齐为准，见 §4.4 与
   `megamoe_triton_vs_ascendc_phase_diff.md` §6–§8（不要按旧列表直接做 WAVE）。

### 4.4 后续演进目标（M5+，AscendC URMA 写法对齐版，2026-12-22 修订）

> 依据：`megamoe_triton_vs_ascendc_phase_diff.md` §6–§8 以及本仓
> `experiments/megamoe/csrc/kernels/mega_moe_urma/`。
> **总目标**：Triton 按 AscendC URMA 的结构和写法演进，而不是维护一套简化
> phase 版本。逻辑角色、loop/任务顺序、tile ownership、flag/counter 语义、
> SyncAll 位置、命名与函数边界都尽量一一对应；Triton 只替换无法直接对应的
> 物理原语（CATLASS/UB/L1/FIX → `tl.dot_scaled`/`scope`/`sync_block_*`/UDMA）。
> 当前 M5/M6/M7 已完成的 block-local GMM1→Activation→GMM2、per-mblock 流式
> Combine、metadata 并行表/scatter、type0 权重裁剪、本地 dispatch-ready、
> SharedGmm1 与 metadata 重叠等都属于过渡基线；下一条主线是把剩余结构收敛到
> AscendC URMA `ProcessRouted` / `ProcessShared`。

#### A. 顶层入口与同步位置对齐（diff §8）

- 单融合 kernel 内保留两条 AscendC entry 语义分支（S=0 路由路径 / S≥1 shared
  路径，按 runtime/constexpr `S` 分派），**仍只发射一个 kernel**；不要拆成
  AscendC 的两个独立入口。
- 对齐 `SyncAll` 语义与位置：
  - `sync_block_all("all", id)` ↔ `SyncAll<false>()`：只用于 route prepare 的
    两次边界（输入量化/flag reset/RouteOwnedExperts；RouteExpertPrefix）与终态
    local MIX join；对应把当前 Phase 0/2/histogram/metadata 收敛进 route
    prepare 的两次同步，而不是在 SharedGmm1/Pack/Dispatch/SharedGmm2 后新增
    全核 barrier。
  - `sync_block_all("all_vector", id)` ↔ `SyncAll<true>()`：仅当确实需要
    AIV-only 子阶段（如 decoupled route sync、MTE 式边界）时使用，优先用
    AscendC `localFlags` 软件 barrier 表达；若 `all_vector` 在 small shape 上
    有开销，优化同步实现，不退回额外 `all` 屏障。
- 对齐 AscendC URMA 主循环：**计算/通信主循环内部没有 SyncAll / phase
  barrier**，只靠 per-tile/per-group/per-token flag/counter 和 localFlags
  推进；kernel 末尾做一次本地 MIX join 后再写 epoch/返回。当前剩余 barrier
  1/3/5 均是待移除项，不是长期方案。

#### B. 角色分工与循环结构对齐

- **AIC**：对齐 `RunCubeAndPrologue` / `RunSharedComputeSequence`：
  - host 规划 `ComputeBatchTask` 序列，按 batch 交错 routed `Gmm1`/`Gmm2`
    （不再用 `task_id % GRID` 静态轮询）；
  - `ProcessShared` 路径：`RunSharedGmm<S, First=true>` → routed compute →
    `MarkCubeComplete` → 等 `RoutedPrologueReleased` / `SharedL1Released` →
    `RunSharedGmm<S, First=false>`；
  - `RunSharedGmm1/2` 逻辑上按 AscendC `SharedMxGmm` 的 M256 group / N256
    projection 组织；Triton 物理 `tl.dot_scaled` tile 可在逻辑 task 内使用
    更小 M/N 子块，但 task 数、ownership、完成计数单位必须与 AscendC 对齐。
- **AIV0**：对齐 `RunAiv0RouteSummary` / `WaitRouteSummary` /
  `MarkPackWorkerComplete` / paired `RunCubeAndPrologue`（prologue/反量化等）/
  `ReduceGeneric<FuseShared>`；不再把 `RoutedActivation` / `SharedActivation` /
  `G2 serialize` 串行链长期放在 AIV0。
- **AIV1**：对齐 `RunCooperativeAiv1` 单循环：
  - 有界 quantum 的 `PackOneRound`；
  - `RouteSummaryReady`/`AcquireRouteSummary`；
  - `CooperativePeer::TryDispatch` / `TryCombine`；
  - `ConsumeIssuedReorders` / `DirectReorderWork`；
  - 低优先级 `SharedActivationState::TryOne`（仅当其他工作无 progress）；
  - `RunActivation`/`RunReadyActivationTile` 语义的 routed activation 也移到
    AIV1（AscendC 中 AIC 与配对 AIV1 通过 FIX mailbox / completion consumer
    交接；Triton 若暂无直接 FIX→AIV1 mailbox，要用等价 per-tile ready/consume
    协议模拟并记录差距，不得保留 AIV0 串行链作为最终形态）；
  - 通信 owner 繁忙时由非通信 helper AIV1 分担 steady Pack/Activation（对齐
    `offloadCommPack` / `helpers` 策略）；
  - 最后进入 `ReduceGeneric<FuseShared>`。
- AIV1 `signal_op ADD` 无效、AIV direct `signal_wait_until` 不稳定等 Triton
  平台限制：必须用等价 `SET`/协调者/`dl.wait`+`consume_token` 协议实现与
  AscendC 相同的**逻辑 counter/依赖语义**，并在 `megamoe_triton_known_issues.md`
  记录，不得改变阶段依赖模型。

#### C. Task/tile、ownership 与 pipeline 对齐

- **Shared task 表**：对齐 `SharedTaskCount/SharedTaskAt/SharedOwnedTasks`：
  - `SharedTaskCount = ceil(B/256) * (I_s/256) * 2`（gate/up 各一个 N256
    logical projection；B=16、I_s=2304 时仍为 18 个 tasks，与当前并行度同级）；
  - `SharedGmm1`：M256 group、N256 gate/up projection、K=H；
  - `SharedActivation`：M128 slice × N256（内部按 64 行 × N256 子块处理）；
  - `SharedGmm2`：M256 group、N256 tile（`H/256` 个），K=I_s；
  - `SharedGmm1` 完成按 `sharedGmm1Done[groupTile]`，`SharedGmm2` 完成按
    `sharedRoutedOutput[group]` 计数；`SharedOwnedTasks`/gate/up task 分布对齐
    AscendC，不再以“小 B 要保持 M32×N128 任务形状”为理由偏离逻辑 task 表。
- **Routed task/ownership**：对齐 `RunCubeAndPrologue` 的
  `FirstOwnedGroupTile` + `RoutedOwnerResidue`（Gmm1 反向、Gmm2 正向）与
  `ComputeBatchTask` 调度；每个 logical tile 通过 `DeferredOutput` /
  `TileCompletion` 延迟一拍 FIX 完成发布（先 Arm，下一次提交/等待前 Flush），
  不再使用 `task_id % GRID` 无旋转轮询。Routed Gmm1 逻辑
  `N=128 gate+up` 与物理 N256 的关系按 AscendC `BuildGmm1ProblemConfig` 对齐。
- **Pack**：对齐 `PackOneRound` / `PackBatch` / `PackPipeline`：
  - 每个 virtual round 串联每个 target 的一个 CV，按 `PackPartitionBegin` 在
    worker 间均分 rows，不按整 bucket 由单 worker 搬运；
  - `PackReadyFlag(peer, cv)` 用完成行数 atomic counter 发布；self 行直接写
    receive buffer（对齐 `SelfDispatch` 已由 Pack 直接写 self 输入，不再走
    self copy 二次搬运）；remote 行写 payload；
  - startup 只做 `kPackStartupRounds=1` 轮，稳态 Pack 在 AIV1 loop 中按
    `DispatchPackLimit`/`DispatchPackAfterLimit` 有界 quantum 穿插，不再有
    “全量 Pack → barrier 3 → Dispatch”的粗阶段。
- **Dispatch/Combine**：对齐 `CooperativePeer` 的 peer/CV chunks +
  TryDispatch/TryCombine、`dispatchReady` per peer/chunk epoch、
  `combineReady`/G2 fragment flags、`DirectReorderWork`/`FinishRouted`；
  发送仍使用 quiet+notify+epoch，但粒度/发布点与 AscendC stage 一致。
- **Reduce/Finalize**：对齐 `ReduceGeneric<FuseShared>`（AIV0/AIV1 都参与）：
  per-token 依赖由 `gmm2Done`/reorder/combine 完成推导，SharedAdd 融进 Reduce；
  token 所属 M256 group 等 `sharedRoutedOutput[group] == H/256` 后：
  FP32 累加 routed（type0 乘权）→ 加各 shared BF16→FP32 → 单次 BF16 写出，
  stats 在对应阶段更新。去掉 Phase H 全核 barrier 与独立 finalize phase，只保留
  末尾本地 join。
- **Flag 布局与命名**：对齐 AscendC `kFlagBytes=128`（128B 独立 flag 槽）、
  `ResetInvocationFlags` 每轮清零、`localFlags` 区域（DispatchDone/AicDone/
  IncomingDone/PackDone/ReorderDone/SharedGmm1Done/RouteSummaryDone/
  RouteSourcesDone/SharedL1Released[core]/RoutedPrologueReleased[core] 等）和
  对称 counter（`packReady`、`dispatchReady`、`combineReady`、`inputScaleDone`、
  `activationDone`、`gmm2Done`、`sharedGmm1Done`、`sharedActivationDone`、
  `sharedRoutedOutput`）；跨 rank 信号沿用 epoch notify/wait，本地/对称计数
  每轮 reset。Triton helper/stage 命名尽量按 AscendC stage 文件一一映射
  （`route_prepare`、`pack`、`dispatch_combine`、`gmm`、`shared_expert`、
  `reorder`、`reduce`），并在注释标注原生参考函数。

#### D. 收敛顺序与验收

1. **Flag/入口/角色骨架**：对齐 128B flag 布局、localFlags 区域与 reset、
   route prepare 两次 `SyncAll<false>` 等价边界、终态 local join；AIV1
   cooperative loop 骨架与 AIV0 role 清理；确保单 kernel 门禁与 S=0/1 兼容。
2. **Task/ownership/compute**：`ComputeBatchTask`、`FirstOwnedGroupTile`/
   residue 旋转、`SharedTaskAt`/`sharedGmm1Done`/`sharedActivationDone`/
   `sharedRoutedOutput`、`DeferredOutput` 延迟一拍 FIX 完成；物理 tile 先保证
   逻辑 task/flag 对齐，再做 `dot_scaled` tile 调优。
3. **Pack/Peer/Cooperative AIV1**：per peer/CV `PackOneRound`、`packReady`、
   self direct pack、TryDispatch/TryCombine、DirectReorderWork、低优先级
   SharedActivation；去掉 barrier 3 与 Pack/Dispatch 粗阶段。
4. **ReduceGeneric<FuseShared>**：per-token/group 依赖 + 融合 shared add，
   去掉 barrier 5/独立 finalize；只保留末尾本地 join。
5. **数值/边界对齐**：SwiGLU ±80 clip/运算顺序、MX 量化特殊值/scale=0 边界、
   stats 位置按 AscendC 对齐并补 anchored golden。
6. **EP16/EP32/分层/ring**：按 AscendC URMA `ProcessRouted/ProcessShared` 的
   multi-QP/rail/gateway/ring credit 路径对齐实现与验收。
7. 每阶段保持单 kernel 门禁、host 热路径无设备读取/辅助 kernel、M1/M2
   multi-kernel 仅作调试；性能 A/B 用来选择 Triton 物理实现细节（如 tile
   子块、polling/backoff、memory placement），**不用来保留与 AscendC 架构
   不一致的 phase 屏障或串行链**。每个暂时无法对齐的 Triton 原语缺口记录到
   `megamoe_triton_known_issues.md`，并给出等价协议模拟与后续收敛计划。

**明确不做**：不引入 MTE A8W8 WAVE 编排（URMA 无 WAVE）；不把 multi-kernel
pipeline 当交付；不长期保留 AscendC 中不存在的 phase barrier/AIV0 串行链。

---

## 5. 模块级测试方案（可行性结论）

### 5.1 结论：可行，分三类，不需要自己 mock SHMEM runtime

| 层级 | 范围 | 方式 | 复杂度 | 是否 v0 必做 |
|---|---|---|---|---|
| L0 CPU 单测 | layout、weights（routed+shared W8A8）、数值参考、接口/fake metadata | 纯 Python/Numpy/PyTorch CPU pytest | 低 | **必做** |
| L1 单卡 kernel 单测 | input_quant、gmm_swiglu_quant、gmm2、shared、finalize | 单 NPU 进程，直接调用模块 `run`，无 SHMEM init | 低-中 | **必做** |
| L2 模块级分布式测试 | metadata、dispatch、combine、shared+routed 全链路 | 每模块一个独立 `torchrun` 脚本（EP4/8），真实 SHMEM，一次 init/finalize，CPU golden 精确比对 | 中 | **必做**（可复用教程框架） |
| L3 编译/IR/ABI 单测 | dot_scaled lowering、shmem call 参数、核心类型 | 参考 `triton_dist/test/ascend/api` 的 `ASTSource`/MLIR/monkeypatch | 中-高（依赖构建工具链/NPU driver） | 可选/CI 辅助 |

**不做的复杂项**：不在纯 CPU 上伪造完整 SHMEM 运行时/设备 kernel 模拟；
不把多个模块串在一个自建 mock executor；AOT/graph 测试后置。

### 5.2 可借鉴的现成测试设施

- `~/mojo_opset_x/tests/{functions,modules}/test_gmm_swiglu_quant.py`：
  `torch.library.custom_op` + fake、dual reference、bitwise repeatability、
  shape/错误契约测试（注意换成本仓严格阈值/契约）。
- `~/triton/Triton-distributed-ascend/tutorials/ascend/*.py`：
  每个脚本自带 torch golden + exact/close 校验 + 多 case 循环+
  `assert`/失败汇总，可直接改成 module test 脚本骨架。
- `~/triton/Triton-distributed-ascend/python/triton_dist/test/ascend/api/`：
  `conftest.py` 的 `dist_test` spawn/HCCL、`shmem_api_test_utils.py`
  的 extern ABI capture、`test_external_call_op_core_types.py` 的
  ASTSource/MLIR 纯 IR 检查思路（注意部分需要 NPU driver）。
- `~/triton/Triton-distributed-ascend/python/triton_dist/test/ascend/run.sh`：
  按脚本入口自动发现/独立端口/QP 环境，不依赖复杂 pytest 插件。

### 5.3 测试设计细节

1. **SHMEM 生命周期隔离**
   - 每个 `torchrun` 测试脚本中每个 rank 只调用一次
     `shmem.aclshmem_init` / `finalize`；所有 case 在同一个 session 中
     循环复用对称 buffer；epoch 单调递增，不反复 init/finalize。
   - 独立进程运行，禁止测试进程里再 import/创建 DeepEP native runtime
     （否则 `_OWNER`/`libshmem.so` 冲突）。在测试 README 和 fixture
     中写明。
   - 失败时也要 `finally` 释放对称 tensor/finalize；所有 rank 同序报错
     （用 torch.distributed 或 store 辅助，只在测试 golden/异常路径用）。
2. **CPU golden 复用**
   - 直接复用 `reference.py` 和本仓 `golden.py`；新增 `layout.py` 的
     CPU 规划函数作为 dispatch/combine 布局 oracle。
   - Dispatch-only 测试：用 `torch.distributed.all_gather_object`/StoreGroup
     仅在测试里收集 metadata 生成期望，再与设备 `recv_*` 逐字节比对
     （不把 HCCL 放进 forward 热路径）。
   - Combine-only 测试：给每个 `(le, source)` 段填可区分的字节模式
     （如 row/rank/col 编码），检查写入 `returned` 桶偏移后未被覆盖、
     各 rank 一致。
3. **模块接口测试示例（设计 sketch）**

```python
# 只做语义示意，具体签名可按实现调整
cfg = TritonPlanConfig(P=4, L=2, H=1024, I=256, K=2, B_cap=96, S=1)
buffer = TritonSymmBuffer(group, cfg, mma_type="fp8xfp8")
w1, w2, sw1, sw2 = prepare_weights_triton(raw_l1, raw_l2, raw_shared_l1, raw_shared_l2)
# W8A8: routed [L,K,N] + shared [S,H,2I_s] + N-major uint8 scales

meta_plan = MetadataModule(cfg).plan(topk_idx)         # CPU golden 或设备执行
dispatch = DispatchModule(buffer, cfg)
dispatch.run(x=buffer.x[:B], x_sf=buffer.x_sf[:B], ...)
# wait signals ...
gmm1 = GmmSwigluQuantModule(cfg, clamp=None, early_weight=False)
act, act_sf = gmm1.run(recv_x, recv_sf, w1, w1_scale, expert_offsets)
gmm2_out = Gmm2Module(cfg).run(act, act_sf, w2, w2_scale, expert_offsets)
shared_out = SharedModule(cfg).run(x_fp8, x_sf, sw1, sw2)  # W8A8 dense, per-expert BF16
combine = CombineModule(buffer, cfg)
combine.run(gmm2_out, meta_plan)
# wait completion ...
finalize = FinalizeModule(cfg).run(returned, scatter_map, topk_weights, shared_out, out=y)
```

关键不在类名，而是**每个 `run` 只依赖显式张量/视图与 `cfg`**，使单卡模块
测试和 EP4/8 模块测试都能独立构造输入；最终将各模块逻辑内联进单个混合 CV
融合 kernel（pipeline 只负责 launch 这一个 kernel），不改变模块契约。

4. **编译/IR 检查**
   - 在 950 环境跑 `TRITON_KERNEL_DUMP=1` 或收集 `compiled.asm["ttgir"/"ttadapter"]`
     确认 `tl.dot_scaled` 使用 `hfusion.matmul_mx` / `hivm.mmadmxL1`；
   - 确认 W8A8 路径没有 fallback 到 BF16 decomposition；确认
     `@libentry` A/B；确认 `compile_hint` 是否生效。
   - L3 ABI 测试仅在定位通信/信号/后端问题时加，避免 v0 被构建依赖阻塞。
5. **最终单融合 kernel 门禁（新增/不可省略）**
   - 用 profiler/trace 或 `torch_npu` 事件统计单次 `forward` 设备 kernel 数，
     必须为 1；检查没有普通 torch operator 中间调用/设备同步；
   - 单融合 kernel 输出与模块级 golden、`golden.py` 一致；覆盖 EP4/8 与
     EP16/32 小中配置；
   - 确认融合范围对齐 AscendC `Process()`：input prepare/route/count exchange/
     dispatch/shared(if enabled)/GMM1+activation+MX quant/GMM2/combine/
     unpermute(+stats) 都在同一 kernel 内；multi-kernel 结果只作 debug 参考。

---

## 6. 立即可执行的注意清单（给后续开发 agent）

- [ ] 先写 `config.py/layout.py/weights.py` 及 CPU 测试；不要先写分布式 kernel。
- [ ] W8A8 `prepare_weights_triton` 输出 routed `[L,K,N]`+`[L,N,K/32]` 以及
      shared `[S,H,2I_s]`/`[S,I_s,H]` + N-major uint8 scale；断言无 scale 数值
      转换、无 NZ/npu_format_cast 依赖，覆盖 S=1 2D、S>1、独立 `I_s`。
- [ ] GMM1 复制 grouped 主体前，先固定不要 `@libentry`、修 M=0 shape、
      加 `group_list` 值校验/可信生成、显式 ±448 clamp、BF16 round-trip、
      clamp 语义（None vs 0）、type1 位置。
- [ ] `dot_scaled` e4m3×e4m3 必须实测落到原生 MX；tile 先遵循 2 的幂/
      K%32/无 K 轴 mask/无动态 3D mask；BM/BN 按 UB 实测调。
- [ ] 通信模块先做 full-capacity + 单 QP + 每 peer 唯一 issuer；实现
      `quiet_lowlevel`、`dl.wait`+`consume_token`、epoch、信号槽对齐；
      EP4/8 模块级精确对拍后再接 pipeline。
- [ ] 目标 P=16/32：先用容量表选择可放下的 B；所有对称 buffer 同形 2MiB
      对齐 ≤40GiB；本地 HBM 峰值超限要提前报错/再排 ring，不要静默 OOM。
- [ ] 所有 W8A8 模块通过后再启用 W4A8 provider；不要在 v0 引入 FP4 展开
      分支和额外权重/UB 复杂度。
- [ ] **最终成品必须是单个 Triton 融合算子（单次 forward 只发射 1 个 device
      kernel，融合范围与 AscendC MegaMoE `Process()` 一致）**；模块级 kernel /
      multi-kernel pipeline 仅用于 M1/M2 调试，不得作为最终交付或性能验收路径；
      M2.5/M3 必须验证 kernel launch count == 1。
- [ ] **W8A8 共享专家已在 v0 优先范围**：M1 完成 shared dense GMM1/GMM2 单卡
      验证，M2 smoke 同时覆盖 S=0/S=1/多 S+独立 `I_s`，M2.5/M3 单融合 kernel
      必须包含 shared 计算与 finalize FP32 相加；shared 不乘路由权、不计入 stats。
- [ ] 共享专家的 W8A8 golden：现有 `golden.py` routed fixture 固定 FP4，需为
      W8A8 增加 routed+shared 的 native_fp8 fixture/oracle，不能改坏旧 golden。
- [ ] type1、BF16 输入、timer、EP32 层级、ring、多 QP、融合优化按后续独立
      里程碑做，保持 native 路径零回归；新增 feature 也必须并入同一融合
      kernel，不得回退多 kernel。
- [ ] 测试脚本与 native 测试分进程；每个分布式脚本一次 SHMEM init/finalize；
      CPU golden 可复用 `golden.py`/`reference.py`/新 `layout.py`。
