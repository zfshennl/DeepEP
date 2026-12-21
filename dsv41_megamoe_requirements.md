# DSV4.1（DeepSeek-V4.1-Flash）MegaMoE 实现必读要求

> 面向后续编码 agent。目标：在 `experiments/megamoe` / Triton MegaMoE 实现中覆盖 DSV4.1-Flash。
> 参考：本仓 `configs/deepseek_v4_1.json`、`megamoe_triton_w8a8_plan.md`、`~/vllm-ascend/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md`、`~/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py`、`ops/fused_moe/{deepgemm_mega_moe.py,moe_comm_method.py}`、`quantization/{configs/fp8_config.py,methods/w4a8/w4a8_mxfp4.py,methods/w8a8/w8a8_mxfp8.py}`、`~/vllm/deepseek_v41_moe_gmm_report.md`、官方 HF `config.json`。

## 1. 模型硬规格

| 项 | DSV4.1-Flash | 实现要求 |
|---|---|---|
| 层数 | 40 层，全部 MoE | 无 dense prefix |
| Hidden `H` | 5120 | `H%64==0` |
| 路由专家中间维 `I` | 2304 | `I%128==0` |
| 路由专家 `E` | 384 | 支持 384/EP（EP32 `L=12`，EP16 `L=24`） |
| Top-K | 6 | 支持 `K=6`，`topk_idx` 无 `-1`、同 token 不重复 |
| **共享专家 `S`** | **1，宽度 `I_s=2304`** | **必须支持，且并入同一融合 kernel** |
| 激活 | SwiGLU | `silu(gate)*up` |
| **`swiglu_limit`** | **10.0** | **必须支持 `activation_clamp=10.0`** |
| `routed_scaling_factor` | **1.5** | 只缩放 routed 输出，shared 不缩放 |
| Router | `sqrtsoftplus` + `noaux_tc` bias，renorm=true，fp32 | 在 MegaMoE 外部；算子接收已算好的 `topk_idx/topk_weights` |
| DSpark draft（若测试/支持投机解码） | 3 层 draft，`E=128, K=3`，`H=5120, I=2304` | 若同一算子复用给 draft，需支持 `E=128,K=3` 路径 |

## 2. 必须实现的语义

### 2.1 共享专家（必要，不是可选）

- DSV4.1 每层必有 `S=1`；950DT/A3 生产通过 `enable_fused_mc2=3` 启用 MegaMoE shared-expert fusion，并设置 `multistream_overlap_shared_expert=false`。
- 共享专家语义：
  - 每 rank 对本地全部 `B` 个 token 稠密计算，不参与 dispatch/combine；
  - 不与 `topk_weights` 相乘；不计入 `cumulative_local_expert_recv_stats`；
  - 与 routed 共用同一份 MXFP8 量化后的输入 `x/x_sf`（BF16 输入只量化一次）；
  - 每个共享专家输出单独 BF16 舍入，再在 finalize 中 FP32 相加，最终只舍入一次到 BF16；
  - 使用同一个 `activation_clamp`（V4.1 为 10.0）；
  - `I_s` 支持独立配置（V4.1 当前等于 routed `I=2304`）。
- 最终交付必须是**单 Triton 融合 kernel**：shared 计算、routed 计算与最终相加在同一 kernel 内完成，不允许把 shared 拆成额外 launch。

### 2.2 Clamped SwiGLU（`activation_clamp=10.0`）

V4.1 数值契约：

```text
gate = min(gate, 10.0)                 # 仅上界
up   = clamp(up, -10.0, 10.0)          # 双边
act  = silu(gate) * up
```

- `None` 表示 `FLT_MAX`（无 clamp）；`0` 是合法 clamp，不是关闭 clamp。
- **注意**：本仓 `experiments/megamoe/python/deep_ep_experimental/megamoe/configs/deepseek_v4_1.json` 当前未写 `activation_clamp`，按默认会变成无 clamp。DSV4.1 测试/Golden 配置应显式设为 `10`。

### 2.3 路由权重与权重缩放

- DSV4.1 使用输出侧路由权重（`topk_weights_type=0`，GMM2 之后/归约时乘）。
- `topk_weights_type=1`（激活后/量化前乘）**不是** DSV4.1 主路径必需。
- `routed_scaling_factor=1.5`：
  - 当 shared 融合进 MegaMoE 时，vLLM Ascend 在调用前把 `1.5` 折进 `topk_weights`；算子输出等价于 `Σ k (w_k*1.5)·routed_k + Σ_s shared_s`；
  - 不融合时外部做 `routed*1.5 + shared`；
  - 即 **shared 永远不乘 1.5**，最终公式：
    `y = bf16( Σ_k topk_weights[b,k]·route_out[b,k] + Σ_s shared_out_s[b] )`
- 若调用方没有把 1.5 折进 `topk_weights`，finalize 必须只对 routed 求和乘 1.5，不得乘到 shared。

### 2.4 量化路径

| 路径 | 路由专家权重 | 共享专家/其他线性权重 | 激活 | 备注 |
|---|---|---|---|---|
| 官方 HF checkpoint（950DT MXFP，`--quantization deepseek_v4_fp8`） | **MXFP4 E2M1 + 每 32 个 K 一个 UE8M0 scale** | **MXFP8 E4M3 + 每 32 个 K 一个 UE8M0 scale** | 动态 MXFP8 E4M3 + 每 32 个 K 一个 UE8M0 scale | **官方路径是 W4A8，不是 W8A8**；vllm-ascend 走 `ds_w4a8_moe` / DeepGEMM `fp8_fp4_mega_moe` |
| W8A8 MXFP8（ModelSlim `W8A8_MXFP8` / `DeepSeek-V4.1-Flash-1017-w8a8`） | E4M3 + E8M0 per-32 | E4M3 + E8M0 per-32 | 动态 E4M3 + E8M0 per-32 | 与当前 Triton `fp8xfp8` 计划一致 |
| ModelSlim INT8 W8A8（A2/A3 教程路径） | INT8 + scale | INT8 + scale | 动态 INT8 | 与当前 `fp8xfp8`（E4M3+E8M0）是不同路径，**需确认目标 checkpoint 是哪一种** |

必须支持/注意：

- 官方 DSV4.1：routed 与 shared 的权重 dtype **可以不同**（routed FP4 + shared FP8）；未来 W4A8 实现不能假设 shared 与 routed 同 dtype。
- scale 全部按 raw byte view 使用，禁止数值转换；H/32=160、I/32=72 的 N-major scale 布局。
- 若走官方 DSV4.1 checkpoint，W4A8（原生或离线 FP4→E4M3 展开）最终必需；W8A8 先行为阶段性/转换 checkpoint 路径。
- `H=5120`、`I=2304`：GMM1 K=5120、GMM2 K=2304；`BLOCK_K` 需为 2 的幂且整除 K（2304 可被 64/128/256 整除，不能被 512 整除）。

### 2.5 输入/路由契约

- `x`：BF16 输入需按 block=32 动态量化为 MXFP8（E4M3+UE8M0）；若输入已是 FP8+`x_sf`，直接搬运，**不得重新量化**。
- `topk_idx`：vllm 传 int32，算子兼容 int32/int64；无 `-1`。
- `topk_weights`：FP32。
- Router 的 `sqrtsoftplus`、`noaux_tc` bias、`e_score_correction_bias`、视觉 token 的 `bias_vl`、renorm、top-k 选择、EPLB logical→physical 映射均在 MegaMoE 外部完成。

## 3. 不属于 MegaMoE 算子内部必需项

- `sqrtsoftplus` / `noaux_tc` / `e_score_correction_bias` / `bias_vl` 路由与 top-k；
- CSA2/稀疏 MLA、Engram、mHC、DSpark attention/head（仅 DSpark 的 MoE 部分复用 `E=128,K=3` 路径）；
- `topk_weights_type=1`；
- BF16×BF16 GEMM 回退；
- EPLB 映射/调度本身（算子接收映射后的 physical ids 和物理专家数/权重配置即可）。

## 4. 对实现/测试的直接影响

1. **W8A8 共享专家优先是 DSV4.1 必需项**：不能只交付 routed `S=0`；M1/M2/M3 测试都必须包含 `S=1`，且最终单融合 kernel 必须包含 shared 计算与 finalize FP32 相加。
2. **修正 DSV4.1 测试配置**：`deepseek_v4_1.json` 显式加 `activation_clamp: 10`；测试 `routed_scaling_factor=1.5` 的两种等价放置（折进 topk_weights or 外部 routed-only 缩放），验证 shared 不被缩放。
3. **量化路径需明确**：向产品确认目标 W8A8 是 `W8A8_MXFP8`（E4M3×E4M3+E8M0）还是 INT8 W8A8；当前 Triton 计划只覆盖前者。官方 DSV4.1 950DT checkpoint 最终需要 W4A8（routed FP4+shared FP8 混合）。
4. **单融合算子门禁**：DSV4.1 的最终验收必须在一次 forward 的单个 device kernel 内完成 input prepare/quant、route/count exchange、dispatch、shared、GMM1+clamp SwiGLU+MX quant、GMM2、combine、finalize；不得用多 kernel 串联作为交付。
5. **测试覆盖建议**：S=1、`activation_clamp=10`、`topk_weights_type=0`、`routed_scaling_factor` 折权、H=5120/I=2304/E=384/K=6、`x` FP8 与 BF16 两种输入、EMPTY expert/空桶、repeatability；若测试 DSpark 再覆盖 `E=128,K=3`。
