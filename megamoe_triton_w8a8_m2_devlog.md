# MegaMoE Triton W8A8 M2 开发日志与踩坑记录（2026-12-21）

> 对应实施计划：`megamoe_triton_w8a8_plan.md` M2 阶段。
> 完成内容：SHMEM/UDMA 对称缓冲、`metadata` / `dispatch` / `combine` 通信模块、EP4 全链路调试 pipeline、CPU golden 与分布式模块测试。
> 重要提醒：本阶段 multi-kernel pipeline 仅用于 M2 调试/语义对拍；最终交付仍必须是 M2.5/M3 的**单融合 kernel**。

---

## 1. 本阶段完成清单

| 模块/文件 | 内容 |
|---|---|
| `megamoe_triton/buffer.py` | 新增 `TritonSymmBuffer`：一次性 ACLSHMEM 会话、对称 `count_matrix/recv_x/recv_sf/recv_w/returned/flags`、2MiB 页对齐容量校验、单调 epoch、信号槽清零、统一销毁 |
| `modules/metadata.py` | `MetadataModule`：设备端 count 交换（UDMA 广播 count row + epoch ready signal）、全部布局/偏移/置换表生成、CPU golden `plan_cpu` |
| `modules/dispatch.py` | `DispatchModule`：bucket pack、UDMA 远端发送（≤256MiB 分块）、self 本地 MTE 拷贝、信号发布与 wait/consume_token |
| `modules/combine.py` | `CombineModule`：按 `(dst, local_expert)` 将 `gmm2_out` 写回各源 `returned` 桶、self/跨 peer 搬运、完成信号 epoch 等待 |
| `pipeline.py` | `TritonMegaMoEPlan(buffer=...)` 分布式 M2 调试 pipeline：`input_quant? → metadata → dispatch → gmm1 → gmm2 + shared → combine → finalize`；保留原 M1 shared-only 单 kernel 路径 |
| `layout.py` | 新增 `plan_metadata_outputs` CPU golden，覆盖 receive/send 偏移、`all_bucket_offsets`、`send_dest_offsets`、`expert_counts`、`route_pos` 等 |
| `tests/test_megamoe_triton_comm.py` | EP4 torchrun 分布式测试脚本，支持 `TRITON_COMM_STAGE=metadata|dispatch|combine|pipeline|all`、`TRITON_COMM_DEBUG=1` 调试打印 |
| `tests/test_megamoe_triton_cpu.py` | 补充 metadata planner CPU 单测（随机/偏斜空 rank/B=0） |

---

## 2. 环境与卡选择踩坑

### 2.1 `ASCEND_RT_VISIBLE_DEVICES` 必须按升序列表

实测：

```text
ASCEND_RT_VISIBLE_DEVICES=3,6,7,0 -> torch.npu.device_count() == 0
ASCEND_RT_VISIBLE_DEVICES=0,3,6,7 -> torch.npu.device_count() == 4
```

- 非升序列表会触发 `aclInit error 107001 / Expected value: [0, 0)`。
- 运行前务必用 `npu-smi info` 确认真实空闲卡；本机 2/4 卡长期有 `vLLM-Omni`，3 卡会间歇出现 `atk` 进程。
- 后四卡 `4,5,6,7` 中 4 被占用时，本次实际使用升序空闲集合 `0,5,6,7`（例如 `ASCEND_RT_VISIBLE_DEVICES=0,5,6,7`）。

### 2.2 SHMEM 启动偶发 `ret: -3` / AICPU 异常

现象：

```text
initialize shmem failed, ret: -3
RunAicpuEpMemTableInit failed ... soName=libccl_kernel.so ... msg:get kernel failed
```

- 在卡被其他任务占用/竞争、或同一批卡上并行跑多个 SHMEM 作业时更容易出现；换用空闲卡、单独运行、使用新的 `ASH_MASTER_PORT` 后正常。
- 避免多个分布式测试并发占用同一批卡。
- 每次 `torchrun` 用新的 `ASH_MASTER_ADDR/ASH_MASTER_PORT`，例如：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,5,6,7 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=29690 \
PYTHONPATH=/home/shenzhaofeng/DeepEP:/home/shenzhaofeng/DeepEP/experiments/megamoe/python \
torchrun --standalone --nproc_per_node=4 \
  experiments/megamoe/tests/test_megamoe_triton_comm.py
```

### 2.3 调试日志不要只看 `tail`

- 当某个 rank 抛异常、其他 rank 卡在 `dist.barrier()` 或 kernel `dl.wait` 时，`timeout` 后的 `tail -80` 往往只剩最后被杀的日志，看不到最早失败的 traceback。
- 建议始终重定向到文件并先 grep：

```bash
... > /tmp/opencode/run.log 2>&1; echo EXIT=$?
grep -n "Traceback\|AssertionError\|CompilationError\|PASS\|rel_rmse" /tmp/opencode/run.log
```

- `TRITON_COMM_STAGE=...` 可只跑单模块定位；`TRITON_COMM_DEBUG=1` 输出每个 rank 的 gather/run/repeat 进度。

---

## 3. Triton/Ascend 编译器踩坑

### 3.1 Triton loop-carried 变量类型必须一致

在 metadata kernel 中，前面的 `for le in range(L)` 的 `le` 是 int32，后面的 `for slot in range(num_slots)` 又写：

```python
le = (expert - dst * L)  # int64
```

触发：

```text
AssertionError: Loop-carried variable le has initial type int32 but is re-assigned to int64 in loop!
```

处理：同一 kernel 内不同循环的临时变量使用独立命名（如 `route_le/route_bucket/bucket_start`），不要复用前面的循环变量名。

### 3.2 `putmem_nbi` 不支持 fp8e4nv 指针类型

E4M3 张量直接传给 `sh.putmem_nbi` 会报：

```text
input arg type does not match ... got (pointer<fp8e4nv>, pointer<fp8e4nv>, uint32, int32)
```

处理：通信搬运按原始字节处理，在 kernel 内把 fp8 指针 cast 为 uint8：

```python
recv_x_u8 = recv_x.to(tl.pointer_type(tl.uint8))
packed_x_u8 = packed_x.to(tl.pointer_type(tl.uint8))
sh.putmem_nbi(recv_x_u8 + ..., packed_x_u8 + ..., n_bytes, dst)
```

计算侧仍保留原 fp8 指针给 `tl.dot_scaled` / `tl.load`。

### 3.3 `dl.consume_token` 也不接受 fp8e4nv 指针

在 dispatch wait kernel 中：

```text
error: failed to legalize operation 'distributed.consume_token' that was explicitly marked illegal
```

处理：

```python
recv_x_u8 = recv_x.to(tl.pointer_type(tl.uint8))
xp = dl.consume_token(recv_x_u8, chain)
tl.store(sink + 0, tl.load(xp).to(tl.float32))
```

- `consume_token` 后要有实际 load/store sink，避免指针依赖被编译器消除，从而保证 wait/acquire 真正作用到后续读取。
- fp8 的 bit 载荷用 uint8 view 读取，避免 `consume_token` 的 dtype lowering 限制。

### 3.4 信号 slot 偏移被乘了两次 `SIGNAL_STRIDE`

最隐蔽的 bug：

- `buffer.flag_offset(stage, peer) = (stage * P + peer) * SIGNAL_STRIDE`
- kernel 里写成了 `flags + (FLAG_BASE + peer) * SIGNAL_STRIDE`
- host 却把 `FLAG_BASE` 传成 `stage * P * SIGNAL_STRIDE`

结果 stage 1 的通知/等待地址跑到 `flags` 张量边界之外（约 1024 元素 vs 实际 192 元素），出现：

- 数据校验全部通过、wait 居然返回；
- 但 CPU 读 `flags` 时 dispatch 槽仍是 0：`AssertionError: stage 1 peer 0 flag 0 != epoch 2`；
- 同时存在越界写对称堆风险。

统一约定：

- `FLAG_BASE` 表示**槽位偏移**（`stage * P`），不是元素偏移；
- 所有 kernel 只乘一次 `SIGNAL_STRIDE`；
- host 侧 `buffer.flag_offset(stage, peer)` 与此完全一致；
- 每个模块测试后显式校验：非 self 的 peer 槽 == 当前 epoch，self 槽保持 0。

### 3.5 信号与同步契约（本次验证可用）

- 64B 对齐：`SIGNAL_STRIDE = 16` 个 int32。
- 三个 stage 独立 slot：`STAGE_METADATA=0`、`STAGE_DISPATCH=1`、`STAGE_COMBINE=2`。
- epoch 单调递增，`dl.notify(..., signal=epoch, sig_op="set")`，`dl.wait(..., 1, "sys", "acquire", waitValue=epoch)`；不需要每轮清零信号（仅初始化时用 Triton kernel 清零一次）。
- UDMA 不能 target self，self 流量走本地 vector load/store + `quiet_lowlevel(transport=MTE)`；远端在 `quiet_lowlevel(peer, transport=UDMA)` 之后才发 ready signal。
- 每个 `(src, dst)` 只有一个 program 负责发送，避免同 QP 多 issuer。
- 单 QP：`aclshmemx_set_qp_num(UDMA, 1)`。

---

## 4. 布局与协议实现要点

### 4.1 路由布局

- `count_matrix[C][source, dest, local_expert]`：对称 `[P,P,L]` int64，各 rank 只写自己 source 行，再 UDMA 广播给 peer。
- 发送侧桶顺序：`bucket = dst * L + local_expert`，桶内按 source token slot 顺序。
- 接收侧布局：`[local_expert][source]`，即 `source_offsets[le, source]`；与 `dispatch` 的 `send_dest_offsets[dst, le]` 对应。
- `all_bucket_offsets[source, dst*L+le]` 用于 `combine` 写回源 `returned`。
- `scatter_map[slot] -> source 的 returned 行`，`bucket_routes[row] -> slot`；`route_pos[slot]` 是桶内位置。

### 4.2 Dispatch

- pack 阶段：`token = bucket_routes[row] // K`，按 row 读取 `x[token]`、`x_sf[token]`；route_w 也按 slot flatten 打包。
- 远端 UDMA 按桶整段 putmem，单请求按 256MiB 分块；self 自己按桶拷贝到 `recv_*` 对应偏移。
- 数据校验测试要按 CPU golden 的 `(le, source)` 接收顺序重建期望 uint8/float32 字节并逐字节比较。

### 4.3 Combine

- `gmm2_out` 行顺序为接收侧 `[local_expert][source]`；对每个 `(le, source)` 段整段写回源 rank 的 `returned` 桶偏移。
- 测试期望映射关系：
  `expected_returned[scatter_map[slot]] = gmm2_out_on_dst[recv_dst.source_offsets[le, rank] + route_pos[slot]]`

### 4.4 Finalize 的 `scatter_map` 形状

- metadata 设备输出按计划保持 1D `[B*K]`；
- 现有 M1 `FinalizeModule` 接口要求 `scatter_map [B,K]`（M1 单测已固定）；
- 分布式 pipeline 中传 `metadata.scatter_map.view(batch, cfg.K)`，不改 M1 合同，避免破坏已有测试。

### 4.5 权重与 shared 语义

- 分布式 pipeline 的 routed/shared 权重均使用 `make_weights(..., native_fp8=True)` + `prepare_weights_triton`。
- CPU golden 遵循本仓语义：GMM1 输出 BF16 round-trip → clamp/SwiGLU（type1 在量化前乘 route weight）→ MXFP8 quant → GMM2 输出 BF16 → combine 写回 BF16 → finalize 按 k 顺序 FP32 累加 routed（type0 乘权）和 shared 各专家 BF16 输出，最后一次 BF16。
- `shared_out` 始终是每专家独立 BF16，`cumulative_stats` 只累计 routed 接收计数，不含 shared。

---

## 5. 测试结果（EP4）

运行环境：`ASCEND_RT_VISIBLE_DEVICES=0,5,6,7`（4/3 卡被占用，2/4 卡有外部 vLLM），`torchrun --nproc_per_node=4`，`gloo` 仅用于测试侧 CPU golden/`all_gather_object`，不进入 forward。

```text
[M2] world=4 local_experts=2 stage=all heap=10485760 dev=npu:0
[M2 metadata] PASS
[M2 dispatch] PASS
[M2 combine] PASS
[M2 pipeline s0_bf16_b17] rank0 rel_rmse=0.006845 PASS
[M2 pipeline s1_fp8_b1_clamp0] rank0 rel_rmse=0.000000 PASS
[M2 pipeline s2_fp8_b96_clamp10_is384] rank0 rel_rmse=0.007078 PASS
[M2 pipeline s1_fp8_b5_type1_is128] rank0 rel_rmse=0.005429 PASS
[M2 pipeline] PASS
[M2] ALL PASS world=4 stage=all
```

- CPU 单测：`13 passed`
- M1 单卡 NPU 单测复核：`11 passed`
- pipeline 覆盖：
  - S=0 / S=1 / S=2；
  - 独立 `I_s=128/256/384`；
  - BF16 输入与 FP8 输入；
  - clamp `None / 0 / 10`；
  - topk weights type0 / type1；
  - B=1 / 5 / 17 / 96；
  - 重复 forward bitwise 一致；
  - `cumulative_stats` 精确等于各 rank 汇总的本地专家接收 token 数。

---

## 6. 已知限制与 M2.5 待办

1. **最终形态仍是硬约束**：当前 `TritonMegaMoEPlan(buffer=...)` 是多 kernel 调试 pipeline，不是最终交付；M2.5 必须收敛成单个混合 CV Triton kernel，单次 forward 只出现 1 个 device kernel event，并覆盖 `AscendC Process()` 的全部融合范围。
2. **metadata kernel 目前 grid=(1,)**，内部用串行循环生成 `scatter_map/route_pos/bucket_routes` 与偏移；smoke 正确但性能不达标。M2.5 需要并行化或以设备侧角色/扫描方式实现，并去除：
   - `MetadataModule.run` 中每次同步 `.cpu()` 的 host 合法性校验（debug 可保留）；
   - `.total_recv_rows` / `metadata.total_recv_rows` 的 `.item()` host 同步；
   - 依赖 host 切片 `buffer.recv_x[:total_rows]` 的静态 workspace 思路，改为 kernel 内固定容量/动态任务调度。
3. **单 QP + full-capacity 缓冲**：本阶段按计划先打通正确性，未做 ring/credit、多 QP、层级路由优化；大 B 容量边界后续再做 ring staging。
4. **EP4 已验证，EP8 未实机跑**：脚本按 `world_size` 自适应 local experts，但当前机器 2/4 卡被 vLLM 占用、3 卡间歇被 atk 占用，无法凑齐 8 张空闲卡；后续有空闲 EP8 环境可直接：
   `TRITON_COMM_STAGE=all torchrun --standalone --nproc_per_node=8 ...`
5. **M2.5 同步原语约束**：仍应沿用已验证的 AIC/AIV block sync、全局整数 flags/counters/credits、UDMA `putmem_nbi`+`quiet_lowlevel`+`dl.notify`、`dl.wait`+`consume_token`；禁止普通 store 自旋 barrier、`atomic_xchg`（编译崩溃）和 float atomics（破坏确定性）。
6. **W4A8 / timer / graph / 动态权重更新** 仍按计划留在后续里程碑；不要在 v0 引入 FP4 展开分支。
