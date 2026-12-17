# 第 3 章 GPU 入门

> 课程原文：[zero-to-sglang · 第 3 章 GPU 入门](https://github.com/datawhalechina/zero-to-sglang)

## 1. 一分钟因果主线

> **设计分道扬镳**：CPU 把晶体管花在控制逻辑和大缓存上追求**单任务低延迟**；GPU 把绝大多数晶体管堆成算术单元（ALU / Tensor Core）追求**海量简单乘加的高吞吐**，天然契合 LLM 矩阵计算。
> **硬件与调度**：A100 有 **108 个 SM**（独立调度与执行单元）；Kernel 拆成 **Block** 分配给 SM，SM 按每 **32 线程**切成 **Warp** 由 4 个 Warp Scheduler 按 **SIMT** 广播派发。
> **内存墙现实**：片上寄存器（约 0 延迟）→ Shared Memory / L1（约 20 周期）→ L2（约 200 周期）→ 片外 HBM（约 290 周期），速度差超过 10 倍。
> **抗延迟双武器**：① 手工把复用块搬进 **Shared Memory（Tiled GEMM）** 减少 HBM 往返；② 利用 SM 超大寄存器文件（256 KB/SM）常驻最多 **64 个活跃 Warp**，错峰流水线**零开销切 Warp 隐藏 290 周期延迟**。
> **映射 LLM 推理**：Prefill 是 **GEMM**（吃 **Tensor Core 算力**），Decode 是 **GEMV**（卡 **HBM 带宽**），靠量化、KV Cache 与 **Continuous Batching** 把 GEMV 拉回 GEMM。

## 2. 核心推演与定量锚点

### 2.1 CPU vs GPU 与 A100 芯片拓扑

| 维度 | CPU（低延迟优先） | GPU（高吞吐优先） |
|---|---|---|
| **晶体管预算** | 大量控制逻辑（分支预测、乱序执行）+ 大缓存 | 极少控制逻辑 + 海量算术单元（A100 含 **6,912 个 FP32 CUDA Core**） |
| **抗访存延迟** | 靠大缓存 + 乱序执行**降低**单次延迟 | 靠常驻海量 Warp 极速切换**隐藏**延迟 |
| **LLM 推理分工** | **包工头**：收请求、Tokenizer 分词、调度（组 batch / 管前缀树）、经 PCIe 传 token IDs 并启动 Kernel | **流水线工厂**：闷头并行执行大规模矩阵乘加 |

- **A100 PCIe 80GB 芯片四级拓扑**（GA100 原设计 128 SM，经芯片分拣屏蔽缺陷后启用 **108 SM**）：
  - `7 GPC → 54 TPC → 108 SM`，每个 SM 含 **64 FP32 + 64 INT32 CUDA Core** + **4 个第三代 Tensor Core**（全卡 432 个）+ **192 KB L1/Shared Memory** + **256 KB Register File**。
  - 板卡接口：**PCIe 4.0 x16** 连 CPU，**NVLink** 连其他 GPU，封装内通过硅中介层旁挂 **5 颗 HBM2e 堆栈（80 GB）**。
- **Tensor Core 算力锚点（A100）**：
  - 专为 **矩阵乘加（MMA）** 设计，以 **Warp（32 线程）** 为粒度协同供数。
  - **FP16 / BF16**：稠密 **312 TFLOPS**，**2:4 结构化稀疏**翻倍至 **624 TFLOPS**；**INT8**：稠密 **624 TOPS**（稀疏 1248 TOPS）；**TF32**：稠密 **156 TFLOPS**（FP32 的 8 位指数防溢出 + FP16 的 10 位尾数提速，FP32 累加）。
  - **2:4 结构化稀疏**：部署前离线剪枝（每连续 4 个权重至少砍 2 个为 0，常配合微调补精度），只存 2 个非零值 + 2-bit 位置索引；硬件用选择器直接挑对应输入做 2 次乘加，计算量规整减半。

### 2.2 执行模型：SIMT、Block / Warp / Thread

```
Kernel (Grid) ──拆成──→ Block（分配到 1 个 SM，不能跨 SM）
                          └──按 32 连续线程切分──→ Warp（SM 调度的最小硬件单元）
                                                     └── 32 个 Thread（私有寄存器，同指令不同数据）
```

- **SIMT（单指令多线程）**：Warp Scheduler 每周期广播 1 条指令给 Warp 内 32 个线程同步执行（A100 每 SM 有 **4 个 Warp Scheduler**，最多驻留 **64 个活跃 Warp**）。
- **Warp Divergence（线程束分化）**：同一 Warp 内若部分线程走 `if`、部分走 `else`，SM 无法同时执行两条指令，只能用硬件 **Mask（掩码）** 屏蔽非活跃线程、**两条分支串行跑两趟**，吞吐直接腰斩。
- **与 CPU SIMD 区别**：CPU AVX 向量指令没有独立线程状态、很难写分支；GPU SIMT 给每个线程配独立状态 + 掩码，允许写多线程式分支，但同 Warp 分化会掉速。

### 2.3 四级内存层次（A100 80GB 锚点）

| 层级 | 物理位置 | A100 容量 | 延迟 / 带宽 | 可见性 | 管理方式 |
|---|---|---|---|---|---|
| **4. 寄存器（Register File）** | SM 内，核心旁 | **256 KB / SM**（每线程最多 255 个） | **约 0 延迟** | 线程私有 | 编译器自动 |
| **3. L1 / 共享内存（Shared Mem）** | SM 内 | 合计 **192 KB / SM**（共享内存最多 164 KB） | **约 20-33 周期** | L1 本 SM；Shared Mem **同 Block 共享** | L1 自动；Shared Mem **手动（`__shared__`）** |
| **2. L2 缓存** | GPU 片内，全卡共享 | **40 MB** | 约 **200 周期** / 约 5 TB/s | **所有 SM 共享**（数据总枢纽 + 一致性） | 硬件自动 |
| **1. 全局内存（HBM2e）** | GPU 裸片外（封装内） | **80 GB** | 约 **290 周期** / 约 **2 TB/s** | 所有 SM / Block 可读写 | 手动分配（`cudaMalloc`） |

### 2.4 LLM 推理在 GPU 上的端到端流转

```
[CPU] 权重预装 HBM → 请求到来分词得 token IDs → 经 PCIe 传 HBM → 下发 Kernel 启动指令
  ↓
[GPU] 输出矩阵 C 切 Tile → 每 Tile 分配 1 个 Block 到 SM → SM 按 Warp 派发
  ↓
[SM 内 4 步] HBM ──搬数据块──→ Shared Memory ──→ Register ──→ CUDA/Tensor Core 乘加 ──→ 写回 Global Memory（经 L2 回 HBM）
```

| 阶段 | 矩阵形态 | 计算类型 | 硬件瓶颈组件 | GPU 层核心优化 |
|---|---|---|---|---|
| **Prefill** | **GEMM**（矩阵 × 矩阵） | 计算密集型 | **Tensor Core 算力** | 提高并行度、Tiled GEMM / FlashAttention、算子融合 |
| **Decode** | **GEMV**（矩阵 × 向量） | 访存密集型 | **HBM 显存带宽** | 权重量化、KV Cache / GQA、**Continuous Batching** |

## 3. 我的直觉锚点

- **HBM（High Bandwidth Memory）vs Global Memory**：**物理硬件 vs 逻辑空间**。HBM（3D 垂直堆叠 DRAM，A100 位宽高达 5120-bit）是物理显存，消费级对应 GDDR6X；Global Memory 是 CUDA 编程逻辑空间，物理就住在 HBM 里。此外 **Local Memory（寄存器溢出）** 与 **Constant Memory** 物理也在 HBM；读 Global Memory 先走 L1/L2，未命中才触发约 290 周期的片外 HBM 访存。
- **1 张办公桌（CPU）vs 64 张工位（GPU SM）**：CPU 单核只有 16 个通用寄存器，切线程必须把现场“装箱搬回内存再拆箱”（几千周期）；GPU SM 有 256 KB 超大寄存器文件，提前把最多 64 个活跃 Warp 的专属寄存器全常驻在片上，切 Warp 只需**点名换指针，单周期零开销**。
- **错峰流水线隐藏 290 周期延迟（烤串类比）**：冷启动第 1 步所有 Warp 都要先异步发 HBM 读请求（确实要等）；流水线转入稳态后，`Warp 0` 去读下一块数据时，`Warp 1` 提前发出去的 HBM 快递刚好送达寄存器就绪，立刻接棒开算，计算单元全程不停工。
- **2:4 稀疏的 2-bit 索引是“挑输入”，不是“补 0”**：索引直接喂给 Tensor Core 里的多路选择器（MUX），从 4 个输入里挑出对应 2 个直接乘加出最终结果，根本不还原带 0 权重。
- **Continuous Batching（动态补位）**：静态批处理要等全车人都生成完才放新人，长尾请求会让其他座位空转；Continuous Batching 按**每 1 个生成步（iteration）**动态调度，有人吐出 EOS 下车立刻把新请求插进空位，让 Decode 持续保持大 batch 的 **GEMM** 形态。

## 4. 易错排雷（❌ 误区 → ✅ 正解）

- **Block 与 SM 的包含关系**：❌ “每个 Block 里面有一个 SM” → ✅ 反了！**SM 是物理硬件车间，Block 是软件任务包**；1 个 Block 必须完整映射到 1 个 SM（不能跨 SM），而 **1 个 SM 可同时驻留多个 Block**（按需切分自己的 Shared Memory 和寄存器）。
- **Warp Divergence 的判断边界**：❌ “只要整个 Block 里一半走 `if`、一半走 `else` 就会分化” → ✅ **只看同一个 Warp（32 线程）内部！** `threadIdx.x % 2 == 0` 在单 Warp 内奇偶分叉会分化；`threadIdx.x < 32` 让 `Warp 0` 全走 `if`、`Warp 1` 全走 `else`，**零分化**！
- **2:4 稀疏是否改变权重 & 如何用索引**：❌ “自动跳过原模型的 0，最后再把 0 补回去” → ✅ 原模型几乎无 0，需**离线 2:4 剪枝（+微调）**，且索引是在**计算前挑对应输入**，算完直接得结果，无需补 0。
- **跨 SM 的 Block 通信路径**：❌ “写回 Shared Memory” 或 “代码直接写 L2” → ✅ Shared Memory 仅限同 Block 可见；**代码层面必须写 Global Memory**，**硬件物理路径会经全卡共享的 L2 缓存**（数据小时可直接命中 L2）。
- **谁算 vs 谁存**：❌ “SM 内部的 Register 进行计算” → ✅ **Register 零延迟存放操作数**，真正执行乘加运算的是 **CUDA Core / Tensor Core**。
- **减少单线程寄存器为何可能变快（双原因）**：不仅为了避免超 255 上限触发 **Register Spilling（溢出到慢速 Local Memory / HBM）**，还因为 SM 总寄存器固定 256 KB——单线程用得少，SM 能同时驻留的活跃 Warp 更多（**Occupancy 更高**），隐藏 HBM 延迟能力更强。

## 5. 面试口述卡（合上自测）

<details>
<summary><strong>Q1：为什么大模型推理离不开 GPU？CPU 和 GPU 的本质设计区别是什么？</strong></summary>

- **一句话结论**：CPU 为单任务低延迟设计，GPU 为大批量高吞吐设计；LLM 推理同时是大规模矩阵计算和高带宽访存任务，正好与 GPU 架构完美匹配。
- **因果展开（4 条硬理由）**：
  1. **计算匹配**：GPU 把绝大多数晶体管堆给算术单元（如 A100 有 6912 个 CUDA Core + 432 个 Tensor Core），专攻 Transformer 里的海量矩阵乘加；
  2. **带宽碾压**：Decode 每步都要搬完整权重与 KV（如 70B FP16 仅权重 140 GB），GPU 的 HBM2e 带宽约 2 TB/s，远超 CPU 主存；
  3. **延迟隐藏**：GPU 靠海量活跃 Warp 零开销切换隐藏 HBM 高延迟，天然适合高并发同质推理；
  4. **生态与分工**：CUDA / FlashAttention / SGLang 等算子生态成熟，实际部署由 CPU 负责分词、网络 I/O 和请求调度，GPU 专注矩阵计算。

</details>

<details>
<summary><strong>Q2：GPU 访问 HBM 延迟高达约 290 个周期，SM 靠什么让计算单元不空转？为什么切 Warp 几乎零开销？</strong></summary>

- **一句话结论**：SM 通过**高并发 Warp 错峰流水线**来隐藏访存延迟，而零开销切换的物理基础是 **SM 内部超大的片上寄存器文件（256 KB）**。
- **因果展开**：
  1. **零开销根源**：与 CPU 单核仅 16 个通用寄存器、切线程需把现场存入内存不同，GPU SM 提前把最多 64 个活跃 Warp 的全部寄存器静态分配在片上，切换时只需换指针，1 个周期即可完成；
  2. **错峰隐藏**：冷启动发出异步 HBM 读请求后，进入稳态流水线——当 `Warp 0` 等待 HBM 数据时，Warp Scheduler 立刻切给之前数据已送达就绪的 `Warp 1` 计算；
  3. **配合片上复用**：同时用 Shared Memory（约 20 周期）做分块缓存（Tiled GEMM），从源头减少 HBM 访问次数。
- **常见追问**：为什么单线程寄存器用多了会变慢？① 超上限会溢出到位于 HBM 的 Local Memory；② 未超上限也会拉低 SM 驻留 Warp 数（Occupancy 下降），隐藏延迟变弱。

</details>

<details>
<summary><strong>Q3：什么是 SIMT 和 Warp Divergence？怎么在写 CUDA 时避免分支发散？</strong></summary>

- **一句话结论**：SIMT 是以 32 线程组成的 Warp 为最小调度单位、广播同一条指令处理不同数据的执行模型；同一 Warp 内线程走向不同分支就会发生 Warp Divergence，导致多条分支串行执行、吞吐腰斩。
- **因果展开**：
  1. SM 同一周期只能给一个 Warp 发一条指令，遇到同 Warp 内的 `if-else` 时，必须先用硬件掩码屏蔽 `else` 线程跑完 `if`，再反过来屏蔽 `if` 线程跑 `else`；
  2. **关键边界**：只看**单个 Warp 内部**！例如 `threadIdx.x % 2 == 0` 在 `Warp 0` 内奇偶分化会掉速，而 `threadIdx.x < 32` 让 `Warp 0` 全走 `if`、`Warp 1` 全走 `else`，零性能损失。
- **工程启示**：条件分支尽量按 **32（Warp 大小）对齐**，或用无分支数学/位运算替代。

</details>

<details>
<summary><strong>Q4：简述 A100 的四级内存层次，以及一个矩阵乘法在 GPU 上的完整数据流？</strong></summary>

- **一句话结论**：离计算核心越近越快但容量越小——Register（0 延迟，256 KB/SM）→ Shared Memory/L1（约 20 周期，192 KB/SM）→ L2（约 200 周期，40 MB 全卡共享）→ HBM 全局内存（约 290 周期，80 GB，约 2 TB/s）。
- **因果展开（数据流）**：
  1. CPU 分词并经 PCIe 把 token IDs 传入 HBM，下发 Kernel 启动指令；
  2. 输出矩阵切分成 Tile，每个 Tile 作为 1 个 Block 分配到某个 SM，再切成 32 线程的 Warp；
  3. SM 先把高频复用的数据块从 **HBM 搬进 Shared Memory**（Tiling 复用），再加载进线程私有的 **Register**，由 **CUDA/Tensor Core** 做乘加，最后结果经 L2 写回 **HBM（Global Memory）**。
- **常见追问**：跨 SM 的两个 Block 怎么通信？代码必须走 Global Memory，物理上经全卡共享的 L2 缓存保持一致。

</details>

<details>
<summary><strong>Q5：A100 的 2:4 结构化稀疏怎么把算力翻倍？随机剪掉 50% 权重为什么不行？</strong></summary>

- **一句话结论**：2:4 结构化稀疏强制权重每连续 4 个数里最多留 2 个非零值，靠极小 2-bit 索引让 Tensor Core 硬件规则地跳过一半乘加（312 → 624 TFLOPS）；随机稀疏因负载不均和索引开销大无法直接加速。
- **因果展开**：
  1. 需离线对权重做 2:4 剪枝（常配微调恢复精度），压缩存成“2 个非零值 + 2-bit 位置索引”；
  2. 计算时 Tensor Core 内置选择器按索引直接从输入向量里挑对应 2 个数做乘加，无需还原 0；
  3. 随机 50% 稀疏会导致各行非零数参差不齐、访存凌乱、Warp 负载不均，硬件无法固定宽度并行。

</details>

## 6. 复习追踪

| 知识点 | 状态 | 下一轮重点 |
|---|---|---|
| CPU vs GPU 分工与 A100 拓扑（108 SM） | 🔼 | 确认“CPU 包工头 / GPU 工厂”与 4 级拓扑（GPC→TPC→SM→Core） |
| 2:4 结构化稀疏原理（离线剪枝 + 2-bit 索引挑输入） | ✅ | 别再误以为“算完再把 0 补上” |
| SIMT、Warp Divergence 与 32 对齐边界 | 🔼 | **重点复查**：`threadIdx.x < 32` 为何零分化，只看单 Warp 内部 |
| 零开销切 Warp（256 KB 寄存器）与错峰隐藏延迟 | ✅ | 记住“1 张办公桌 CPU vs 64 张工位 GPU SM”+ 烤串错峰类比 |
| 四级内存层次 + HBM vs Global Memory + 跨 SM 通信 | 🔼 | 区分“代码写 Global Memory / 物理经 L2”；补牢 Block 分配给 SM |
| 寄存器用量对性能的双重影响（Spilling + Occupancy） | ✅ | 两条原因一起答：防溢出到 Local Memory + 提 SM 驻留 Warp 数 |
| LLM 推理 GPU 数据流 + Continuous Batching | 🔼 | **下一轮必考**：说清 Continuous Batching 按步动态补位、保住 GEMM |
