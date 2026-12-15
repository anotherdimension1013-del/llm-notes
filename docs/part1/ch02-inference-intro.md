# 第 2 章 推理入门

> 课程原文：[zero-to-sglang · 第 2 章 推理入门](https://github.com/datawhalechina/zero-to-sglang)

## 1. 一分钟因果主线

> **为何必做优化**：训练是一次性投入（$6ND$），推理面向海量用户是长期边际成本（$2N$）；训练靠标准答案 + 因果掩码**并行**更新参数，推理靠自身输出**步间串行、步内并行**。
> **如何定位瓶颈**：GPU 性能受算力天花板 $P_{\text{peak}}$ 与带宽天花板 $B \cdot \text{AI}$ 共同制约，**Roofline 拐点 $= P_{\text{peak}} / B$**（A100 约 195 FLOP/Byte）。
> **两阶段分化根因**：BF16 每参数搬运 2 Bytes、服务 1 token 算 2 FLOPs → **Prefill** 搬 1 遍权重服务 $N$ 个 token（$\text{AI} \approx N$，易进 **Compute-bound**）；**Decode** 搬 1 遍权重只服务 1 个 token（$\text{AI} \approx 1$，严重 **Memory-bound**）。
> **真实场景放大**：Agent 工具循环、多轮对话与 RAG 让上下文暴涨，双重引爆 **重复 Prefill（TTFT 飙升）** 与 **KV Cache 膨胀（Decode 带宽变慢 + 显存挤占 batch size）**。
> **工程对症解法**：Prefill 拼算力（算子融合、Tensor Core、**Prefix Caching 消重算**）；Decode 省搬运或提复用（**权重量化**、**GQA/KV 量化**、**Batching 均摊权重读取**）。

## 2. 核心推演与定量锚点

### 2.1 训练 vs 推理：差异、成本与协作

单步预测数学形式完全一致：$P(\text{token}_i \mid \text{token}_1, \dots, \text{token}_{i-1})$，差别在**前文来源**与**是否更新参数**：

| 维度 | 训练（Training） | 推理（Inference） |
|---|---|---|
| **前文来源** | 标注数据的真实序列（Teacher Forcing） | 用户 Prompt + 模型自己已生成的 token |
| **并行方式** | 配合 **causal mask**，整句所有位置**一次并行**算完 | **步间串行**（前后输出强耦合）、**步内并行**（矩阵运算并行） |
| **计算与更新** | 前向 $2N$ + 反向求梯度 $4N = 6N$；用**交叉熵损失** $-\log P(\text{正确 token})$ 算梯度更新参数 | 仅前向 $2N$，参数固定，不跑反向传播 |
| **成本量级（8B BF16）** | Scaling Law 20:1 需 160B tokens → $6ND \approx 7.7 \times 10^{21}$ FLOPs（一次性数十万美元） | 512+128 tokens 仅约 $10^{13}$ FLOPs；但**日均百万请求一年总账单反超训练** |

- **两者关系：设计时绑定，运行时协作**
  - **设计时绑定**：架构参数定死显存底线（70B FP16 仅权重 140 GB）；**GQA** 必须在训练前定好（MHA 训完不能部署时硬改）；想上 INT8 量化少掉点，最好在训练期做 **QAT（量化感知训练）**。
  - **运行时协作**：训练本身离不开推理——每轮验证集评估、后训练 **RL（PPO/GRPO）** 中策略模型先推理采样再打分更新参数。

### 2.2 Prefill vs Decode 定量对比

一个 token 的生命周期：`请求调度 → Prefill（一次并行算完 Prompt，写初始 KV，吐第 1 个新词）→ Decode（逐词自回归循环，读权重 + 读/追加 KV，直到 EOS）→ 解码返回文本`。

以 **LLaMA-7B（BF16，32 层，$d=4096$，权重 14 GB）** 在 **A100 40GB（峰值 312 TFLOPS，HBM 带宽 1.6 TB/s）** 处理 Prompt $N = 3000$ tokens 为例：

| 对比维度 | **Prefill**（一次处理 3000 tokens） | **Decode**（生成第 1 个新词，历史 $S=3000$） |
|---|---|---|
| **单层 FLOPs** | $24Nd^2 + 4N^2d$（长文本时二次项 $4N^2d$ 加速暴涨） | $24d^2 + 4Sd$ |
| **32 层总计算量** | **43.4 TFLOPs**（理论算力耗时约 140 ms） | **14.4 GFLOPs**（小 **3000 倍**，理论算力仅 **0.05 ms**） |
| **显存搬运量** | 读权重 14 GB + 写 KV 1.5 GB ≈ **15.5 GB** | 读权重 14 GB + 读 KV 1.5 GB ≈ **15.5 GB** |
| **理论访存耗时** | 约 9.7 ms（计算 >> 访存，算力饱和） | **约 9.7 ms**（访存是计算的近 **200 倍**，算力干等） |
| **随长度变化** | 线性项主导，超长时 Attention 二次项拉爆 | KV 每 token 涨 0.5 MB（生成 2000 词后涨到 2.5 GB），带宽与容量双承压 |

### 2.3 Roofline Model：从零推导与瓶颈判定

任何任务同时受**算力天花板 $P_{\text{peak}}$**（FLOP/s）和**带宽天花板 $B$**（Byte/s）限制。定义任务计算密度——**算术强度（Arithmetic Intensity, AI）**：

$$\text{AI} = \frac{\text{总浮点运算量 } W\text{ (FLOPs)}}{\text{总显存访问量 } Q\text{ (Bytes)}}$$

实际可达性能取两大上限的短板，画出来就是“斜坡 + 平顶”的屋顶线：

$$P_{\max}(\text{AI}) = \min\bigl(P_{\text{peak}},\; B \times \text{AI}\bigr), \qquad \text{硬件拐点} = \frac{P_{\text{peak}}}{B}$$

```
实际性能 (FLOP/s)
  ^
  |               _________________  ← 屋顶 = P_peak (Compute-bound，AI ≥ 拐点)
  |              /
  |             / ← 斜坡 = B × AI (Memory-bound，AI < 拐点，搬运比计算慢)
  |            /
  +-----------*---------------------> 算术强度 AI (FLOP/Byte)
            拐点 (A100 = 312 / 1.6 ≈ 195)
```

- **时间视角等价推导**：$t_{\text{memory}} > t_{\text{compute}} \iff \frac{Q}{B} > \frac{W}{P_{\text{peak}}} \iff \text{AI} < \text{拐点}$。
- **GEMM 规律**：$A(M\times K)\times B(K\times N)$（BF16）的 $\text{AI} = \frac{MKN}{MK+KN+MN}$ → 矩阵越大（token 数 / batch size 越大），数据复用率越高，AI 越高。
- **LLaMA-7B on A100（batch=1，拐点 195）**：
  - **Prefill**：$\text{AI} = \frac{24Nd^2 + 4N^2d}{24d^2 + 4Nd} \approx N$（$N=100$ 时 AI 约 100；$N \ge 200$ 或增大 batch 跨过拐点进入 **Compute-bound**）。
  - **Decode**：$\text{AI} = \frac{24d^2 + 4Sd}{24d^2 + 4d + 4Sd} \approx 1$（无论 $S$ 多大都死卡约 1，远低于 195 → 严重 **Memory-bound**）。

### 2.4 真实场景瓶颈放大器

| 场景 | 触发机制 | 放大后的核心瓶颈 |
|---|---|---|
| **Agent 协作** | `生成 → 调工具 → 返回长结果 → 再推理` 高频循环；多 Agent 串行传递消息 | 每轮工具返回都触发**重复 Prefill** 与上下文膨胀；串行 Agent 互相等待放大排队与端到端延迟 |
| **多轮对话 / RAG** | 每轮拼接历史对话 + RAG 检索注入大段金融/业务文档 | ① **Prefill 延迟（TTFT）线性增长**（超长时二次项加剧）；② **KV Cache 显存暴涨**（如 100K 上下文占数十 GB）→ 既拖慢 Decode 访存，又挤占并发 **batch size** 拖垮总吞吐 |

## 3. 我的直觉锚点

- **BF16 一行算账（5 秒推全章所有 AI）**：
  - 每 1 个 BF16 参数搬一次占 **2 Bytes**，服务 1 个 token 做 1 乘 1 加 = **2 FLOPs**。
  - **Decode（单请求）**：搬 1 遍权重服务 1 个词 → $2/2 = \mathbf{1}$；读历史 KV 同理也是 $2/2 = \mathbf{1}$。
  - **Prefill（长度 $N$）**：搬 1 遍权重服务 $N$ 个词 → $2N/2 = \mathbf{N}$。
  - **Decode Batching（$B$ 并发）**：搬 1 遍权重服务 $B$ 个词 → 权重 AI 从 1 涨到 $\mathbf{B}$。
  - **INT4 量化（0.5 Byte/参数）**：单请求权重 AI 从 $2/2=1$ 涨到 $2/0.5 = \mathbf{4}$（理论近 4 倍提速）。
- **显存容量 vs 显存带宽开销**：厨师 = GPU 算力，仓库 = HBM 显存，传送带最大运速 = 显存带宽。**容量**决定仓库装不装得下（防 OOM）；**带宽开销**决定每步往厨房搬数据要等几毫秒（决定 Decode TPOT）。
- **Batching 复用权重 = CUDA 分块矩阵乘法（Tiled GEMM）**：Batch=1 是 GEMV（权重 tile 搬进 Shared Memory 只乘 1 行就扔）；Batch=B 升级为 GEMM（同一块权重 tile 在 Shared Memory / Register 里复用 $B$ 次，HBM 只读 1 遍）。
- **Prefill 与 Decode 交界处的精确 KV 时序**：
  ```
  [Prefill] 输入 [今天, 天气, 真]（只做 1 次并行前向，无自回归循环）
            → 写 KV: [KV(今天), KV(天气), KV(真)] → 用末位输出吐第 1 个新词 "好"
  [Decode1] 只输入 [好]
            → 算好自己的 Q/K/V 并追加进 KV → 用 Q(好) 读全部 4 个 KV 做 Attention → 吐 "！"
  ```
- **工程选卡直觉**：看重长文本 Prefill / 高并发吞吐盯**峰值算力（TFLOPS）**；看重低延迟 Decode 盯**HBM 显存带宽（TB/s）**与显存容量。

## 4. 易错排雷（❌ 误区 → ✅ 正解）

- **Batching 权重流量与复用对象**：❌ “batch=32 会让权重流量变成 $32\times 14\text{ GB}$，且复用的是相似请求的 KV” → ✅ 权重依然**只读 1 遍（14 GB）**，Batching 复用的是**模型权重**；复用相似前缀 KV 是 **Prefix Caching**。Batch=32 真正暴涨的是**各自独立的 KV Cache（容量 + 带宽）**。
- **GQA vs MQA**：❌ “GQA 是 32 个 Q 头全部共用 1 组 KV” → ✅ 全部共用 1 组是 **MQA**；**GQA（Grouped-Query Attention，分组查询注意力）** 是分组共享（如 32 Q : 8 KV，每 4 个 Q 共用 1 组），在显存与精度间折中。
- **Prefill 与 Decode 算力利用率差异根因**：❌ 只说“Prefill 写 KV、Decode 读 KV” → ✅ 真正根因是**同一份 14 GB 权重被复用了多少次**（Prefill 搬一次服务 3000 个词，Decode 搬一次只服务 1 个词）。
- **INT4 量化为何实际略低于 4 倍**：只量化了权重，未压缩的 **KV Cache 仍占带宽**（长文本时占比更大），且存在 **INT4 转 BF16 的反量化开销**。
- **长上下文场景遗漏后半段瓶颈**：不止 Prefill 变慢（TTFT 升），KV Cache 膨胀还会连锁导致 **Decode 读 KV 变慢（TPOT 升）** + **并发 batch size 被迫缩小（吞吐跌）**。

## 5. 面试口述卡（合上自测）

<details>
<summary><strong>Q1：训练和推理的本质区别是什么？为什么训练能并行、推理生成必须串行？</strong></summary>

- **一句话结论**：单步数学形式都是预测下一个 token 的条件概率，但训练靠“标准答案 + 因果掩码”一次并行更新参数，推理靠“自身生成结果”步间串行只做前向。
- **因果展开**：
  1. **并行性**：训练时手握完整标准答案（Teacher Forcing），配合 causal mask 遮住未来词，所有位置互不依赖模型输出，一次大矩阵乘法并行算完；推理生成必须把第 $i$ 个生成词拼回上下文才能算第 $i+1$ 个，步间强耦合只能串行（但单步内部矩阵计算并行）。
  2. **计算与成本**：训练需前向 $2N$ + 交叉熵反向传播 $4N = 6N$，是一次性投入；推理仅前向 $2N$，但面向海量用户的长期累计成本会反超训练。
- **常见追问（设计时绑定 vs 运行时协作）**：MHA 训完不能部署硬改 GQA、INT8 最好训练期做 QAT 叫“设计时绑定”；验证集评估与 RL（PPO/GRPO）采样打分叫“运行时协作”。

</details>

<details>
<summary><strong>Q2：用 Roofline Model 解释为什么 Prefill 偏向 Compute-bound，而 Decode 严重 Memory-bound？</strong></summary>

- **一句话结论**：GPU 性能受 $\min(P_{\text{peak}}, B \cdot \text{AI})$ 限制，A100 拐点约 195 FLOP/Byte；Prefill 的算术强度随长度 $N$ 线性增长极易过拐点，而单请求 Decode 死死卡在约 1，99% 时间在等显存搬运。
- **因果展开（BF16 一行算账）**：
  1. BF16 每参数搬运占 2 Bytes，每服务 1 个 token 做 2 FLOPs；
  2. **Prefill** 搬 1 遍权重同时服务 $N$ 个 token，权重高度复用，$\text{AI} \approx N$；
  3. **Decode** 每步只生成 1 个 token，仍要读全部权重和全部历史 KV，每搬 2 Bytes 只算 2 FLOPs，$\text{AI} \approx 1$。
- **定量举例**：LLaMA-7B（14 GB 权重）跑 A100 处理 3000 tokens，Prefill 与 Decode 搬运量都是约 15.5 GB（访存约 9.7 ms），但 Prefill 算 43.4 TFLOPs（约 140 ms，算力满载），Decode 只算 14.4 GFLOPs（0.05 ms，算力闲置）。

</details>

<details>
<summary><strong>Q3：Decode 阶段增大 Batch Size 为什么能提高吞吐？代价是什么？</strong></summary>

- **一句话结论**：把多个请求的 Decode 打包成 batch，能让同一份模型权重在片上复用 $B$ 次、均摊 HBM 读取成本，但会线性放大独立 KV Cache 的显存容量与带宽压力。
- **因果展开**：
  1. 底层类似 CUDA 分块矩阵乘法（Tiled GEMM）：batch=1 是 GEMV，权重块搬进 Shared Memory 只乘 1 行就扔；batch=$B$ 升级为 GEMM，HBM 依然只读 1 遍权重（14 GB），却同时服务 $B$ 个请求，权重部分 AI 从 1 拉升到 $B$；
  2. **新瓶颈**：模型权重可共享，但 $B$ 个请求各自的 KV Cache 不能共享（除非前缀相同），显存容量极易 OOM，且每步读 KV 的带宽开销放大 $B$ 倍。
- **常见追问**：Batching 复用的是**模型权重**，Prefix Caching 复用的才是**公共前缀的 KV Cache**。

</details>

<details>
<summary><strong>Q4：单请求 Decode 做 BF16 → INT4 量化理论能快几倍？换一张算力翻倍但带宽不变的新卡会怎样？</strong></summary>

- **一句话结论**：INT4 理论提速近 **4 倍**（实际略低）；换算力翻倍但带宽不变的卡，**单请求 Decode 几乎不变，长 Prompt Prefill 明显提速**。
- **因果展开**：
  1. 单请求 Decode 严重 memory-bound，耗时卡在权重搬运；BF16（2 Bytes）压到 INT4（0.5 Bytes）使搬运量缩至 1/4，故理论近 4 倍；实际略低是因为 **KV Cache 仍占带宽** + **反量化开销**。
  2. 算力翻倍只抬高 Roofline 屋顶，不改变斜坡斜率（带宽）→ 卡在斜坡上的单请求 Decode 不受益，已在屋顶上的长 Prompt Prefill 直接受益。
- **工程启示**：选卡时低延迟 Decode 盯 **HBM 带宽**，长文本 Prefill 盯 **峰值算力**。

</details>

<details>
<summary><strong>Q5：Agent 工具调用或 RAG + 长多轮对话场景的主要推理瓶颈在哪？怎么优化？</strong></summary>

- **一句话结论**：上下文持续膨胀引发“**重复 Prefill 拖慢 TTFT**”和“**KV Cache 膨胀拖慢 Decode 带宽 + 挤压并发吞吐**”双重瓶颈，需要业务层与引擎层打组合拳。
- **因果展开**：
  1. **Prefill 端**：工具返回长文本、RAG 注入大段文档、多轮历史累积，每轮重算让 TTFT 线性甚至二次增长；多 Agent 串行传递还叠加通信与等待延迟；
  2. **Decode / 吞吐端**：超长上下文（如 100K tokens）的 KV Cache 占数十 GB 显存，既加长 Decode 每步读 KV 耗时，又压低并发 batch size 导致 GPU 利用率下滑。
- **优化组合拳**：
  - **业务层**：压缩上下文（RAG Rerank 精排、早期历史摘要/滑动窗口裁剪）；
  - **引擎/模型层**：**Prefix Caching（SGLang RadixAttention）** 复用共享前缀消除重复 Prefill + **GQA / KV Cache 量化**降显存与带宽压力。

</details>

## 6. 复习追踪

| 知识点 | 状态 | 下一轮重点 |
|---|---|---|
| Batching 权重复用（CUDA 类比）与显存瓶颈 | ✅ | 保持“权重复用 vs 前缀 KV 复用”清晰边界 |
| 训练并行（Teacher Forcing + causal mask）与 Loss/梯度 | ✅ | 顺口带出“causal mask”和“交叉熵” |
| GQA vs MQA 与“设计时绑定” | 🔼 | **重点纠偏**：Grouped 是分组（32:8），全员共用 1 组是 MQA |
| Roofline Model 推导（$\min$ 公式与拐点） | ❌ | **下一轮必考**：能 5 秒自己推出拐点 $= P_{\text{peak}}/B$ |
| Prefill / Decode 的 AI（约 $N$ vs 约 1） | ❌ | **下一轮必考**：用“BF16 2 Bytes / 2 FLOPs”一行心算推出 |
| INT4 量化（略低于 4 倍）与选卡启示 | 🔼 | 记住“KV 带宽 + 反量化”和“Prefill 看算力、Decode 看带宽” |
| 训练/推理成本量级与“运行时协作” | ✅ | 记住运行时协作 2 例：验证集评估、RL 采样打分 |
| Agent / 多轮 / RAG 全链路瓶颈与组合优化 | ✅ | 补全“KV 挤压 batch size 降吞吐”和引擎层前缀缓存 |
