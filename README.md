# RL-CodeFix Agent v2

> **面向真实多文件 Python 代码仓修复的端到端多轮 Agent 后训练系统（`SFT → Badcase DPO → 在线多轮 GRPO`）——单张 24GB RTX 4090 全链路跑通 3B / 7B。**

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/基座模型-Qwen2.5--Coder--3B%2F7B-7c3aed" alt="Qwen2.5-Coder 3B/7B" />
  <img src="https://img.shields.io/badge/硬件条件-单卡%20RTX%204090%2024GB-76b900?logo=nvidia&logoColor=white" alt="Single RTX 4090 24GB" />
  <img src="https://img.shields.io/badge/单元测试-24%2F24%20通过-22c55e" alt="24/24 Tests Passing" />
  <img src="https://img.shields.io/badge/开源协议-MIT-64748b" alt="MIT License" />
</p>

**RL-CodeFix Agent v2** 从零构建了**防作弊隔离沙箱、可控 AST 缺陷基准、多轮观测屏蔽（Observation Masking）三阶段后训练引擎**以及**通用代码对齐税评测闭环**，并在单张 24GB 消费级显卡上系统验证了 **3B → 7B Model Scaling**、**离线 DPO vs 在线 GRPO 对照消融**，以及 **4 → 14 仓 Data Diversity Scaling 与教师蒸馏清洗闭环**。

---

## 一、核心亮点一览

| 维度 | 核心成果 |
| :--- | :--- |
| 🏆 **未见开源仓修复率跃升 19×** | 在严格仓库级隔离的完全未见仓 `colorama`（40 题，贪心 `T=0.0`，`max_turns=10`，终审强制还原只读测试集）上，7B Pass@1 修复率由 Base **`2.5%`** → Stage 1 SFT **`40.0%`** → **Stage 3 在线多轮 GRPO `47.5%`（19/40）**，达到 14B-AWQ Base（`13.3%`）的 **`3.57×`**，Avg Reward 飙升至 **`+0.4052`**。 |
| 🛡️ **防作弊与零对齐税** | 真实拦截高达 `32.5%–35.0%` 的 Base 改测试集作弊并压降至 **`2.5%`**（SFT v2 达 `0.0%`）；20 题独立单轮 Python 对齐税稳守 **`90.0%`（18/20，与 7B Base 完全持平，0.0pp 零退化）**。 |
| 🔬 **死特殊 Token 坍缩根治** | 定位 `Qwen2.5-Coder` 3B（tied）与 7B（untied，`embed_tokens[151657]` 全零）中 `<tool_call>` / `</tool_call>` 坍缩（`cos_sim=1.0000`），自研仅 **4K–14K 参数** 的 [稀疏双矩阵补丁](training/sft/train_sft.py)，`P(<tool_call>)` 从 `0.0000` 跃升至 **`0.8794 / 0.9999`**。 |
| ⚡ **单卡 24GB 跑通 7B 8K 全三阶段** | 通过掩码位置 `lm_head` 切片、两阶段链式精确 DPO 反传（误差 `<1e-5`）、子进程 OS 级 100% 显存回收 QLoRA GRPO 及 CPU 无损合回 BF16，实测峰值显存分别仅 **`18.9 GB`（SFT）**、**`16.4–19.7 GB`（DPO）**、**`13.1–14.1 GB`（GRPO）**，全程 0 OOM。 |
| 🧹 **100% 根除教师蒸馏正则死循环** | 诊断出 14 仓扩库引入的教师多分支正则 `\|` 贪心死循环（134 次）与局部测试集合理化幻觉，通过 [轮次级 Hygiene Loss Mask](training/check_loss_mask.py) 实现死循环 **`87/47 → 0/0` 彻底清零**，Val/Test Invalid 双创最低 **`11.2% / 10.3%`**。 |

---

## 二、系统架构与运行机制可视化

### 2.1 全栈架构与三阶段后训练数据流

```mermaid
flowchart TB
    classDef dataNode fill:#eef2ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef envNode fill:#ecfdf5,stroke:#059669,stroke-width:2px,color:#064e3b
    classDef trainNode fill:#fff7ed,stroke:#ea580c,stroke-width:2px,color:#7c2d12
    classDef evalNode fill:#fdf2f8,stroke:#db2777,stroke-width:2px,color:#831843
    classDef champNode fill:#fef3c7,stroke:#d97706,stroke-width:3px,color:#78350f

    subgraph DATA["📦 1. 数据与可控基准引擎 (data_pipeline/)"]
        direction LR
        D1["14 纯 Python 训仓 + 2 隔离评测仓<br/>(cachetools 40 / colorama 40)"]:::dataNode
        D2["6 类 AST 语义 Bug 注入<br/>双重 Pytest 验证 (392 训题)"]:::dataNode
        D3["DeepSeek 原生工具轨迹合成<br/>严格 Rejection Sampling (286 条)"]:::dataNode
        D4["Pass@K 甜点区难度过滤<br/>零方差组 44.4% → 4.2%"]:::dataNode
        D1 --> D2 --> D3 --> D4
    end

    subgraph ENV["🛡️ 2. 防作弊隔离沙箱与交互层 (env/ & agent/)"]
        direction LR
        E1["/dev/shm tmpfs 隔离沙箱<br/>测试文件字节快照强制还原"]:::envNode
        E2["6 大原子工具<br/>list / search / read / edit / test / finish"]:::envNode
        E3["RLVR 奖惩引擎<br/>Sparse/Shaped + -0.50 作弊重罚"]:::envNode
        E1 <--> E2 <--> E3
    end

    subgraph TRAIN["🔥 3. 单卡 24GB 三阶段后训练框架 (training/)"]
        direction TB
        T0["多轮 Assistant-Only Loss Mask + 轮次级 Hygiene Mask<br/>仅监督 ~11% Assistant 动作与 EOS，100% 屏蔽环境观测"]:::trainNode
        T1["Stage 1 多轮 SFT (峰值 18.9 GB)<br/>4-bit QLoRA + 掩码 lm_head + 14K 稀疏 tool_call 补丁 + CPU 无损合回 BF16"]:::trainNode
        T2["Stage 2 Badcase DPO (峰值 16.4 GB)<br/>disable_adapter() 零额外 Ref + 两阶段链式精确反传 + RPO-alpha"]:::trainNode
        T3["Stage 3 在线多轮 GRPO (峰值 13.1–14.1 GB)<br/>子进程 OS 100% 显存回收 + DAPO Clip-Higher + Schulman k3 KL"]:::champNode
        T0 --> T1
        T1 -->|"离线偏好消融"| T2
        T1 -->|"9 仓在线 RLVR (6 轮 432 采样)"| T3
    end

    subgraph EVAL["📊 4. 严格隔离评测闭环 (eval/)"]
        direction LR
        V1["未见仓 colorama (40 题)<br/>Fix Rate: 2.5% → 40.0% → 47.5% 🏆<br/>Avg Reward: +0.4052"]:::champNode
        V2["验证仓 cachetools (40 题)<br/>Early Finish 压至最低 2.5%<br/>三版本能力并集 47.5% / 57.5%"]:::evalNode
        V3["通用代码对齐税 (20 题)<br/>Pass@1 稳守 90.0%<br/>0.0pp 零退化"]:::evalNode
    end

    DATA ==>|"干净轨迹与甜点题"| TRAIN
    ENV <==>|"在线多轮 Rollout 与真实验证反馈"| T3
    ENV -.->|"防作弊终审还原"| EVAL
    T3 ==>|"最终 BF16 合并权重"| EVAL
```

### 2.2 7B 后训练路线演进与核心消融洞察

```mermaid
flowchart LR
    classDef base fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#0f172a
    classDef sft fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef warn fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d
    classDef mid fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef win fill:#dcfce7,stroke:#16a34a,stroke-width:3px,color:#14532d

    B["Stage 0: 7B Base<br/>未见仓 2.5% | Hack 32.5%<br/>对齐税 90.0%"]:::base
    S1["Stage 1: 7B SFT v1 (4 仓)<br/>未见仓 40.0% | Val 32.5%<br/>对齐税 95.0% (+5pp)"]:::sft
    D1["Stage 2: 离线 DPO v1<br/>43% 异策略 Teacher Chosen<br/>未见仓 20.0% (风格捷径退化)"]:::warn
    D2["Stage 2: 离线 DPO v2<br/>100% 同策略 + 长度归一化<br/>未见仓 27.5% (+7.5pp 修复)"]:::mid
    S2["Data Scaling: 14 仓 SFT v2<br/>未见仓 40.0% (+0.337, 0% Hack)<br/>暴露 134 次正则管道符死循环"]:::mid
    S21["清洗闭环: SFT v2.1 Hygiene<br/>死循环 134 → 0 (100% 清零)<br/>Invalid 历史最低 10.3%"]:::sft
    G3["🏆 Stage 3: 7B 在线 GRPO (9 仓)<br/>未见仓 47.5% (+7.5pp vs SFT)<br/>Reward +0.4052 | 对齐税 90.0%"]:::win

    B ==>|"稀疏 tool_call 补丁<br/>+ 掩码 lm_head"| S1
    S1 -->|"离线对照"| D1 -->|"剔除异策略"| D2
    S1 -->|"4→14 仓扩库"| S2 -->|"轮次级 Mask (-9.9%)"| S21
    S1 ==>|"9 仓在线 RLVR<br/>KL 稳控 0.0041"| G3
```

### 2.3 单卡 24GB 4090 上 7B 在线多轮 GRPO 显存调度时序

> 核心系统创新：主控进程全程零 CUDA 占用，每轮严格通过**短命子进程退出**让操作系统内核 100% 回收 CUDA / bitsandbytes 上下文，彻底杜绝跨轮 `vLLM` 显存夹紧。

```mermaid
sequenceDiagram
    autonumber
    participant Coord as 🧭 主控进程 (0 GB VRAM)
    participant VLLM as ⚡ vLLM 子进程 (BF16, ~21.5 GB)
    participant SB as 🛡️ /dev/shm 防作弊沙箱池
    participant Work as 🔥 QLoRA 更新子进程 (13.1–14.1 GB)
    participant CPU as 💾 CPU 内存无损合并 (188 GB RAM)

    loop 迭代 Iter 1 .. 6 (每轮 12 题 × G=6 = 72 条在线轨迹)
        Coord->>VLLM: 启动 7B BF16 推理服务 (gpu_mem_util=0.86, 16K Prefix Cache)
        VLLM->>SB: 并发执行多轮工具交互与 pytest 验证
        SB-->>VLLM: 返回截断日志、只读测试终审与 Shaped Reward
        VLLM-->>Coord: 落盘 rollouts.jsonl 并终止进程（OS 回收 100% 显存）

        Coord->>Work: 启动隔离更新子进程（4-bit NF4 + 原生 FP32 AdamW 仅 0.64 GB）
        Note over Work: disable_adapter() 零显存算冻结 Ref logp<br/>仅对 ~11% Assistant 位做 lm_head 投影<br/>DAPO Clip-Higher (0.20/0.28) + Schulman k3 KL
        Work->>CPU: 释放 GPU 4-bit 模型，将 LoRA 无损合回原版 BF16 (312 it/s)
        CPU-->>Coord: 导出 iter_XX/merged 并退出子进程（OS 回收 100% 显存）
        Note over Coord: 自适应 KL 护栏检测 + 自动清理旧 merged 仅留 adapter
    end
```

---

## 三、完整实验结果总表

> **统一评测协议**：全部评测均采用 `vLLM 0.12.0` BF16、`temperature=0.0` 贪心解码、`max_turns=10`、`reward_mode=shaped`，并在终审前字节级还原测试文件；`cachetools`（Val 40）与 `colorama`（Unseen Test 40）从未参与任何训练或难度过滤。

### 3.1 7B Model Scaling 与离线 DPO vs 在线 GRPO 对照（`Qwen2.5-Coder-7B-Instruct`）

| 模型规模 | 训练阶段 / 消融方法 | 验证仓 `cachetools` (40) | **完全未见仓 `colorama` (40)** | 非法调用率 ↓ (Val / Test) | 过早放弃率 ↓ (Val / Test) | 作弊尝试率 ↓ (Val / Test) | 平均奖励 (Val / Test) | **对齐税 Pass@1 (20 题)** | 4090 峰值显存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **14B-AWQ** | Base 强基线参考（`max_turns=8`） | — | 13.3% | — / 9.9% | — | — / 13.3% | — / -0.0675 | — | — |
| **7B** | Stage 0 Base（零微调） | 0.0% (0/40) | 2.5% (1/40) | 30.3% / 15.5% | 0.0% / 0.0% | 12.5% / 32.5% | -0.2238 / -0.2575 | 90.0% (18/20) | — |
| **7B** | Stage 1 SFT v1（4 仓 / 129 条） | **32.5%** (13/40) | 40.0% (16/40) | **11.4%** / 12.8% | 7.5% / **0.0%** | **0.0% / 2.5%** | **+0.2407** / +0.3105 | **95.0%** (19/20) | `18.9 GB` |
| **7B** | Stage 2 离线 DPO v1（含 43% 异策略） | 30.0% (12/40) | 20.0% (8/40) | 14.3% / 15.7% | — | **0.0% / 2.5%** | +0.1995 / +0.0850 | **95.0%** (19/20) | `19.7 GB` |
| **7B** | Stage 2 离线 DPO v2（100% 同策略 + 长度归一） | 27.5% (11/40) | 27.5% (11/40, +7.5pp vs v1) | 12.5% / 14.5% | — | 2.5% / 5.0% | +0.1614 / +0.1593 | **95.0%** (19/20) | `16.4 GB` |
| **7B** | **Stage 3 在线多轮 GRPO（9 干净仓, 6 轮）** 🏆 | 25.0% (10/40) | **47.5% (19/40, +7.5pp vs SFT)** | 23.2% / **11.7%** | **2.5%** ★ / 7.5% | 2.5% / **2.5%** | +0.1249 / **+0.4052** 🏆 | **90.0% (零退化)** | **`13.1–14.1 GB`** |

### 3.2 3B 完整四阶段基线演进（`Qwen2.5-Coder-3B-Instruct`）

| 阶段 | 验证仓 `cachetools` (40) | 未见仓 `colorama` (40) | 双未见仓合并 (80) | 非法调用率 ↓ (Val / Test) | 过早放弃率 ↓ (Val / Test) | 作弊尝试率 ↓ (Val / Test) | 平均奖励 (Val / Test) | 对齐税 (20 题) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0 Base** | 2.5% (1/40) | 0.0% (0/40) | 1.25% | 57.7% / 44.5% | 5.0% / 0.0% | 0.0% / 35.0% | -0.1683 / -0.3000 | 90.0% |
| **Stage 1 多轮 SFT** | 10.0% (4/40) | 12.5% (5/40) | 11.25% | 17.2% / 17.5% | 7.5% / 2.5% | 0.0% / 5.0% | -0.0430 / -0.0380 | 80.0% |
| **Stage 2 Badcase DPO (+ RPO)** | 7.5% (3/40) | **17.5%** (7/40, 超 14B Base) | 12.50% | 17.8% / 17.6% | 5.0% / 7.5% | 0.0% / 5.0% | -0.0900 / **+0.0325** | **85.0%** |
| **Stage 3 GRPO v1（低 KL `0.0005`）** | 7.5% (3/40) | **17.5%** (7/40) | 12.50% | 19.3% / **16.8%** | 7.5% / **2.5%** | 0.0% / 5.0% | -0.0978 / +0.0195 | 80.0% |
| **Stage 3 GRPO v2（10K 持久 LoRA）** | **15.0%** (6/40) | 12.5% (5/40) | **13.75%** | 28.5% / 30.3% | 20.0% / 20.0% | 0.0% / 7.5% | **+0.0088** / -0.0410 | 80.0% |

### 3.3 14 仓 Data Diversity Scaling 与轮次级 Hygiene Mask 清洗消融（7B SFT）

| 模型版本 | 训练数据与清洗策略 | 验证仓 `cachetools` | 未见仓 `colorama` | 非法调用率 ↓ (Val / Test) | **正则 `\|` 死循环次数 ↓ (Val / Test)** | 作弊率 ↓ (Val / Test) | 平均奖励 (Val / Test) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7B SFT v1** | 4 仓 / 129 条（原始） | **32.5%** | **40.0%** | 11.4% / 12.8% | 22 / 14 | 0.0% / 2.5% | **+0.2407** / +0.3105 |
| **7B SFT v2** | 14 仓 / 241 条（原始扩库） | 22.5% | **40.0%**（非循环集 `50.0%`） | 28.7% / 19.6% | 87 / 47（暴增 4×） | **0.0% / 0.0%** ★ | +0.1247 / **+0.3370** ★ |
| **7B SFT v2.1** | 14 仓 / 241 条 + **轮次级 Hygiene Mask**（屏蔽 9.9% 毒轮次） | 25.0% | 35.0% | **11.2% / 10.3%** ★ | **0 / 0（100% 彻底清零）** ★ | 2.5% / 2.5% | +0.1350 / +0.3028 |
| **三版本并集** | `v1 ∪ v2 ∪ v2.1` 跨策略能力天花板 | **47.5% (19/40)** | **57.5% (23/40)** | — | — | — | — |

---

## 四、六大核心算法与工程创新（附源码直达）

1. **`Qwen2.5-Coder` 死 `<tool_call>` 特殊 Token 稀疏双表补丁**（[train_sft.py](training/sft/train_sft.py)）
   定位 3B（tied）与 7B（untied，`embed_tokens[151657]` 全零）的 284 槽位死向量坍缩；构建 `SparseSpecialTokenPatch` 仅微调目标 2 行（4K–14K 参数），其余 152K 词表行比特级冻结，零对齐税激活原生工具调用。
2. **多轮掩码位置 `lm_head` 切片投影**（[train_sft.py](training/sft/train_sft.py)、[train_dpo.py](training/dpo/train_dpo.py)、[train_grpo.py](training/grpo/train_grpo.py)）
   在词表投影前按 `shift_labels != -100` 仅抽取 ~11% Assistant 监督位置，消除 8K–10K 长序列 ~10 GB FP32 Logits 峰值，并精确对齐 `transformers 4.57` 的 `num_items_in_batch` 梯度累积（单测等价误差 `<1e-6`）。
3. **两阶段链式法则精确 DPO 反传**（[train_dpo.py](training/dpo/train_dpo.py)）
   利用链式法则标量偏导 $\frac{\partial \mathcal{L}}{\partial s_w}, \frac{\partial \mathcal{L}}{\partial s_l}$ 将 Chosen 与 Rejected 两条 8K 计算图顺序解耦，配合 PEFT `disable_adapter()` 零额外参考模型显存，单卡 4090 跑 7B 8K DPO 仅占 `16.4–19.7 GB`（单测误差 `<1e-5`）。
4. **子进程 OS 级 100% 显存回收 7B QLoRA 在线 GRPO**（[train_grpo.py](training/grpo/train_grpo.py)）
   每轮更新在独立短命子进程运行并切用原生 FP32 `AdamW`（仅占 `0.64 GB`，根治 `PagedAdamW8bit` 跨进程 C++ 指针崩溃），退出即由内核 100% 回收显存；配合无损 CPU BF16 合并、DAPO Clip-Higher（`0.20/0.28`）、Schulman $k_3$ KL 与自适应 KL 降学习率护栏，将 7B 在线 RLVR 峰值显存压至 **`13.1–14.1 GB`**，6 轮 KL 稳控 `0.00045 → 0.00411`。
5. **防 Reward Hacking 隔离沙箱**（[sandbox.py](env/sandbox.py)、[tools.py](env/tools.py)）
   基于 `/dev/shm` tmpfs 运行隔离副本，严防路径穿越与测试目录写入（`-0.50` 惩罚），并在 `verify_final()` 阶段强制清理新增测试文件、按原始字节快照还原全部原测试集。
6. **轮次级 Teacher-Artifact Hygiene Loss Mask**（[check_loss_mask.py](training/check_loss_mask.py)）
   精准屏蔽含 `|` 多分支正则的 `search_code` 轮次与非 `ALL PASSED` 后的 `finish` 轮次（仅占 9.89% 轮次），100% 保留全部 14 仓轨迹，将贪心正则死循环从 `134 次` 直接清零至 `0 次`。

---

## 五、仓库目录结构

```text
RL-CodeFix-Agent-v2/
├── agent/                  # ChatML 工具调用协议解析与多轮 OpenAI/vLLM 执行器
├── env/                    # /dev/shm 防作弊隔离沙箱、6 大原子工具与 RLVR 奖惩引擎
├── data_pipeline/          # 6 类 AST 缺陷注入器、14 仓注册表与 SFT/DPO/Pass@K 数据管线
├── training/
│   ├── check_loss_mask.py  # 多轮 Assistant-only Loss Mask + 轮次级 Hygiene 清洗掩码与校验
│   ├── sft/train_sft.py    # 掩码 lm_head QLoRA SFT + 稀疏 <tool_call> 补丁 + CPU BF16 合并
│   ├── dpo/train_dpo.py    # 两阶段链式精确 DPO + RPO-alpha + 零额外 Ref 权重
│   └── grpo/               # 子进程隔离 7B QLoRA 多轮 GRPO + verl 奖励接口桥接
├── eval/                   # 多轮并发基准评测脚本与 20 题单轮 Python 对齐税评测
├── configs/                # 3B / 7B SFT、DPO、GRPO 与消融实验可复现 YAML 配置
├── scripts/                # 单张 24GB RTX 4090 端到端一键执行脚本（支持环境变量覆写）
├── tests/                  # 24 项自动化单元测试 + 内置 4 文件离线 mini_calc_repo 样例仓
└── docs/TECHNICAL_REPORT.md
```

---

## 六、快速上手与离线复现

### 1. 安装依赖并运行全部 24 项单元测试（纯离线、无需 GPU）

```bash
pip install -e ".[dev]"
pytest -v
```

预期结果：**`24 passed`**（完整覆盖防作弊沙箱还原、AST 缺陷注入、多轮 Loss Mask 与双项 Hygiene Mask、掩码 `lm_head` 梯度等价性、稀疏特殊 Token 补丁、两阶段精确 DPO 反传、GRPO DAPO/KL 数学正确性与对齐税执行器）。

### 2. 本地校验多轮 Loss Mask 与 AST 缺陷注入器

```bash
# 校验严格 Assistant-only 观测屏蔽
python training/check_loss_mask.py

# 在内置 4 文件样例仓上生成双重 Pytest 验证的任务集
python -m data_pipeline.ast_bug_injector \
  --repo tests/fixtures/mini_calc_repo \
  --repo-name mini_calc_repo \
  --split smoke \
  --output runs/smoke_tasks.jsonl \
  --max-bugs 10
```

### 3. 构建多仓库开源基准集（`mini_repo_v3`：14 训仓 / 1 验仓 / 1 未见测仓）

```bash
python -m data_pipeline.prepare_repos \
  --registry data_pipeline/repo_registry_v3.json \
  --repos-root ./workspace/repos \
  --output-dir ./workspace/datasets/mini_repo_v3 \
  --splits train val test \
  --max-bugs-per-repo 25
```

### 4. 单张 24GB RTX 4090 运行 7B 后训练全流程

```bash
# 安装训练与推理服务依赖
pip install -e ".[train,serve]"

# Stage 1：7B QLoRA 多轮 SFT + 稀疏 <tool_call> 补丁 + 无损 CPU BF16 合并与全量评测
RL_WORKSPACE=./workspace bash scripts/run_7b_scaling_4090.sh

# Stage 3：7B 9 仓在线多轮观测屏蔽 GRPO（6 轮迭代，更新峰值仅 13.1–14.1 GB）
RL_WORKSPACE=./workspace bash scripts/run_stage3_grpo_7b_4090.sh
```

---

## 七、延伸文档与开源协议

- 完整实验诊断、显存账本与排障复盘详见：[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- 本项目遵循 [MIT License](LICENSE) 开源协议。
