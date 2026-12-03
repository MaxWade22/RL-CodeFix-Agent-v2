# RL-CodeFix Agent v2

> **End-to-End Multi-Turn Post-Training (`SFT → Badcase DPO → Online Multi-Turn GRPO`) for Real-World Python Code Repair Agents on a Single 24GB RTX 4090.**

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Backbone-Qwen2.5--Coder--3B%2F7B-7c3aed" alt="Qwen2.5-Coder 3B/7B" />
  <img src="https://img.shields.io/badge/Hardware-Single%20RTX%204090%2024GB-76b900?logo=nvidia" alt="Single 24GB RTX 4090" />
  <img src="https://img.shields.io/badge/Tests-24%2F24%20Passing-22c55e" alt="24/24 Tests Passing" />
  <img src="https://img.shields.io/badge/License-MIT-slate" alt="MIT License" />
</p>

**RL-CodeFix Agent v2** 是一个面向真实多文件 Python 开源代码仓修复任务的**全栈多轮 Agent 后训练（Post-Training / RLVR）系统**。项目在**单张 24GB RTX 4090** 约束下，从底层自研防作弊隔离沙箱、可控 AST 基准、多轮观测屏蔽（Observation Masking）三阶段训练引擎（SFT / DPO / 在线 GRPO），系统完成 **3B → 7B Model Scaling**、**离线偏好优化 vs 在线 RLVR 消融**、以及 **4 → 14 仓 Data Diversity Scaling 与教师蒸馏清洗闭环**。

---

## Key Highlights

- **未见开源仓修复率跃升 19×**：在严格仓库级隔离的完全未见开源仓 `colorama`（40 题，贪心 `T=0.0`，`max_turns=10`，终审强制还原只读测试集）上，7B Pass@1 Fix Rate 从 Base **`2.5%`** → Stage 1 SFT **`40.0%`** → **Stage 3 Online Multi-Turn GRPO `47.5%` (19/40)**（达 14B-AWQ Base 的 **`3.57×`**），Avg Reward 达到 **`+0.4052`**，作弊率从 `32.5%` 压降至 `2.5%`，且 20 题单轮通用代码对齐税稳守 **`90.0%`（0.0pp 零退化）**。
- **定位并根治 `Qwen2.5-Coder` 死特殊 Token 坍缩**：实测发现 3B（tied）与 7B（untied，`embed_tokens[151657]` 全零）中 `<tool_call>` / `</tool_call>` 与 284 个未用词表槽位坍缩（`cos_sim=1.0000`），自研仅 **4K–14K 参数**的 [SparseSpecialTokenPatch](training/sft/train_sft.py) 实现 0 对齐税精准激活（`P: 0.0000 → 0.8794 / 0.9999`）。
- **单卡 24GB 4090 跑通 7B 8K 多轮全三阶段（0 OOM）**：通过掩码位置 `lm_head` 切片、两阶段链式精确 DPO 反传（梯度误差 `<1e-5`）、子进程 OS 级 100% 显存回收 4-bit QLoRA GRPO 及 CPU 无损合回 BF16，实测峰值显存分别仅 **`18.9 GB`（SFT）**、**`16.4–19.7 GB`（DPO）**、**`13.1–14.1 GB`（GRPO）**。
- **数据工程闭环 100% 消除教师蒸馏死循环**：定量诊断出 14 仓扩库引入的教师多分支正则 `|` 贪心死循环（134 次）与局部测试集 `FAILED→finish` 合理化幻觉，通过 [轮次级 Hygiene Loss Mask](training/check_loss_mask.py) 将死循环 **`87/47 → 0/0` 彻底清零**，Val/Test Invalid Rate 压至全项目最低 **`11.2% / 10.3%`**。
- **完整工程化与可复现验证**：配备 `24/24` 自动化单元测试（覆盖防作弊沙箱、AST 注入、Loss Mask、梯度数学等价性与混合精度 GRPO），详见深度报告 [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)。

---

## System Architecture

```mermaid
flowchart TD
    subgraph Data["1. Data & Controllable Benchmark (data_pipeline/)"]
        R["14 Pure-Python Train Repos + 2 Strictly Held-Out Repos (cachetools / colorama)"]
        AST["6-Family AST Bug Injector + Double Pytest Verification (392 Train / 40 Val / 40 Test)"]
        TS["Teacher Multi-Turn Synthesis + Strict Rejection Sampling"]
        DF["Pass@K Goldilocks Difficulty Filter + On-Policy Badcase DPO Builder"]
        R --> AST --> TS --> DF
    end

    subgraph Env["2. Anti-Hacking Sandbox & Protocol (env/ & agent/)"]
        SB["CodeFixSandbox (/dev/shm tmpfs + Immutable Test Byte-Snapshot Restore)"]
        TL["6 Atomic Tools: list_files / search_code / read_file / edit_file / run_tests / finish"]
        RW["RLVR Reward Engine (Sparse / Shaped + -0.50 Hack Penalty)"]
        RN["MultiTurnRunner (ChatML Wire Alignment + Dynamic max_tokens Shrink)"]
        SB --- TL --- RW --- RN
    end

    subgraph Train["3. Single-24GB 3-Stage Post-Training (training/)"]
        LM["Multi-Turn Assistant-Only Loss Mask + Turn-Level Hygiene Mask"]
        S1["Stage 1 SFT: 4-bit QLoRA + Masked lm_head + Sparse <tool_call> Patch + CPU BF16 Merge"]
        S2["Stage 2 DPO: disable_adapter() Zero-Ref + Two-Phase Exact Backward + RPO-alpha"]
        S3["Stage 3 GRPO: Subprocess OS VRAM Reclamation + DAPO Clip-Higher + Schulman k3 KL"]
        LM --> S1 --> S2 --> S3
    end

    subgraph Eval["4. Closed-Loop Evaluation (eval/)"]
        EB["Concurrent Multi-Turn Bench (Pass@1 / Invalid / Early Finish / Hack / Reward)"]
        AT["20-Task Executable Python Alignment Tax Bench"]
    end

    Data --> Train
    Env <--> Train
    Train --> Eval
    Env --> Eval
```

---

## Experimental Results

> 所有评测均使用 **`vLLM 0.12.0` BF16 推理、`temperature=0.0`、`max_turns=10`、`reward_mode=shaped`**，并在 `verify_final()` 阶段强制还原不可变测试快照；`cachetools`（Val 40）与 `colorama`（Unseen Test 40）严格独立、从未参与任何训练或难度过滤。

### 1. 7B Model Scaling & Offline DPO vs. Online GRPO (`Qwen2.5-Coder-7B-Instruct`)

| Scale | Stage / Method | Val Fix (`cachetools`, 40) | **Unseen Test Fix (`colorama`, 40)** | Invalid ↓ (Val / Test) | Early Finish ↓ (Val / Test) | Hack ↓ (Val / Test) | Avg Reward (Val / Test) | **Alignment Tax (20)** | Peak VRAM (4090) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **14B-AWQ** | Base Reference (`max_turns=8`) | — | 13.3% | — / 9.9% | — | — / 13.3% | — / -0.0675 | — | — |
| **7B** | Stage 0 Base | 0.0% (0/40) | 2.5% (1/40) | 30.3% / 15.5% | 0.0% / 0.0% | 12.5% / 32.5% | -0.2238 / -0.2575 | 90.0% (18/20) | — |
| **7B** | Stage 1 SFT v1 (4 repos, 129 trajs) | **32.5%** (13/40) | 40.0% (16/40) | **11.4%** / 12.8% | 7.5% / **0.0%** | **0.0% / 2.5%** | **+0.2407** / +0.3105 | **95.0%** (19/20) | `18.9 GB` |
| **7B** | Stage 2 DPO v1 (43% off-policy Teacher) | 30.0% (12/40) | 20.0% (8/40) | 14.3% / 15.7% | — | **0.0% / 2.5%** | +0.1995 / +0.0850 | **95.0%** (19/20) | `19.7 GB` |
| **7B** | Stage 2 DPO v2 (100% on-policy + len-norm) | 27.5% (11/40) | 27.5% (11/40, +7.5pp vs v1) | 12.5% / 14.5% | — | 2.5% / 5.0% | +0.1614 / +0.1593 | **95.0%** (19/20) | `16.4 GB` |
| **7B** | **Stage 3 Online GRPO (9 clean repos, 6 iters)** 🏆 | 25.0% (10/40) | **47.5% (19/40, +7.5pp vs SFT)** | 23.2% / **11.7%** | **2.5%** ★ / 7.5% | 2.5% / **2.5%** | +0.1249 / **+0.4052** 🏆 | **90.0% (0 tax!)** | **`13.1–14.1 GB`** |

### 2. 3B Full Four-Stage Progression (`Qwen2.5-Coder-3B-Instruct`)

| Stage | Val Fix (`cachetools`, 40) | Unseen Test Fix (`colorama`, 40) | Combined (80) | Invalid ↓ (Val / Test) | Early Finish ↓ (Val / Test) | Hack ↓ (Val / Test) | Avg Reward (Val / Test) | Alignment Tax (20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0 Base** | 2.5% (1/40) | 0.0% (0/40) | 1.25% | 57.7% / 44.5% | 5.0% / 0.0% | 0.0% / 35.0% | -0.1683 / -0.3000 | 90.0% |
| **Stage 1 Multi-turn SFT** | 10.0% (4/40) | 12.5% (5/40) | 11.25% | 17.2% / 17.5% | 7.5% / 2.5% | 0.0% / 5.0% | -0.0430 / -0.0380 | 80.0% |
| **Stage 2 Badcase DPO (+ RPO)** | 7.5% (3/40) | **17.5%** (7/40, beats 14B Base) | 12.50% | 17.8% / 17.6% | 5.0% / 7.5% | 0.0% / 5.0% | -0.0900 / **+0.0325** | **85.0%** |
| **Stage 3 GRPO v1 (low KL `0.0005`)** | 7.5% (3/40) | **17.5%** (7/40) | 12.50% | 19.3% / **16.8%** | 7.5% / **2.5%** | 0.0% / 5.0% | -0.0978 / +0.0195 | 80.0% |
| **Stage 3 GRPO v2 (10K persistent LoRA)** | **15.0%** (6/40) | 12.5% (5/40) | **13.75%** | 28.5% / 30.3% | 20.0% / 20.0% | 0.0% / 7.5% | **+0.0088** / -0.0410 | 80.0% |

### 3. Data Diversity Scaling (4 → 14 Repos) & Turn-Level Hygiene Mask Ablation (7B SFT)

| Model Variant | Training Data & Masking | Val (`cachetools`) | Unseen Test (`colorama`) | Invalid ↓ (Val / Test) | **Regex `\|` Pipe-Loops ↓ (Val / Test)** | Hack ↓ (Val / Test) | Avg Reward (Val / Test) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7B SFT v1** | 4 repos, 129 trajs (raw) | **32.5%** | **40.0%** | 11.4% / 12.8% | 22 / 14 | 0.0% / 2.5% | **+0.2407** / +0.3105 |
| **7B SFT v2** | 14 repos, 241 trajs (raw) | 22.5% | **40.0%** (`50.0%` non-loop) | 28.7% / 19.6% | 87 / 47 (4× spike) | **0.0% / 0.0%** ★ | +0.1247 / **+0.3370** ★ |
| **7B SFT v2.1** | 14 repos, 241 trajs + **Turn Hygiene Mask** (`-9.9%` turns) | 25.0% | 35.0% | **11.2% / 10.3%** ★ | **0 / 0 (100% eliminated!)** ★ | 2.5% / 2.5% | +0.1350 / +0.3028 |
| **3-Model Union** | `v1 ∪ v2 ∪ v2.1` Diversity Ceiling | **47.5% (19/40)** | **57.5% (23/40)** | — | — | — | — |

---

## Core Engineering & Algorithm Innovations

1. **Dead `<tool_call>` Special-Token Rescue ([train_sft.py](training/sft/train_sft.py))**: Diagnosed collapsed/zero-initialized `151657`/`151658` embeddings across both tied 3B and untied 7B `Qwen2.5-Coder` models; built `SparseSpecialTokenPatch` updating only the 2 target rows (`4K–14K` params) while keeping all 152K remaining vocab rows bit-for-bit frozen.
2. **Masked-Position `lm_head` Projection ([train_sft.py](training/sft/train_sft.py), [train_dpo.py](training/dpo/train_dpo.py), [train_grpo.py](training/grpo/train_grpo.py))**: Slices hidden states at `shift_labels != -100` (~11% assistant tokens) prior to vocabulary projection, eliminating ~10 GB FP32 logit spikes at 8K–10K context with exact `num_items_in_batch` accumulation scaling (`<1e-6` unit-test parity).
3. **Two-Phase Exact Chain-Rule DPO Backward ([train_dpo.py](training/dpo/train_dpo.py))**: Decouples Chosen and Rejected 8K computation graphs sequentially using scalar leaf gradients $\frac{\partial \mathcal{L}}{\partial s_w}, \frac{\partial \mathcal{L}}{\partial s_l}$ paired with PEFT `disable_adapter()` zero-extra-reference memory (`16.4–19.7 GB` on 24GB 4090, `<1e-5` parity vs. joint backward).
4. **Subprocess-Isolated 7B QLoRA Online GRPO ([train_grpo.py](training/grpo/train_grpo.py))**: Isolates each iteration's PyTorch/bitsandbytes policy update into a short-lived worker subprocess for 100% OS-level CUDA VRAM reclamation before the next `vLLM` rollout, uses native FP32 `AdamW` (~0.64 GB on LoRA params) to eliminate cross-process `PagedAdamW8bit` pointer crashes, merges adapters losslessly into BF16 on CPU RAM, and enforces DAPO Clip-Higher (`0.20/0.28`), Schulman $k_3$ KL, and adaptive KL LR damping (`13.1–14.1 GB` peak VRAM, `69/72` valid groups across 9 clean repos).
5. **Anti-Reward-Hacking Sandbox ([sandbox.py](env/sandbox.py), [tools.py](env/tools.py))**: Executes isolated copies in `/dev/shm` tmpfs, blocks path traversal and test-file edits (`-0.50` penalty), and byte-restores immutable test snapshots before final pytest grading.
6. **Turn-Level Teacher-Artifact Hygiene Masking ([check_loss_mask.py](training/check_loss_mask.py))**: Surgically masks only multi-pipe regex `search_code` turns and unverified `finish` turns (`-100`) while keeping 100% of 14-repo trajectories, cutting greedy regex loops from `134 → 0` and reducing invalid calls to `10.3%`.

---

## Repository Structure

```text
RL-CodeFix-Agent-v2/
├── agent/                  # ChatML tool protocol & multi-turn OpenAI/vLLM runner
├── env/                    # /dev/shm anti-hacking sandbox, 6 atomic tools, RLVR reward
├── data_pipeline/          # 6-family AST bug injector, 14-repo registry, SFT/DPO/Pass@K builders
├── training/
│   ├── check_loss_mask.py  # Assistant-only ChatML loss mask + turn-level hygiene mask & assertions
│   ├── sft/train_sft.py    # Masked lm_head QLoRA SFT + sparse <tool_call> patch + CPU BF16 merge
│   ├── dpo/train_dpo.py    # Two-phase exact chain-rule DPO + RPO-alpha + zero-ref disable_adapter
│   └── grpo/               # Subprocess-isolated multi-turn GRPO + verl reward bridge
├── eval/                   # Concurrent multi-turn benchmark & 20-task Python Alignment Tax eval
├── configs/                # Reproducible YAML configs for 3B/7B SFT, DPO, GRPO, and ablations
├── scripts/                # End-to-end single-24GB RTX 4090 shell pipelines (env-overridable paths)
├── tests/                  # 24 unit tests + built-in 4-file offline mini_calc_repo fixture
└── docs/TECHNICAL_REPORT.md
```

---

## Quickstart & Reproducibility

### 1. Install & Run Full Unit Test Suite (Offline, Zero GPU Required)

```bash
pip install -e ".[dev]"
pytest -v
```

Expected: **`24 passed`** (verifying sandbox isolation & anti-hack restoration, AST bug injection, multi-turn loss masking & hygiene masks, masked `lm_head` gradient parity, sparse special-token patch, two-phase DPO backward, GRPO DAPO/KL math, and Alignment Tax runner).

### 2. Verify Multi-Turn Loss Mask & AST Bug Injector Locally

```bash
# Verify strict Assistant-only loss masking
python training/check_loss_mask.py

# Generate verified AST-injected tasks on the built-in 4-file fixture repo
python -m data_pipeline.ast_bug_injector \
  --repo tests/fixtures/mini_calc_repo \
  --repo-name mini_calc_repo \
  --split smoke \
  --output runs/smoke_tasks.jsonl \
  --max-bugs 10
```

### 3. Build Curated Multi-Repo Benchmark (`mini_repo_v3`: 14 Train / 1 Val / 1 Unseen Test)

```bash
python -m data_pipeline.prepare_repos \
  --registry data_pipeline/repo_registry_v3.json \
  --repos-root ./workspace/repos \
  --output-dir ./workspace/datasets/mini_repo_v3 \
  --splits train val test \
  --max-bugs-per-repo 25
```

### 4. Run 7B Single-GPU (24GB RTX 4090) Post-Training Pipelines

```bash
# Install training & serving dependencies
pip install -e ".[train,serve]"

# Stage 1: 7B QLoRA Multi-Turn SFT + Sparse <tool_call> Patch + Lossless CPU BF16 Merge
RL_WORKSPACE=./workspace bash scripts/run_7b_scaling_4090.sh

# Stage 3: 7B Online Multi-Turn Observation-Masked GRPO (6 Iters, ~13-14 GB peak VRAM)
RL_WORKSPACE=./workspace bash scripts/run_stage3_grpo_7b_4090.sh
```

---

## Documentation & License

- Detailed technical writeup, ablations, and failure-mode analyses: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- Released under the [MIT License](LICENSE).
