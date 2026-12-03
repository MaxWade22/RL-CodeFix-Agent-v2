# RL-CodeFix Agent v2 — Technical Report

本文档汇总 **RL-CodeFix Agent v2** 的系统架构设计、数学细节、11 组真实真机实验与消融结论，以及单张 24GB RTX 4090 下的显存优化与工程排障记录。

---

## 1. 问题定义与系统设计原则

多文件代码仓修复（Multi-File Code Repair）要求模型在真实测试驱动环境里完成 **定位 → 阅读 → 检索 → 手术式修改 → 运行单测 → 失败反思迭代 → 显式提交** 的多轮闭环决策。相比单轮代码补全，开源小参数代码模型面临四大核心挑战：

1. **工具协议崩溃**：Zero-shot Base 模型工具格式非法率高达 `30%–58%`；
2. **自发 Reward Hacking**：多轮修改失败后，Base 模型会直接篡改 `tests/` 断言以“通过”单测（实测 `13.3%–35.0%`）；
3. **多轮观测污染梯度与显存爆炸**：多轮对话中约 `88%` 为环境返回（源码片段、pytest 堆栈），8K–10K 全量词表 logits 张量在单卡 24GB 上极易 OOM；
4. **强基座后训练退化与分布偏移**：当 SFT 已达到较高基线（7B 未见仓 `40.0%`）后，离线偏好优化与多仓扩库均会暴露隐蔽的数据与算法瓶颈。

为此，系统确立五条工程与实验铁律：
- **严格仓库级物理隔离**：训练仓（4 → 14 仓）、验证仓（`cachetools` 40 题）与完全未见测试仓（`colorama` 40 题）严格零重叠；难度过滤仅作用于训练集；
- **防作弊只读测试保障**：沙箱在 `/dev/shm` tmpfs 运行，启动前对测试文件做字节级快照，工具层硬拦截测试写入并记 `-0.50` 惩罚，终审 `verify_final()` 强制删除新建测试文件并按原始字节还原测试集；
- **严格 Assistant-only 观测屏蔽**：`system` / `user` / `tool` 全部置 `-100`，仅 Assistant 正文及闭合 `<|im_end|>` 参与损失与 KL 计算；
- **无损 BF16 合回评测**：4-bit QLoRA 训练结束后释放显存，在 CPU 内存中将 LoRA 与稀疏词向量无损合并回原版 BF16 权重，再用 `vLLM 0.12.0` 统一贪心（`T=0.0`）评测；
- **双维监控防退化**：除多轮修复指标外，同步运行 20 题独立单轮可执行 Python 对齐税基准（[eval_alignment_tax.py](../eval/eval_alignment_tax.py)）。

---

## 2. 六大核心算法与系统工程突破

### 2.1 `Qwen2.5-Coder` 死特殊 Token 坍缩诊断与稀疏双矩阵补丁
- **现象与数学证明**：检测 `Qwen2.5-Coder-3B-Instruct`（`tie_word_embeddings=True`）与 `7B-Instruct`（`tie_word_embeddings=False`）原生权重发现，`<tool_call>`（`151657`）与 `</tool_call>`（`151658`）和词表末尾 284 个未用槽位坍缩为同一死向量（`cos_sim = 1.000000`）；7B 的 `embed_tokens[151657]` 甚至全零（`norm = 0.0000`）。在冻结词表的标准 LoRA 下，这 284 行输出权重 $\mathbf{w}_k$ 严格相等，数学上锁定 $P(\text{151657} \mid \mathbf{h}) \le \frac{1}{284}$（实测 `0.0000`）。
- **实现**（[train_sft.py](../training/sft/train_sft.py)）：设计 `SparseSpecialTokenPatch`，自动识别 tied（3B，4,096 参数）与 untied（7B，独立 `embed_rows` + `lm_rows`，14,336 参数），仅对目标 2 行施加独立学习率（`1e-3`）并通过前向 Hook / 掩码 logit 覆写参与反传，其余 152K 行词向量比特级冻结。合回后 3B 预测概率由 `0.0000` 跃升至 **`0.8794 / 0.9999`**，7B SFT 未见仓突破 **`40.0%`** 且对齐税反升至 **`95.0%`**。

### 2.2 单卡 24GB 跑通 7B 8K 多轮 SFT / DPO / 在线 GRPO 显存架构
- **Masked-Position `lm_head` 切片**：仅对 `shift_labels != -100`（~11% 位置）做 `lm_head` 投影，避免 `(1, 8192, 152064)` FP32 巨型 logits 张量（省 ~10 GB），并严格对齐 `transformers 4.57` `num_items_in_batch` 梯度累积缩放（单测误差 `<1e-6`）。
- **7B QLoRA 8K OOM 根治**：`bs=1` 时关闭 `pad_to_multiple_of=8` 保持 `attention_mask=None` 走纯 $O(L)$ Flash-SDPA；将 `prepare_model_for_kbit_training` 升为 FP32 的冻结 `embed_tokens` / `lm_head` 强转回 BF16（省 `2.2 GB`），并在投影前执行 `active_h.to(lm_head.weight.dtype)` 避免混合精度报错 → 7B SFT 峰值仅 **`18.9 GB`**。
- **两阶段链式精确 DPO 反传（`two_phase_dpo_rpo_backward`）**：先 `torch.no_grad()` 分别前向 Chosen/Rejected 求标量 logp 和及解析偏导 $g_w = \frac{\partial \mathcal{L}}{\partial s_w}$、$g_l = \frac{\partial \mathcal{L}}{\partial s_l}$，再顺序挂载单条 8K 计算图分别反传累加梯度，配合 `disable_adapter()` 零额外 Ref 权重 → 7B 8K DPO 峰值仅 **`16.4–19.7 GB`**（单测误差 `<1e-5`）。
- **子进程 OS 级 100% 显存回收 + 原生 FP32 `AdamW`**：解决父进程残留 PyTorch/bnb CUDA 上下文导致跨轮 `vLLM` 显存夹紧问题，同时用仅占 `0.64 GB` 的原生 FP32 `AdamW` 替代 `PagedAdamW8bit`（消除跨进程 `pythonInterface.cpp:578` 指针崩溃）→ 7B 8K 在线多轮 GRPO 峰值仅 **`13.1–14.1 GB`**。

### 2.3 `Pass@K` 甜点区难度过滤（Goldilocks Zone）与自适应 KL 护栏
- 3B（`Pass@8`，1,280 条）与 7B（`Pass@4`，640 条）全量采样证实，过滤前 GRPO 零方差组占比高达 **`39.4%–44.4%`**；筛出 `1 <= pass <= K-1` 甜点区后，3B GRPO v2 连续 8 轮实现 **128/128 组 `0.0%` 零方差**，7B GRPO 9 仓池实现 **69/72 组有效（`4.2%` 零方差）**。
- 在 [train_grpo.py](../training/grpo/train_grpo.py) 采用 **DAPO Clip-Higher（`0.20/0.28`）+ 固定初始锚点 `kl_anchor="init"` + 无偏非负 Schulman $k_3$ KL（`kl_beta=0.04`）+ 自适应 KL 降学习率护栏**，彻底避免 3B GRPO v2 高 KL 漂移（`KL→84.9`），将 7B 6 轮 KL 稳控在 **`0.00045 → 0.00411`**。

### 2.4 强基线 7B 上离线 DPO vs 在线多轮 GRPO 实证规律
- 弱基线 3B 上，离线 Badcase DPO (+ RPO-alpha) 将未见仓从 `12.5%` 推至 `17.5%`（超 14B-AWQ Base），且对齐税回升 `+5pp`；
- 强基线 7B（已达 `40.0%` / 训练 `Pass@4=72.5%`）上，混合 43% 异策略 DeepSeek Chosen 的 DPO v1 靠风格捷径推高 `margin=+0.910` 伤及未见仓泛化（`40.0% → 20.0%`）；改用 100% 7B 同策略 + 长度归一化 DPO v2 回升 **`+7.5pp`（`27.5%`）** 并揭示长度归一化需配比 SimPO 量级高 $\beta$；
- **在线多轮 GRPO** 在 9 个全量干净仓（214 题）上完成 6 轮 432 条在线验证采样，将完全未见仓 `colorama` 推至 **`47.5%`（+7.5pp vs SFT，+20.0pp vs 离线 DPO，19× 7B Base）**，Avg Reward 跃升至 **`+0.4052`**，对齐税稳守 **`90.0%`**。

### 2.5 14 仓 Data Diversity Scaling 与轮次级 Teacher-Artifact Hygiene 清洗
- 扩充 10 个新纯 Python 仓（`jmespath`, `mistune`, `sqlparse`, `tomli`, `tomlkit`, `python-markdown`, `itsdangerous`, `inflection`, `toolz`, `validators`，共 14 训仓 / 392 题，合并 `sft_v2` 286 条 / ≤8K 241 条）后，通过定量诊断定位两大教师蒸馏毒模式：
  1. 新多文件仓教师 `search_code` 使用 `|` 多分支正则比例由 `36.9%` 升至 **`54.1%`**，导致 7B 贪心解码触发 **134 次** 无限拼接截断死循环（Val 87 次 / Test 47 次）；
  2. 局部测试集仓库（如 `toolz`/`validators`）在全量测试遇无关失败后教师合理化为“环境问题”并 `finish`，致 Val Early Finish 翻倍（`7.5%→20.0%`）。
- 在 [check_loss_mask.py](../training/check_loss_mask.py) 引入**轮次级 Hygiene Loss Mask**（`max_search_code_pipes=0` + `mask_unverified_finish=true`，仅屏蔽 `9.89%` 问题轮次、100% 保留全部 14 仓轨迹）训练 SFT v2.1：**`pipe_loops` 从 `87/47` 直接清零至 `0/0`**，Val/Test Invalid 双创全项目最低 **`11.2% / 10.3%`**；三版本（`v1 ∪ v2 ∪ v2.1`）能力并集达 **Val `47.5%` / Unseen Test `57.5%`**。

---

## 3. 工程排障总结

| 问题 | 根因 | 修复方案 |
| :--- | :--- | :--- |
| `transformers 4.57` SFT 16× 梯度放大 | `model_accepts_loss_kwargs=True` 时 `Trainer` 不除 `grad_accum` | 显式使用 `reduction="sum" / num_items_in_batch` |
| 冻结词表 LoRA 无法输出 `<tool_call>` | `151657/151658` 与 284 槽位坍缩 / 7B `embed` 全零 | `SparseSpecialTokenPatch`（4K/14K 参数稀疏微调） |
| 7B QLoRA 8K OOM | `pad_to_multiple_of=8` 破坏 Flash-SDPA + 词表升 FP32 | `bs=1` 零填充 + 词表回 BF16 + 掩码 `lm_head` |
| 7B QLoRA dtype mismatch | `RMSNorm` FP32 输出 vs BF16 `lm_head` | 投影前强转 `active_h.to(lm_head.weight.dtype)` |
| 长对话评测 vLLM HTTP 400 | 逼近 `max_model_len` 时固定 `max_tokens=1024` 溢出 | [runner.py](../agent/runner.py) 动态收缩 `max_tokens` + `16384` 上下文 |
| GRPO Iter 2 vLLM 显存夹紧 | 父进程残留 PyTorch/bnb CUDA 上下文 | 策略更新拆入短命子进程，OS 级 100% 回收显存 |
| `PagedAdamW8bit` 跨进程崩溃 | 8-bit 分页状态绑定失效 CUDA 指针 | QLoRA GRPO 切换原生 FP32 `AdamW`（仅占 `0.64 GB`） |
| 14 仓扩库后 `pipe_loop` 暴增 4× | 教师多分支正则 `|` 占比突破贪心重复阈值 | 轮次级 Hygiene Loss Mask（`134 → 0`） |

---

## 4. 局限性与后续方向

1. **评测规模扩展**：在现有 2 个严格隔离未见仓（80 题）基础上，可增补更多独立开源仓或接入 SWE-bench Lite 子集以进一步缩小小样本方差。
2. **步级信用分配（Step-level Credit Assignment）**：由 Trajectory-level Outcome Advantage 演进至 Turn-level Process Reward / GiGPO 步级分支优势估计，提升长程多轮样本效率。
3. **Hygiene 底座 + 在线 GRPO v2**：以零 `pipe_loop` 的 Hygiene SFT 权重为起点运行 8–10 轮在线 GRPO，同时消除 `cachetools` 上残留的 `pipe_loop` 并冲击未见仓 `50%+`。
4. **多卡集群分布式扩展**：借助已对齐接口的 [verl_codefix_reward.py](../training/grpo/verl_codefix_reward.py)，迁移至 `verl` + Ray 异步沙箱池 + HybridEngine 以支持 32B/72B 模型规模。
