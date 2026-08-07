<div align="center">

# math-RLVR

**一个可读、可运行、可对照的数学推理 RLVR 实验仓库**

从零实现 GRPO、Dr.GRPO 与 GSPO，并在统一训练框架下比较它们的优势估计、
重要性采样粒度和 loss 归一化方式。

[English](README.en.md)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)

</div>

## 项目简介

这是我用于学习和验证大模型强化学习算法的实验仓库。项目以数学推理 RLVR
（Reinforcement Learning with Verifiable Rewards）为主线，默认使用
`Qwen/Qwen2.5-1.5B-Instruct` 和 `openai/gsm8k`，为同一个问题采样一组回答，
再用答案正确性和输出格式构造可验证奖励。

我希望这套代码同时满足三个目标：

- **公式可读**：算法差异直接落在独立 Python 类中，不隐藏在大型训练框架内部。
- **实验可跑**：支持单卡、`torchrun` 八卡 DDP、TRL 和 TRL 管理的 vLLM rollout。
- **边界清楚**：区分“算法目标复现”“工程基线”和“完整论文实验复现”。

![GRPO, Dr.GRPO and GSPO](images/grpo_drgrpo_gspo.png)

## 已实现算法

| 算法 | Advantage | Importance ratio | Loss 归一化 |
|---|---|---|---|
| GRPO | 组内中心化并除以 reward std | token 级 | 每条回答按有效长度平均 |
| Dr.GRPO | 只做组内中心化 | token 级 | 使用固定生成预算 `L` |
| GSPO | 组内中心化并除以 reward std | sequence 级 | 每条回答按有效长度平均 |

三种算法共用 rollout、PPO clipping、可选 reference KL、反向传播、评估和保存
流程，只覆盖自己真正不同的部分：

```text
rlvr/algorithms/
├── base.py       # 公共 PPO objective 与算法接口
├── grpo.py       # GRPO advantage
├── dr_grpo.py    # Dr.GRPO advantage + 固定预算 reduction
├── gspo.py       # sequence-level importance ratio
└── registry.py   # 算法注册与创建
```

### 严格的 Dr.GRPO 目标

当前 Native Dr.GRPO 同时实现论文提出的两项修正：

1. 移除组内 reward 标准差归一化：

   $$A_{i,j}=R_{i,j}-\operatorname{mean}(R_i).$$

2. 移除随回答长度变化的 $1/|o_{i,j}|$，改用全局固定生成预算 $L$：

   $$
   \mathcal{L}_{\mathrm{Dr.GRPO}}
   =-\frac{1}{BGL}\sum_{i=1}^{B}\sum_{j=1}^{G}
   \sum_t m_{i,j,t}\,\ell_{i,j,t}.
   $$

论文配方使用 `beta=0`。项目在该设置下不会创建 reference model，也不会执行
reference forward 或 KL 计算。对应配置是 `configs/native_dr_grpo.yaml`。

> 这里的“严格”指 Dr.GRPO **算法目标**与论文公式对齐。默认数据集、基础模型、
> prompt 和奖励函数仍是本仓库的 GSM8K 实验设置，不等同于整篇论文的 MATH
> 大规模实验复现。

## 项目结构

```text
math-RLVR/
├── configs/                  # Native、TRL、vLLM 实验配置
├── images/                   # README 图片
├── rlvr/
│   ├── algorithms/           # GRPO / Dr.GRPO / GSPO
│   ├── backends/             # Native 与 TRL 后端
│   ├── rollouts/             # Transformers rollout
│   ├── trainer.py            # 公共训练循环
│   ├── distributed.py        # torchrun / NCCL / DDP
│   ├── rewards.py            # 正确性与格式奖励
│   └── cli.py                # 统一命令行入口
├── tests/                    # 不加载大模型的轻量测试
├── requirements.txt
├── requirements-trl.txt
└── requirements-vllm.txt
```

## 快速开始

### 1. 克隆与安装

```bash
git clone https://github.com/Hahaisdog/math-RLVR.git
cd math-RLVR

conda create -n grpo_drgrpo_gspo python=3.12
conda activate grpo_drgrpo_gspo
pip install -r requirements.txt
```

如果通过本机 `7890` 端口访问 Hugging Face：

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
```

### 2. 查看可用组件

```bash
python -m rlvr.cli list
```

预期输出：

```text
backends: native, trl
algorithms: dr_grpo, grpo, gspo
```

### 3. 先跑 smoke test

```bash
python -m rlvr.cli train \
  --config configs/native_dr_grpo.yaml \
  --output-dir outputs/native_dr_grpo_smoke \
  --smoke
```

`--smoke` 会把实验缩小为 1 个 optimizer step、每题 2 个回答和 5 条评估样本，
用于检查环境与完整训练链路，不用于比较算法效果。

## 正式训练

### Native 单卡

```bash
# GRPO
python -m rlvr.cli train --config configs/native_grpo.yaml

# 论文目标版 Dr.GRPO
python -m rlvr.cli train --config configs/native_dr_grpo.yaml

# GSPO
python -m rlvr.cli train \
  --config configs/native_grpo.yaml \
  --algorithm gspo \
  --output-dir outputs/native_gspo
```

### Native 八卡 DDP

```bash
# GRPO
torchrun --standalone --nproc_per_node=8 \
  -m rlvr.cli train --config configs/native_grpo.yaml

# Dr.GRPO
torchrun --standalone --nproc_per_node=8 \
  -m rlvr.cli train --config configs/native_dr_grpo.yaml

# GSPO
torchrun --standalone --nproc_per_node=8 \
  -m rlvr.cli train \
  --config configs/native_grpo.yaml \
  --algorithm gspo \
  --output-dir outputs/native_gspo_ddp8
```

配置中的 `training.batch_size` 是**每张 GPU 的 prompt 数**。默认值为 2，八卡时
全局 prompt batch 为 16；每题生成 8 个回答，因此每步总共生成 128 条回答。

### TRL 与 vLLM 基线

```bash
# TRL + Transformers rollout
pip install -r requirements-trl.txt
python -m rlvr.cli train --config configs/trl_grpo.yaml
python -m rlvr.cli train --config configs/trl_dr_grpo.yaml

# TRL 管理的 vLLM rollout
pip install -r requirements-vllm.txt
python -m rlvr.cli train --config configs/trl_vllm_grpo.yaml
```

Native 后端适合阅读和修改算法；TRL 后端用于工程基线。两者实现相同算法语义，
但 effective batch、模型包装和内部 log-probability 计算不保证逐 bit 一致。

## 默认实验设置

| 参数 | 默认值 |
|---|---:|
| 基础模型 | `Qwen/Qwen2.5-1.5B-Instruct` |
| 数据集 | `openai/gsm8k` train split |
| 训练步数 | 200 |
| 每卡 prompt batch | 2 |
| 每题生成数 `G` | 8 |
| 最大生成长度 | 400 tokens |
| PPO clip `epsilon` | 0.1 |
| 学习率 | `5e-6` |
| GRPO/GSPO KL `beta` | 0.04 |
| Dr.GRPO KL `beta` | 0.0 |

默认 reward 由两部分组成：

- 答案完全正确奖励 `2.0`，数值等价奖励 `1.5`。
- `<reasoning>`、`</reasoning>`、`<answer>`、`</answer>` 每个格式标签奖励 `0.2`。

## 输出文件

每次 CLI 实验会在 `output_dir` 中保存：

```text
outputs/<run>/
├── config.json / model weights / tokenizer files
├── run_config.json   # 最终生效的完整配置
└── metrics.json      # 准确率、训练耗时、显存等指标
```

模型权重、日志和运行输出已在 `.gitignore` 中忽略，避免误提交大文件。

## 测试

轻量测试不下载或加载大模型：

```bash
python -m unittest discover -s tests -v
```

当前测试覆盖算法注册、GRPO 标准化、Dr.GRPO 固定预算 reduction、`beta=0` 无
reference 路径、GSPO sequence ratio、reward adapter、rollout mask、配置解析和
分布式数据分片。

## 实验解释边界

这是一个研究与教学导向的实现，目前仍有以下边界：

- 默认评估集从 GSM8K train split 划分，不是官方 test benchmark。
- Native 每批 rollout 只更新一次策略，PPO clipping 在首个 update 前通常从
  ratio=1 开始。
- Native rollout 当前同步执行，没有异步生成、ZeRO、FSDP 或完善的 checkpoint
  resume。
- 小规模准确率会受到采样、答案解析和评估集大小影响，不能据此宣称某个算法普遍
  优于另一个算法。

## 论文与致谢

- [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)
- [Understanding R1-Zero-Like Training / Dr.GRPO](https://arxiv.org/abs/2503.20783)
- [GSPO](https://arxiv.org/abs/2507.18071)

本仓库基于
[zhangfaen/GRPO_DrGRPO_GSPO_from_scratch_and_benchmark](https://github.com/zhangfaen/GRPO_DrGRPO_GSPO_from_scratch_and_benchmark)
继续重构和实验。感谢原项目提供的起点；当前模块化架构、严格 Dr.GRPO 路径、
多后端配置、DDP 支持、测试和技术文档由本仓库继续维护。
