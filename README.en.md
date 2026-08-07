<div align="center">

# math-RLVR

**A readable and runnable RLVR lab for mathematical reasoning**

From-scratch implementations of GRPO, Dr.GRPO, and GSPO in one controlled
training framework.

[中文](README.md)

</div>

## Overview

This is my research and learning repository for reinforcement learning with
verifiable rewards. It uses `Qwen/Qwen2.5-1.5B-Instruct` and `openai/gsm8k` by
default, samples a group of responses for each problem, and trains the policy
with programmatically verifiable correctness and format rewards.

The project is designed around three goals:

- **Readable objectives:** algorithm differences live in small, independent
  Python classes.
- **Runnable experiments:** Native PyTorch, multi-GPU DDP, Hugging Face TRL,
  and TRL-managed vLLM rollouts are supported.
- **Explicit boundaries:** algorithm reproduction is separated from full paper
  experiment reproduction.

## Implemented algorithms

| Algorithm | Advantage | Importance ratio | Loss normalization |
|---|---|---|---|
| GRPO | Group-centered and reward-std scaled | Token | Per-response length |
| Dr.GRPO | Group-centered only | Token | Fixed generation budget |
| GSPO | Group-centered and reward-std scaled | Sequence | Per-response length |

The Native Dr.GRPO path implements both corrections proposed in the paper:
reward standard-deviation scaling is removed, and the response-dependent
`1 / |o_i|` factor is replaced with a global fixed generation budget. The
paper recipe also uses `beta=0`, so the matching configuration skips the
reference model and KL computation entirely.

This is a faithful implementation of the **Dr.GRPO objective** inside this
framework. The default GSM8K data, base model, prompt, and reward setup are not
the full large-scale MATH experiment from the paper.

## Quick start

```bash
git clone https://github.com/Hahaisdog/math-RLVR.git
cd math-RLVR

conda create -n grpo_drgrpo_gspo python=3.12
conda activate grpo_drgrpo_gspo
pip install -r requirements.txt

python -m rlvr.cli list
python -m rlvr.cli train \
  --config configs/native_dr_grpo.yaml \
  --output-dir outputs/native_dr_grpo_smoke \
  --smoke
```

For a local proxy on port `7890`:

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
```

## Training

Native single-GPU runs:

```bash
python -m rlvr.cli train --config configs/native_grpo.yaml
python -m rlvr.cli train --config configs/native_dr_grpo.yaml
python -m rlvr.cli train \
  --config configs/native_grpo.yaml \
  --algorithm gspo \
  --output-dir outputs/native_gspo
```

Native eight-GPU DDP:

```bash
torchrun --standalone --nproc_per_node=8 \
  -m rlvr.cli train --config configs/native_dr_grpo.yaml
```

TRL baselines:

```bash
pip install -r requirements-trl.txt
python -m rlvr.cli train --config configs/trl_grpo.yaml
python -m rlvr.cli train --config configs/trl_dr_grpo.yaml

pip install -r requirements-vllm.txt
python -m rlvr.cli train --config configs/trl_vllm_grpo.yaml
```

## Project layout

```text
math-RLVR/
├── configs/              # Native, TRL, and vLLM recipes
├── rlvr/
│   ├── algorithms/       # GRPO, Dr.GRPO, and GSPO objectives
│   ├── backends/         # Native and TRL backends
│   ├── rollouts/         # Transformers rollout backend
│   ├── trainer.py        # Shared training loop
│   ├── distributed.py    # torchrun / NCCL / DDP
│   └── rewards.py        # Correctness and format rewards
└── tests/                # Lightweight tests without model loading
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers algorithm registration, GRPO normalization, fixed-budget
Dr.GRPO reduction, the no-reference path at `beta=0`, GSPO sequence ratios,
reward adapters, rollout masks, configuration parsing, and distributed data
sharding.

## Papers and acknowledgement

- [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)
- [Understanding R1-Zero-Like Training / Dr.GRPO](https://arxiv.org/abs/2503.20783)
- [GSPO](https://arxiv.org/abs/2507.18071)

This repository continues the work started in
[zhangfaen/GRPO_DrGRPO_GSPO_from_scratch_and_benchmark](https://github.com/zhangfaen/GRPO_DrGRPO_GSPO_from_scratch_and_benchmark).
Thanks to the original project for the starting point. The modular architecture,
paper-aligned Dr.GRPO path, backend configurations, DDP support, tests, and
technical documentation are maintained in this repository.
