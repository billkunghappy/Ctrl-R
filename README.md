# Ctrl-R: Learning Structured Reasoning via Tractable Trajectory Control

This repository contains the RL training code for the paper
**[Learning Structured Reasoning via Tractable Trajectory Control](https://arxiv.org/abs/2603.01641)**
(Kung et al., 2026).

> **TL;DR.** Complex reasoning trajectories (e.g. verification, backtracking) are
> sparse under unconstrained sampling, so standard RL rarely acquires them.
> **Ctrl-R** uses a *tractable* model — a Hidden Markov Model (HMM) distilled from
> the base policy — to actively **control the rollout process**, steering
> exploration toward targeted reasoning patterns. The resulting behavior policy
> enables accurate importance-sampling (IS) estimation for unbiased on-policy
> optimization, and a **power-scaling factor** on the IS weights lets the policy
> learn selectively from exploratory, out-of-distribution trajectories while
> staying stable. This yields consistent gains on math reasoning for both LMs and
> VLMs.

This repo is a fork of [volcengine/verl](https://github.com/volcengine/verl) with
the Ctrl-R algorithm added on top. The first commit is the **unmodified upstream
verl baseline**; the second commit is **all of our changes**, so you can see
exactly what Ctrl-R modifies:

```bash
git diff upstream-baseline HEAD     # the complete Ctrl-R contribution
```

See **[CHANGES.md](CHANGES.md)** for a guided tour of the modified files and how
they map to the paper.

## Architecture: two repositories

| Repo | Role |
|---|---|
| **[Ctrl-G-VLLM](https://github.com/billkunghappy/Ctrl-G-VLLM)** | Distills the **HMM** from the base model and provides the vLLM-compatible constrained-generation library (`ctrlg`). The HMM is the *controller*. |
| **Ctrl-R** (this repo) | The **RL training** (verl/DAPO) that uses the HMM to control rollouts, with IS power-scaling. The controller is applied as a vLLM logits processor (`custom_ctrlg/`). |

The trained HMMs are published on the Hugging Face Hub (e.g.
`billkunghappy/hmm_Qwen3-8B-Base-Dapo-V7-S60-Step2000`) and are referenced
directly by the processor variants in `custom_ctrlg/ctrlg_custom/ctrlg_variants.py`.

## Installation

Requires conda and a CUDA-capable multi-GPU machine.

```bash
conda create --name ctrlr python=3.12.0 && conda activate ctrlr
pip3 install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
conda install -c nvidia cuda-toolkit=12.9

# install verl deps, then verl, custom_ctrlg, ctrlg (Ctrl-G-VLLM), flash-attn, and data
bash setup.sh
```

`setup.sh` installs verl (this repo), the `custom_ctrlg` logits-processor package,
the `ctrlg` library from Ctrl-G-VLLM, a matching flash-attn wheel, and downloads
the DAPO-Math datasets to `./data`. (Apex is optional; see the comments in
`setup.sh`.) Set your tracking key once in the environment:

```bash
export WANDB_API_KEY=<your_wandb_key>     # entry scripts read this; never commit it
export CHECKPOINTS_DIR=./checkpoints      # needs ~500GB–1TB free
```

## Reproducing the experiments

Configs live in `recipe/dapo/config/experiments/`. List them with:

```bash
bash recipe/dapo/dapo_ctrlg_exp/list_configs.sh
```

**Ctrl-R runs** (HMM-controlled rollout):

```bash
bash recipe/dapo/dapo_ctrlg_exp/dapo_ctrlg_remote_run_entry_boxed.sh ctrlg_1.7b   # Qwen3-1.7B
bash recipe/dapo/dapo_ctrlg_exp/dapo_ctrlg_remote_run_entry_boxed.sh ctrlg_8b     # Qwen3-8B
```

**Baselines** (note the different entry script):

```bash
bash recipe/dapo/dapo_ctrlg_exp/dapo_baseline_remote_run_entry_boxed.sh baseline_8b         # DAPO
bash recipe/dapo/dapo_ctrlg_exp/dapo_baseline_remote_run_entry_boxed.sh baseline_drm_8b     # DRM
bash recipe/dapo/dapo_ctrlg_exp/dapo_baseline_remote_run_entry_boxed.sh baseline_reward_8b  # reward
```

Set the GPUs at the top of the entry script (`export GPUS="0,1,2,3,4,5,6,7"`).

### Configs

| Config | Model | Method | IS power-scaling α |
|---|---|---|---|
| `ctrlg_1.7b` | Qwen3-1.7B | Ctrl-R (main) | 0.2 |
| `ctrlg_8b` | Qwen3-8B | Ctrl-R (main) | 0.2 |
| `baseline_8b` / `baseline_drm_8b` / `baseline_reward_8b` | Qwen3-8B | DAPO / DRM / reward | — |

**α (power-scaling) ablation** — same as the main config except `rollout_is_alpha`:

| Config | Model | α |
|---|---|---|
| `ctrlg_1.7b_alpha0.0` / `ctrlg_1.7b` / `ctrlg_1.7b_alpha0.4` | Qwen3-1.7B | 0.0 / 0.2 / 0.4 |
| `ctrlg_8b_alpha0.025` / `…0.05` / `…0.1` / `ctrlg_8b` | Qwen3-8B | 0.025 / 0.05 / 0.1 / 0.2 |

> **Two distinct α's.** `rollout_is_alpha` (above, in the `.conf` files) is the
> **IS power-scaling factor**. A separate per-class `alpha` inside each processor
> in `custom_ctrlg/ctrlg_custom/ctrlg_variants.py` is the **HMM-logits weight**
> (fixed to `1.0` in the final runs).

### Data

`setup.sh` downloads the prompts to `./data`:
`billkunghappy/dapo_aime_boxed_V1` (main), plus `dapo_aime` / `dapo_aime_debug`.
The data path is set in `recipe/dapo/config/path_config.conf`.

## Acknowledgements & license

Built on [verl](https://github.com/volcengine/verl) (Apache-2.0 — see `LICENSE`
and `Notice.txt`) and [Ctrl-G](https://github.com/joshuacnf/Ctrl-G) /
[Ctrl-G-VLLM](https://github.com/billkunghappy/Ctrl-G-VLLM) for HMM distillation.

## Citation

```bibtex
@misc{kung2026learningstructuredreasoningtractable,
      title={Learning Structured Reasoning via Tractable Trajectory Control},
      author={Po-Nien Kung and Zhen Yang and Jeffrey Luo and Cheng-Fu Yang and Haikang Deng and Zi-Yi Dou and Yinfei Yang and Nanyun Peng and Zhe Gan and Kai-Wei Chang},
      year={2026},
      eprint={2603.01641},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2603.01641},
}
```
