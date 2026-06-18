# What Ctrl-R changes in verl

This repo's history is two commits: the **upstream verl baseline**
(`volcengine/verl @ 05eb0c7a`, 2025-08-06) followed by **all Ctrl-R changes**.
To see the complete contribution:

```bash
git diff upstream-baseline HEAD     # everything Ctrl-R adds/modifies
git diff upstream-baseline HEAD -- <path>   # a specific file
```

Below is a map of the changes and how they relate to the paper.

## New: the controller (HMM as a vLLM logits processor)

- **`custom_ctrlg/`** — installable `ctrlg_custom` package. Each processor in
  `ctrlg_custom/ctrlg_variants.py` wraps a distilled HMM (from
  [Ctrl-G-VLLM](https://github.com/billkunghappy/Ctrl-G-VLLM)) and steers the
  rollout toward target reasoning patterns. Two final variants are shipped:
  `Qwen3BaseCtrlgProcessorV1` (8B) and `Qwen3BaseCtrlgProcessor1p7BV1` (1.7B),
  both with HMM-logits weight `alpha=1.0` and constraint set `keyphrases/v1.py`.
- vLLM loads the controller via `logits_processors=["ctrlg_custom:<Class>"]`,
  wired up in the entry scripts.

## Modified: controlled rollout

- **`verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py`** — the most-edited
  core file; applies the Ctrl-G logits processor during generation so rollouts
  follow the controller (the "tractable trajectory control" of the title).
- **`verl/workers/rollout/sglang_rollout/sglang_rollout.py`**,
  **`verl/workers/fsdp_workers.py`**, **`verl/workers/actor/dp_actor.py`** —
  supporting plumbing for the controlled rollout / behavior policy.

## Modified: importance sampling + power-scaling

- **`verl/trainer/ppo/rollout_corr_helper.py`** (new) — rollout-correction
  helpers: importance-sampling weights between the behavior (controlled) policy
  and the target policy.
- **`verl/trainer/ppo/core_algos.py`** — policy-loss / advantage computation with
  the IS correction and the **power-scaling factor** on the IS weights.
- **`verl/trainer/config/algorithm.py`**, **`verl/trainer/config/ppo_trainer.yaml`**,
  **`recipe/dapo/config/dapo_trainer.yaml`** — new `algorithm.rollout_correction.*`
  config group, including `rollout_is_alpha` (the IS power-scaling factor, swept
  in the ablation configs).
- **`verl/trainer/ppo/ray_trainer.py`**, **`recipe/dapo/dapo_ray_trainer.py`**,
  **`verl/trainer/ppo/metric_utils.py`** — training-loop integration and metrics.

## Modified: data & reward

- **`recipe/dapo/config/custom_reward/math_ctrlg.py`** (new) — reward that also
  scores whether the targeted reasoning patterns appear.
- **`verl/utils/reward_score/{__init__.py,math_dapo.py}`**,
  **`verl/utils/dataset/rl_dataset.py`** — reward registration and dataset handling.

## New: experiment configs & entry points

- **`recipe/dapo/config/experiments/*.conf`** — the released configs (2 main +
  3 baselines + α-ablation). See the README for the table.
- **`recipe/dapo/dapo_ctrlg_exp/`** — entry scripts
  (`dapo_ctrlg_remote_run_entry_boxed.sh`, `dapo_baseline_remote_run_entry_boxed.sh`,
  `list_configs.sh`) and `path_config.conf`.

> Iteration-only configs/variants and scratch files from development were removed
> for clarity; the released set corresponds to the paper's reported runs.
