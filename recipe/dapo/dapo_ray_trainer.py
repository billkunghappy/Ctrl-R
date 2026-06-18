# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint

import numpy as np
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    AdvantageEstimator,
    RayPPOTrainer,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.utils.profiler import marked_timer
from verl.utils.rollout_skip import RolloutSkip
import verl.utils.torch_functional as verl_F
import json

class RayDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self.gen_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        self.gen_steps += 1
        last_val_metrics = None

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.trainer.profile_steps
            if self.config.trainer.profile_steps is not None
            else False
        )
        next_step_profile = False

        timing_raw = defaultdict(float)
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0

        # custom config
        try: 
            use_batch_exp_r = self.config.actor_rollout_ref.rollout.custom_rollout_args.batch_exp_r
        except Exception as e:
            print(f"Warning: custom_rollout_args.batch_exp_r not found in config, using None. Error: {e}")
            use_batch_exp_r = None
        use_temperature = {
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
            # Deprecated
            # "rm_temperature": self.config.actor_rollout_ref.rollout.custom_rollout_args.temperature_exp,
        }

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.trainer.profile_continuous_steps
                        else curr_step_profile
                    )

                new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                num_gen_batches += 1
                
                if self.config.algorithm.filter_groups.fast_regen:
                    # Slice the new_batch if previous batch is not None to speed up the training
                    if batch is not None:
                        prompt_bsz = self.config.data.train_batch_size
                        required_len = prompt_bsz - num_prompt_in_batch
                        # Make sure the required_len can divide the self.config.trainer.n_gpus_per_node.
                        # WARNING: This actually have problems if there are multiple nodes.
                        min_regen_len = min(required_len * 2, prompt_bsz)
                        regen_len = self.config.trainer.n_gpus_per_node # start from it
                        while regen_len < min_regen_len:
                            regen_len += self.config.trainer.n_gpus_per_node
                        # Only sample two times the requeired length for better efficiency
                        if regen_len > prompt_bsz:
                            print("Warning: regen_len > prompt_bsz, set regen_len = prompt_bsz. This can cause by a small train_batch_size or large n_gpus_per_node.")
                            regen_len = prompt_bsz
                        regen_indices = np.random.choice(prompt_bsz, regen_len, replace=False)
                        new_batch = new_batch[regen_indices]
                        print(f"👀 Cutting new batch from {prompt_bsz} to {len(new_batch)} to speed up the rollout. Still require {required_len} from previous batch.")

                non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                if "multi_modal_data" in new_batch.non_tensor_batch.keys():
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "id" in new_batch.non_tensor_batch.keys():
                    # we will use id to log validation metrics
                    non_tensor_batch_keys_to_pop.append("id")

                # pop those keys for generation
                gen_batch = new_batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                if use_batch_exp_r is not None:
                    gen_batch.meta_info["batch_exp_r"] = use_batch_exp_r
                gen_batch.meta_info["use_temperature"] = use_temperature
                gen_batch.meta_info["global_steps"] = self.global_steps

                gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

                is_last_step = self.gen_steps >= self.total_training_steps

                with marked_timer("step", timing_raw):
                    # print(f"🔆 Global step: {self.global_steps}, Generation step: {self.gen_steps}, {self.config.trainer.rollout_data_dir}")
                    # generate a batch
                    with marked_timer("gen", timing_raw, "red"):
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with marked_timer("gen_max", timing_raw, "red"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            new_batch = new_batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(new_batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            new_batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output
                    
                    new_batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
                    )
                    # repeat to align with repeated responses in rollout
                    new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    new_batch = new_batch.union(gen_batch_output)
                    print(f"👀 Input {len(gen_batch.batch)}, Generated {len(gen_batch_output.batch)} responses.")
                    with marked_timer("reward", timing_raw, "yellow"):
                        # compute scores. Support both model and function-based.
                        # We first compute the scores using reward model. Then, we call reward_fn to combine
                        # the results from reward model and rule-based results.
                        if self.use_rm:
                            # we first compute reward model score
                            reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                            new_batch = new_batch.union(reward_tensor)

                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        try:
                            reward_result = self.reward_fn(new_batch, return_dict=True)
                            reward_tensor = reward_result["reward_tensor"]
                            reward_extra_infos_dict = reward_result.get("reward_extra_info", {})
                        except Exception as e:
                            print(f"Error in reward_fn: {e}")
                            reward_tensor = self.reward_fn(new_batch)
                            reward_extra_infos_dict = {}

                        new_batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            new_batch.non_tensor_batch.update(
                                {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                            )

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            new_batch, kl_metrics = apply_kl_penalty(
                                new_batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(
                                kl_metrics
                            )  # TODO: This will be cleared if we use multiple genenration batches
                        else:
                            new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

                    if not self.config.algorithm.filter_groups.enable:
                        batch = new_batch
                    else:  # NOTE: When prompts after filtering is less than train batch size,
                        # we skip to the next generation batch
                        metric_name = self.config.algorithm.filter_groups.metric
                        if metric_name == "seq_final_reward":
                            # Turn to numpy for easier filtering
                            new_batch.non_tensor_batch["seq_final_reward"] = (
                                new_batch.batch["token_level_rewards"].sum(dim=-1).numpy()
                            )
                        elif metric_name == "seq_reward":
                            new_batch.non_tensor_batch["seq_reward"] = (
                                new_batch.batch["token_level_scores"].sum(dim=-1).numpy()
                            )

                        # Collect the sequence reward for each trajectory
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, metric_val in zip(
                            new_batch.non_tensor_batch["uid"], new_batch.non_tensor_batch[metric_name], strict=True
                        ):
                            prompt_uid2metric_vals[uid].append(metric_val)

                        prompt_uid2metric_std = {}
                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                        kept_prompt_uids = [
                            uid
                            for uid, std in prompt_uid2metric_std.items()
                            if std > 0 or len(prompt_uid2metric_vals[uid]) == 1
                        ]
                        num_prompt_in_batch += len(kept_prompt_uids)

                        kept_traj_idxs = []
                        for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if traj_from_prompt_uid in kept_prompt_uids:
                                kept_traj_idxs.append(idx)

                        new_batch = new_batch[kept_traj_idxs]
                        batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                        prompt_bsz = self.config.data.train_batch_size
                        if num_prompt_in_batch < prompt_bsz:
                            print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                            max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                            if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                print(f"{num_gen_batches=}. Keep generating...")
                                progress_bar.update(1)
                                self.gen_steps += 1
                                continue
                            else:
                                raise ValueError(
                                    f"{num_gen_batches=} >= {max_num_gen_batches=}."
                                    + " Generated too many. Please check if your data are too difficult."
                                    + " You could also try set max_num_gen_batches=0 to enable endless trials."
                                )
                        else:
                            # Align the batch
                            traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                            batch = batch[:traj_bsz]

                    # === Updating ===

                    batch.batch["response_mask"] = compute_response_mask(batch)

                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    # TODO: Decouple the DP balancing and mini-batching.
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    # recompute old_log_probs
                    with marked_timer("old_log_prob", timing_raw, "blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        # Calculate sequence entropy
                        sequence_entropy = verl_F.masked_mean(entropys, response_masks, axis=-1).detach()
                        # calculate average sequence entropy for data with use_rm == 1 or 0
                        use_rm = torch.LongTensor(batch.non_tensor_batch["use_rm"]).to(sequence_entropy.device)
                        sequence_entropy_use_rm = verl_F.masked_mean(sequence_entropy, use_rm)
                        sequence_entropy_not_use_rm = verl_F.masked_mean(sequence_entropy, use_rm == 0)
                        metrics.update(
                            {
                                "actor/entropy_loss_rm": sequence_entropy_use_rm.detach().item(),
                                "actor/entropy_loss_no_rm": sequence_entropy_not_use_rm.detach().item(),
                            }
                        )
                        batch = batch.union(DataProto.from_single_dict({"sequence_entropy": sequence_entropy}))
                        batch = batch.union(old_log_prob)
                    
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs: # Set the old_log_probs to rollout_log_probs for bypassing rollout correction
                        # Also calculate the difference for logging
                        # TODO: Calculate and log the KL divergence instead of simple difference. First check the type of the values.
                        # K3 estimator for vllm-kl: http://joschu.net/blog/kl-approx.html
                        # Following the implementation of: https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15edda
                        rollout_log_probs = batch.batch["rollout_log_probs"] # pi_vllm
                        actor_old_log_probs = batch.batch["old_log_probs"] # pi_fsdp
                        response_mask = batch.batch["response_mask"]
                        log_ratio = actor_old_log_probs - rollout_log_probs 
                        vllm_k3_kl_matrix = torch.exp(log_ratio) - log_ratio - 1
                        vllm_k3_kl = verl_F.masked_mean(vllm_k3_kl_matrix, response_mask)
                        vllm_k3_kl_metric = {"actor/vllm_k3_kl": vllm_k3_kl.detach().item()}
                        metrics.update(vllm_k3_kl_metric)
                        
                        # Bypass
                        batch.batch["old_log_probs"] = batch.batch["rollout_log_probs"]


                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer("ref", timing_raw, "olive"):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, "cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    # Compute rollout correction: IS weights, rejection sampling, and metrics
                    # Only runs in decoupled mode (computes once per batch using stable π_old)
                    # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    if (
                        rollout_corr_config is not None
                        and "rollout_log_probs" in batch.batch
                        and not bypass_recomputing_logprobs  # Only in decoupled mode
                    ):
                        from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                        # Compute IS weights, apply rejection sampling, compute metrics
                        batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                        # IS and off-policy metrics already have rollout_corr/ prefix
                        metrics.update(is_metrics)



                    with marked_timer("adv", timing_raw, "brown"):
                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, "pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with marked_timer("update_actor", timing_raw, "red"):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    print("Ready to dump rollout generations:", rollout_data_dir)
                    if rollout_data_dir:
                        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
                            inputs = [i_token.replace("<|endoftext|>", "") for i_token in self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=False)]
                            outputs = []
                            for o in self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=False):
                                # Remove the end of text token if it exists
                                if "<|endoftext|>" in o:
                                    outputs.append(o.split("<|endoftext|>")[0] + "<|endoftext|>")
                                else:
                                    outputs.append(o)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            sample_gts = [
                                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None)
                                for item in batch
                            ]

                            # The reward_extra_infos_dict can be different from the batch due to the dynamic sampling. Use the value in the batch instead.
                            new_reward_extra_infos_dict = {}
                            if reward_extra_infos_dict:
                                for k in reward_extra_infos_dict.keys():
                                    get_value = batch.non_tensor_batch.get(k, None)
                                    new_reward_extra_infos_dict[k] = get_value
                                                        
                            advantages = batch.batch["advantages"][:, 0].cpu().tolist()
                            rollout_is_weights = batch.batch.get("rollout_is_weights", None)
                            if rollout_is_weights is not None:
                                rollout_is_weights_0 = rollout_is_weights[:, 0].cpu().tolist() # only meaningful for sequence-level IS
                            not_mask_seq = batch.batch["response_mask"].any(-1).cpu().tolist() # only meaningful for sequence-level IS
                            sequence_entropy = batch.batch["sequence_entropy"].cpu().tolist()
                            use_rm = batch.non_tensor_batch["use_rm"].tolist()
                            id_list = batch.non_tensor_batch["id"].tolist()

                            new_reward_extra_infos_dict["advantages"] = advantages
                            if rollout_is_weights is not None:
                                new_reward_extra_infos_dict["rollout_is_weights_0"] = rollout_is_weights_0
                            else:
                                new_reward_extra_infos_dict["rollout_is_weights_0"] = [1.0] * len(advantages)
                            new_reward_extra_infos_dict["not_mask_seq"] = not_mask_seq
                            new_reward_extra_infos_dict["sequence_entropy"] = sequence_entropy
                            new_reward_extra_infos_dict["use_rm"] = use_rm
                            new_reward_extra_infos_dict["id"] = id_list

                            # Send the uid to dump function
                            uid_list = [uid for uid in batch.non_tensor_batch["uid"]]
                            # Sort the same rollout based on the reasoning module used
                            # TODO: Fix the code here. Determine the reasoning module used and assign value to uid
                            reasoning_module_path = self.config.actor_rollout_ref.rollout.custom_rollout_args.reasoning_module_path
                            if reasoning_module_path is not None:
                                try:
                                    if ".json" == reasoning_module_path[-5:]:
                                        reasoning_modules = json.load(open(reasoning_module_path, "r"))
                                    elif ".jsonl" == reasoning_module_path[-6:]:
                                        reasoning_modules = []
                                        for line in open(reasoning_module_path, "r").readlines():
                                            reasoning_modules += json.loads(line.strip())['ideas']
                                    else:
                                        raise ValueError(f"Unsupported reasoning module file format: {reasoning_module_path}")
                                    used_r_module_list = []
                                    for d_idx, output in enumerate(outputs):
                                        used_r_module = 0 # 0 is none
                                        for r_idx, r_module in enumerate(reasoning_modules):
                                            if r_module in output:
                                                used_r_module = (r_idx + 1) # 1 to 16
                                                break
                                        # Add to uid for sorting
                                        uid_list[d_idx] += f"-{used_r_module*0.000001}"
                                        used_r_module_list.append(used_r_module)
                                    # Also add another key to the reward_extra_infos_dict
                                    new_reward_extra_infos_dict["used_r_module"] = used_r_module_list
                                except:
                                    print("🚨 WARNING: Cannot load reasoning modules...")
                            else:
                                # Add by use_rm
                                uid_list = [f"{uid}-{use_rm[d_idx]}" for d_idx, uid in enumerate(uid_list)]

                            replay_dir = self.config.actor_rollout_ref.rollout.custom_rollout_args.get("replay_rollout_dir", "")
                            if not self.config.actor_rollout_ref.rollout.custom_rollout_args.replay_rollout:
                                replay_dir = ""

                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                gts=sample_gts,
                                scores=scores,
                                reward_extra_infos_dict=new_reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                                sort_uid = uid_list,
                                replay_dir = replay_dir
                            )
                    
                    # validate
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        with marked_timer("testing", timing_raw, "green"):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with marked_timer("save_checkpoint", timing_raw, "green"):
                            self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.trainer.profile_steps
                        if self.config.trainer.profile_steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.trainer.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                timing_raw = defaultdict(float)  # clear timing

                metrics["train/num_gen_batches"] = num_gen_batches
                batch = None
                num_prompt_in_batch = 0
                num_gen_batches = 0

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1
                self.gen_steps += 1
