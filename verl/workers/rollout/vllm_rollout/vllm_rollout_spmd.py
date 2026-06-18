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
The vllm_rollout that can be applied in different backend
When working with FSDP:
- Use DTensor weight loader (recommended) or HF weight loader
- Utilize state_dict from the FSDP to synchronize the weights among tp ranks in vLLM
When working with Megatron:
- Use Megatron weight loader
- During training, only the current pp stage holds the parameters
- Before inference, broadcast the parameters of the current pp rank
  to all other pp ranks (all pp ranks holds all the parameters)
- Bind the parameters to the inference engine
- Do inference in tp. pp is treated as additional dp
- After inference, all the parameters that doesn't belong to this pp rank is freed.
"""

import getpass
import logging
import os
import pickle
import socket
import threading
from contextlib import contextmanager
from copy import deepcopy
from types import MethodType
from typing import Any

import numpy as np
import ray
import torch
import torch.distributed
import zmq
from filelock import FileLock
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
from vllm import LLM, SamplingParams
from vllm.distributed import parallel_state as vllm_ps
from vllm.lora.request import LoRARequest
# from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.worker.worker_base import WorkerWrapperBase

from verl import DataProto
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.torch_functional import get_response_mask, pad_2d_list_to_length
from verl.workers.rollout.base import BaseRollout
import random, os
import torch
import torch.nn.functional as F
from typing import List, Dict
import re

def extract_answer_terms(output_text):
    """
    Extract all answers after 'Answer:'.
    """
    answers = re.findall(r"Answer:", output_text)
    return [a.strip() for a in answers if a.strip()]

def has_repeated_answer(output_text, threshold):
    answer_terms = extract_answer_terms(output_text)
    if len(answer_terms) > threshold:
        return True
    return False

def has_repeated_token_ids(token_ids, check_token_ids=[16141, 25], threshold=5):
    n = len(check_token_ids)
    if n == 0 or len(token_ids) < n:
        return False
    
    count = 0
    for i in range(len(token_ids) - n + 1):
        if token_ids[i:i+n] == check_token_ids:
            count += 1
            if count >= threshold:
                return True
    return False


def entropy_based_temperature_processor(token_ids, logits, temperature=1.0, alpha=0.2):
    # Avoid in-place ops that cause gradient retention
    with torch.no_grad():
        probs = F.softmax(logits, dim=-1)  # shape: [vocab_size] or [batch, vocab_size]
        log_probs = torch.log(probs + 1e-10)

        # Compute entropy per token (assuming logits is [batch_size, vocab_size])
        entropy = -torch.sum(probs * log_probs, dim=-1)  # shape: [batch_size] or scalar

        # Compute per-token temperature
        T = temperature * torch.exp(-alpha * entropy)
        T = torch.clamp(T, min=0.2, max=2.0)

    # Reshape T to broadcast over logits
    if T.ndim == 1:
        T = T[:, None]

    logits = logits / T
    return logits

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# TODO
# 1. support pp in vllm
# 2. passing tokenizer is not necessary? no encoding/decoding is happending here
# 3. simplify init logics


# NOTE(sgm): add for verl. We can optimize it by making the dataloader yield List[int] without padding.
def _pre_process_inputs(pad_token_id, prompt_token_ids: torch.Tensor) -> list[int]:
    # remove the left padding in the prompt token_id
    # pad_token_id = self.llm_engine.tokenizer.pad_token_id if self.llm_engine.tokenizer.pad_token_id
    # is not None else self.llm_engine.tokenizer.eos_token_id
    non_pad_index = torch.nonzero(prompt_token_ids != pad_token_id, as_tuple=False)[0][0]
    token_ids = prompt_token_ids[non_pad_index:].tolist()
    return token_ids


class vLLMRollout(BaseRollout):
    def __init__(self, model_path: str, config: DictConfig, tokenizer, model_hf_config, **kwargs):
        """A vLLM rollout. It requires the module is supported by the vllm.

        Args:
            module: module here follows huggingface APIs
            config: DictConfig
            tokenizer: the task/model tokenizer
            model_hf_config: the huggingface config to initiallize the generating model in vllm
            **kwargs: train_tp, for Megatron Backend to initialize hybrid engine (zero redundancy) process group
        """
        super().__init__()
        self.config = config

        tensor_parallel_size = self.config.get("tensor_model_parallel_size", 1)
        assert tensor_parallel_size <= torch.distributed.get_world_size(), (
            "tensor parallel size should be less than or equal to the world size"
        )
        max_num_batched_tokens = self.config.get("max_num_batched_tokens", 8192)

        if kwargs.get("train_tp") is not None:
            # deployed with megatron
            import os

            os.environ["CUDA_TIMER_STREAM_KAFKA_ENABLE"] = "0"
            os.environ["MEGATRON_IMPORT_TIMERS"] = "0"
            vllm_ps.initialize_model_parallel(tensor_model_parallel_size=tensor_parallel_size)

        rope_scaling_config = getattr(model_hf_config, "rope_scaling", None)
        if not rope_scaling_config:
            max_position_embeddings = None
            if hasattr(model_hf_config, "max_position_embeddings"):
                max_position_embeddings = model_hf_config.max_position_embeddings
            elif hasattr(model_hf_config, "llm_config") and hasattr(
                model_hf_config.llm_config, "max_position_embeddings"
            ):
                max_position_embeddings = model_hf_config.llm_config.max_position_embeddings
            elif hasattr(model_hf_config, "text_config") and hasattr(
                model_hf_config.text_config, "max_position_embeddings"
            ):
                max_position_embeddings = model_hf_config.text_config.max_position_embeddings
            if max_position_embeddings is None:
                raise ValueError("max_position_embeddings not found in model_hf_config")
            assert max_position_embeddings >= config.prompt_length + config.response_length, (
                "model context length should be greater than total sequence length"
            )
        else:
            # handle type where there's a length extend factor
            # see https://qwen.readthedocs.io/en/latest/deployment/vllm.html#extended-context-support
            # for using yarn as an example
            rope_scaling_factor = rope_scaling_config.get("factor", 1.0)

            assert (
                model_hf_config.max_position_embeddings * rope_scaling_factor
                >= config.prompt_length + config.response_length
            ), (
                "model context length should be greater than total sequence length, "
                + f"got rope_scaling_factor={rope_scaling_factor} and "
                + f"max_position_embeddings={model_hf_config.max_position_embeddings}"
            )

        max_model_len = int(config.max_model_len or config.prompt_length + config.response_length)
        # if self.config.custom_rollout_flag is not None:
        #     # Set the max_model_len to a smaller value for DRM, to avoid out of length when adding reasoning module into response
        #     if self.config.custom_rollout_flag == "drm":
        #         old_max_model_len = max_model_len
        #         max_model_len = int(config.max_model_len or config.prompt_length + config.response_length - self.config.custom_rollout_args.response_length_offset)
        #         print(f"Offset the max_model_len for DRM from {old_max_model_len} to {max_model_len}, to avoid out of length when adding reasoning module into response.")

        if max_num_batched_tokens < max_model_len and self.config.enable_chunked_prefill:
            raise ValueError(
                "Enable chunked prefill, max_num_batched_tokens is smaller than max_model_len, \
                             please increase max_num_batched_tokens or disable chunked prefill"
            )

        trust_remote_code = kwargs.get("trust_remote_code", False)
        load_format = "dummy" if config.load_format.startswith("dummy") else config.load_format

        lora_kwargs = kwargs.pop("lora_kwargs", {})
        self.lora_kwargs = lora_kwargs
        # copy it to avoid secretly modifying the engine config
        engine_kwargs = (
            {}
            if "engine_kwargs" not in config or "vllm" not in config.engine_kwargs
            else OmegaConf.to_container(deepcopy(config.engine_kwargs.vllm))
        )
        # For each vLLM engine parameter,
        # - `None` means not setting it, so we pop it, and leave it to vLLM default value
        #    (which can vary across different vLLM versions);
        # - Otherwise it's the desired value we want to explicitly set.
        engine_kwargs = {key: val for key, val in engine_kwargs.items() if val is not None}
        if config.get("limit_images", None):  # support for multi-image data
            engine_kwargs["limit_mm_per_prompt"] = {"image": config.get("limit_images")}

        self.inference_engine = LLM(
            model=model_path,
            enable_sleep_mode=config.free_cache_engine,
            tensor_parallel_size=tensor_parallel_size,
            distributed_executor_backend="external_launcher",
            dtype=config.dtype,
            enforce_eager=config.enforce_eager,
            gpu_memory_utilization=config.gpu_memory_utilization,
            disable_custom_all_reduce=True,
            skip_tokenizer_init=False,
            max_model_len=max_model_len,
            load_format=load_format,
            disable_log_stats=config.disable_log_stats,
            max_num_batched_tokens=max_num_batched_tokens,
            enable_chunked_prefill=config.enable_chunked_prefill,
            enable_prefix_caching=True,
            trust_remote_code=trust_remote_code,
            seed=config.get("seed", 0),
            **lora_kwargs,
            **engine_kwargs,
        )

        # Offload vllm model to reduce peak memory usage
        if config.free_cache_engine:
            self.inference_engine.sleep(level=1)

        max_tokens=config.response_length
        OFFSET_MAX_TOKENS = False
        if self.config.custom_rollout_flag is not None:
            # Set the max_tokens to a smaller value for DRM, to avoid out of length when adding reasoning module into response
            if self.config.custom_rollout_flag in ["drm", "dcs"]: # Diverse Reasoning Module or Diverse Concept and Strategy
                # Don't need to set response length offset for `self.config.custom_rollout_flag == "rm_correct"`
                old_max_tokens = max_tokens
                max_tokens = config.response_length - self.config.custom_rollout_args.response_length_offset
                print(f"Offset the max_tokens for {self.config.custom_rollout_flag} from {old_max_tokens} to {max_tokens}, to avoid out of length when adding reasoning module into response.")
                OFFSET_MAX_TOKENS = True
        kwargs = dict(
            n=1,
            logprobs=0,  # can be set to 0 and let actor to recompute
            max_tokens=max_tokens,
        )

        kwargs["detokenize"] = False

        # supporting adding any sampling params from the config file
        for k in config.keys():
            if hasattr(SamplingParams(), str(k)) and k != "seed":
                kwargs[k] = config.get(k)
        kwargs["n"] = 1  # already repeat in ray_trainer
        
        self.sampling_params = SamplingParams(**kwargs)

        self.pad_token_id = tokenizer.pad_token_id
        
        if self.config.custom_rollout_args.dynamic_temperature:
            # Check if temperature is set to 1, if not, we need to add the temperature processor
            assert self.config.temperature == 1, \
                f"self.config.custom_rollout_args.dynamic_temperature is set to True but Temperature {self.config.temperature} is not equal to 1"
            print(f"🌡️ =>>Dynamic temperature is enabled, setting temperature to 1 and adding entropy based temperature processor.")
        if self.config.custom_rollout_flag is not None:
            print(f"🚩 =>>self.config.custom_rollout_flag: {self.config.custom_rollout_flag}")
            rm_template = "<think>\n\n{rm}" if self.config.custom_rollout_args.add_think_token else "{rm}"
            if self.config.custom_rollout_flag == "drm": # Diverse Reasoning Module
                # Load the reasoning modules
                import json
                reasoning_modules = json.load(open(self.config.custom_rollout_args.reasoning_module_path, "r"))
                # Make sure the reasoning modules have two line breaks at the end
                # Fix: Remove this, \n\n seems to cause issues and guide the model to generate roles
                # reasoning_modules = [rm if rm[-2:] == "\n\n" else rm + '\n\n' for rm in reasoning_modules]
                print(f"=>>reasoning_modules: {reasoning_modules}")
                # Tokenize the reasoning modules and store their ids
                # TODO: Change this add think token behavior to be a configurable option
                self.reasoning_modules_ids = [tokenizer.encode(rm_template.format(rm=rm), add_special_tokens=False) for rm in reasoning_modules]
                print(f"=>>self.reasoning_modules_ids: {self.reasoning_modules_ids}")
                max_reasoning_module_length = max([len(rm) for rm in self.reasoning_modules_ids])
            if self.config.custom_rollout_flag in ["dcs", "rm_correct"]: # Diverse Concept and Strategy
                import json
                self.id_to_reasoning_modules_ids = {}
                rm_no_idea = 0
                with open(self.config.custom_rollout_args.reasoning_module_path, "r") as f:
                    for line in f.readlines():
                        # each line is a json object
                        line = line.strip()
                        data = json.loads(line)
                        if len(data["ideas"]) > 0:
                            self.id_to_reasoning_modules_ids[data["id"]] = [tokenizer.encode(rm_template.format(rm=rm), add_special_tokens=False) for rm in data["ideas"]]
                        else: # No reasoning modules for this id, make empty list
                            self.id_to_reasoning_modules_ids[data["id"]] = [[]]
                            rm_no_idea += 1
                print(f"==>>👀 rm_no_idea: {rm_no_idea}")
                max_reasoning_module_length = max([len(rm) for rms in self.id_to_reasoning_modules_ids.values() for rm in rms])
                # Randomly select one id to display
                random_id = random.choice(list(self.id_to_reasoning_modules_ids.keys()))
                print(f"=>>self.id_to_reasoning_modules_ids[{random_id}]: {self.id_to_reasoning_modules_ids[random_id]}")
                # Check if the response_length_offset is larger than reasoning module length
                print(f"👀 =>>max_reasoning_module_length: {max_reasoning_module_length}")
            if OFFSET_MAX_TOKENS:
                assert self.config.custom_rollout_args.response_length_offset > max_reasoning_module_length, \
                    f"response_length_offset {self.config.custom_rollout_args.response_length_offset} should be larger than the max reasoning module length {max_reasoning_module_length}, \
                    otherwise it will cause out of length when adding reasoning module into response."
    
    def custom_vllm_output(self, token_ids: List[int]):
        from vllm import CompletionOutput, RequestOutput
        # Create multiple completion outputs with different token_ids
        outputs = [
            CompletionOutput(
                index=0,
                text="custom completion",
                token_ids=token_ids,
                cumulative_logprob=[],
                logprobs=[]
            ),
        ]

        request_output = RequestOutput(
            request_id="custom_completion_request",
            prompt="",
            prompt_token_ids=[],
            prompt_logprobs=None,
            outputs=outputs,
            finished=True
        )
        
        return request_output

    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    old_sampling_params_args[key] = old_value
                    setattr(self.sampling_params, key, value)
        yield
        # roll back to previous sampling params
        # if len(old_sampling_params_args):
        for key, value in old_sampling_params_args.items():
            setattr(self.sampling_params, key, value)

    @GPUMemoryLogger(role="vllm rollout spmd", logger=logger)
    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        """Generate sequences for a batch of prompts.

        Args:
            batch (DataProto): Input batch.

        Returns:
            DataProto: Output batch.
            - prompts: [bsz, prompt_length], prompt token ids from dataset.
            - responses: [bsz, response_length], output token ids include response tokens
              from LLM generation and observation tokens from tool_calls.
            - response_mask: [bsz, response_length], 1 for LLM generated tokens, 0 for observation/padding tokens.
            - input_ids: [bsz, prompt_length + response_length], whole sequence token ids, including prompt tokens
              and response tokens.
            - attention_mask: [bsz, prompt_length + response_length], 0 for padding tokens, 1 for other tokens.
            - position_ids: [bsz, prompt_length + response_length], incremental position ids.

            For multi-turn conversations:
            responses:     |<- LLM generation ->|<- tool_calls ->|<- LLM generation ->|<- padding ->|
            response_mask: | 1, 1, 1, ..., 1, 1 | 0, 0, .., 0, 0 | 1, 1, 1, ..., 1, 1 | 0, 0, ..., 0|
        """
        idx = prompts.batch["input_ids"]  # (bs, prompt_length)
        # left-padded attention_mask
        attention_mask = prompts.batch["attention_mask"]
        position_ids = prompts.batch["position_ids"]

        # used to construct attention_mask
        eos_token_id = prompts.meta_info["eos_token_id"]
        print(f"⚠️ ==>> eos_token_id: {eos_token_id}")

        batch_size = idx.size(0)

        non_tensor_batch = prompts.non_tensor_batch
        if "raw_prompt_ids" not in non_tensor_batch:
            non_tensor_batch["raw_prompt_ids"] = np.array(
                [_pre_process_inputs(self.pad_token_id, idx[i]) for i in range(batch_size)], dtype=object
            )

        if batch_size != len(non_tensor_batch["raw_prompt_ids"]):
            raise RuntimeError("vllm sharding manager is not work properly.")

        if "multi_modal_data" in non_tensor_batch:
            vllm_inputs = []
            for raw_prompt_ids, multi_modal_data in zip(
                non_tensor_batch.pop("raw_prompt_ids"), non_tensor_batch.pop("multi_modal_data"), strict=True
            ):
                vllm_inputs.append({"prompt_token_ids": raw_prompt_ids, "multi_modal_data": multi_modal_data})
        else:
            vllm_inputs = [
                {"prompt_token_ids": raw_prompt_ids} for raw_prompt_ids in non_tensor_batch.pop("raw_prompt_ids")
            ]

        for input_data in vllm_inputs:
            # Ensure token IDs are lists or numpy arrays
            if not isinstance(input_data["prompt_token_ids"], list | np.ndarray):
                raise TypeError(
                    f"prompt_token_ids must be a list or numpy array, got {type(input_data['prompt_token_ids'])}"
                )

            input_data["prompt_token_ids"] = list(input_data["prompt_token_ids"])

        do_sample = prompts.meta_info.get("do_sample", True)
        is_validate = prompts.meta_info.get("validate", False)
        batch_exp_r = prompts.meta_info.get("batch_exp_r", None)
        use_temperature_dict = prompts.meta_info.get("use_temperature", None)
        global_steps = prompts.meta_info.get("global_steps", None)
        if use_temperature_dict is not None:
            use_temperature = use_temperature_dict.get("temperature", self.config.temperature)
            # use_temperature_rm = use_temperature_dict.get("rm_temperature", self.config.temperature)
        else:
            use_temperature = None
            # use_temperature_rm = None
        print(f"👀 =>>is_validate: {is_validate}, worker batch_exp_r: {batch_exp_r}")
        if not do_sample:
            kwargs = {
                "best_of": 1,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
                "temperature": 0,
                "n": 1,  # if greedy, only 1 response
            }
        elif is_validate:
            # TODO: try **
            kwargs = {
                "top_k": self.config.val_kwargs.top_k,
                "top_p": self.config.val_kwargs.top_p,
                "temperature": self.config.val_kwargs.temperature,
                "n": 1,  # if validate, already repeat in ray_trainer
            }

        # Local Random Generator
        local_rng = random.Random(os.urandom(16))
        lora_requests = None
        if self.lora_kwargs:
            lora_int_ids = list(self.inference_engine.llm_engine.list_loras())
            if len(lora_int_ids) > 0:
                lora_int_id = lora_int_ids[0]
                lora_requests = [
                    LoRARequest(lora_name=f"{lora_int_id}", lora_int_id=lora_int_id, lora_path="/simon-stub-path")
                ] * batch_size

        use_reasoning_modules_bool = np.array([0 for _ in range(len(vllm_inputs))])
        
        sampling_params_list = []
        if use_temperature is not None:
            setattr(self.sampling_params, 'temperature', use_temperature)
        print(f"sampling_params: {self.sampling_params}")
        

        # Ctrl-G specific
        # We set a global rm_type_idx for the whole batch to increase the efficiency. If mix_reasoning_modules is True, then every exploration sample will randomly select a reasoning module type.
        if self.config.custom_rollout_flag in ["ctrlg"]:
            # This one each gpu use different rm_type_idx to increase the diversity
            # rm_type_idx = local_rng.randrange(0, len(self.config.custom_rollout_args.ctrlg_reasoning_type_list))
            # This one each gpu use same rm_type_idx to increase the efficiency
            rm_type_idx = random.randrange(0, len(self.config.custom_rollout_args.ctrlg_reasoning_type_list))
            print(f"👀 ==>> rm_type_idx: {rm_type_idx}")
        else:
            rm_type_idx = None

        
        # users can customize different sampling_params at different run
        with self.update_sampling_params(**kwargs):
            if self.config.custom_rollout_flag is not None and not is_validate:
                if self.config.custom_rollout_args.dynamic_temperature:
                    # If dynamic temperature is enabled, we need to add the temperature processor
                    setattr(self.sampling_params, 'temperature', 1)
                    setattr(self.sampling_params, 'logits_processors', [entropy_based_temperature_processor])
                if self.config.custom_rollout_flag in ["drm", "dcs", "rm_correct", "ctrlg"]: # Diverse Reasoning Module or Diverse Concept and Strategy
                    # Cache the reasoning module as response prefix
                    response_prefix_list = []
                    # Compute the explore num
                    exp_n = int(self.config.n * self.config.custom_rollout_args.exp_r)
                    non_exp_n = self.config.n - exp_n
                    print(f"🅰️ =>>self.config.n: {self.config.n}, non_exp_n: {non_exp_n}, exp_n: {exp_n}")
                    print(f"😀 =>>len(vllm_inputs): {len(vllm_inputs)}")
                    # Verl 5.0.0: Already expanded the vllm_inputs to have n copies, so we can directly use it
                    for data_idx in range(0, len(vllm_inputs), self.config.n):
                        # Get data_id
                        data_id_group = non_tensor_batch['id'][data_idx: data_idx + self.config.n]
                        assert all(x == data_id_group[0] for x in data_id_group), "Error: data_id_group should be the same for all items in the group"
                        data_id = data_id_group[0]

                        # Get expanded vllm inputs
                        vllm_input_group = vllm_inputs[data_idx: data_idx + self.config.n]
                        
                        # First check whether we're going to do rollout exploration
                        rand_num = local_rng.random()
                        if rand_num < batch_exp_r:
                            do_exp = True
                        else:
                            do_exp = False
                        # print(f"🚩 =>>do_exp: {do_exp}, random: {rand_num}, batch_exp_r: {batch_exp_r}")
                        if self.config.custom_rollout_flag == "drm":
                            use_reasoning_modules_ids = [rm for rm in self.reasoning_modules_ids]
                        elif self.config.custom_rollout_flag in ["dcs", "rm_correct"]:
                            # use the reasoning modules ids from the id_to_reasoning_modules_ids
                            if data_id is None:
                                raise ValueError("id is not found in non_tensor_batch, please provide id for dcs rollout")
                            if data_id not in self.id_to_reasoning_modules_ids:
                                raise ValueError(f"id {data_id} is not found in self.id_to_reasoning_modules_ids, please check your reasoning module path")
                            use_reasoning_modules_ids = [rm for rm in self.id_to_reasoning_modules_ids[data_id]]
                        elif self.config.custom_rollout_flag in ["ctrlg"]:
                            # ctrlg doesn't need reasoning modules
                            use_reasoning_modules_ids = [[]]
                            if self.config.custom_rollout_args.mix_constraint_types == "data":
                                # Update the rm_type_idx if not set or mix_constraint_types is True
                                rm_type_idx = local_rng.randrange(0, len(self.config.custom_rollout_args.ctrlg_reasoning_type_list))
                        else:
                            raise ValueError(f"Unknown custom_rollout_flag: {self.config.custom_rollout_flag}")
                        if not do_exp:
                            # If not doing exploration, we set the use_reasoning_modules_ids to a one item list with empty list
                            use_reasoning_modules_ids = [[]]
                        
                        # Get a reasoning module choice for the first non-exploration group
                        reason_module_choice = random.choice(use_reasoning_modules_ids)
                                                
                        for i, vllm_input in enumerate(vllm_input_group):
                            if i < non_exp_n:
                                response_prefix = [] # empty list
                                if self.config.custom_rollout_flag in ["ctrlg"]:
                                    sampling_params_list.append(deepcopy(self.sampling_params))
                            else:
                                if self.config.custom_rollout_args.mix_reasoning_modules:
                                    # Every data will be different
                                    reason_module_choice = random.choice(use_reasoning_modules_ids)
                                # Add reasoning module choice to the vllm_input
                                vllm_input["prompt_token_ids"] = vllm_input["prompt_token_ids"] + reason_module_choice
                                response_prefix = reason_module_choice # list of ids
                                if len(response_prefix) > 0: 
                                    # If has content. Meaning we're using reasoning module for flag `rm_correct` or `drm` or `dcs` with ideas
                                    use_reasoning_modules_bool[data_idx + i] = 1

                                if self.config.custom_rollout_flag in ["ctrlg"]:
                                    if do_exp:
                                        if self.config.custom_rollout_args.mix_constraint_types == "rollout":
                                            # Update the rm_type_idx if not set or mix_constraint_types is True
                                            rm_type_idx = local_rng.randrange(0, len(self.config.custom_rollout_args.ctrlg_reasoning_type_list))
                                        rm_type = self.config.custom_rollout_args.ctrlg_reasoning_type_list[rm_type_idx]
                                        
                                        sp = deepcopy(self.sampling_params)
                                        setattr(sp, 'extra_args', {"clp_id": rm_type})
                                        sampling_params_list.append(sp)
                                        # using ctrl-g here
                                        use_reasoning_modules_bool[data_idx + i] = rm_type_idx + 1 # 0 means not using ctrl-g
                                    else:
                                        sampling_params_list.append(deepcopy(self.sampling_params))
                            response_prefix_list.append(response_prefix)

            send_sampling_params = sampling_params_list if len(sampling_params_list) > 0 else self.sampling_params
            
            # Further optimize the performance when using ctrlg
            if self.config.custom_rollout_args.sep_gen and self.config.custom_rollout_flag in ["ctrlg"] and not is_validate:
                # Helper function to get clp_id value from sampling param
                def get_clp_id(sp):
                    if hasattr(sp, 'extra_args') and sp.extra_args is not None and 'clp_id' in sp.extra_args:
                        return sp.extra_args['clp_id']
                    else:
                        return 0  # Default value for no clp_id
                
                # For faster inference, we separate the inputs by extra_args.clp_id value
                # Call the inference engine for each group of inputs
                outputs = [None] * len(vllm_inputs) # placeholder
                
                # Group indices by clp_id value
                clp_id_groups = {}
                for i, sp in enumerate(send_sampling_params):
                    clp_id_value = get_clp_id(sp)
                    if clp_id_value not in clp_id_groups:
                        clp_id_groups[clp_id_value] = []
                    clp_id_groups[clp_id_value].append(i)
                
                # Verify all indices are accounted for
                total_indices = sum(len(indices) for indices in clp_id_groups.values())
                assert total_indices == len(vllm_inputs), "Error in separating clp_id groups"
                
                for clp_id_value, indices in clp_id_groups.items():
                    # Separate the vllm_inputs and send_sampling_params
                    if len(indices) > 0:
                        vllm_inputs_group = [vllm_inputs[i] for i in indices]
                        send_sampling_params_group = [send_sampling_params[i] for i in indices]
                        lora_requests_group = [lora_requests[i] for i in indices] if lora_requests is not None else None
                        outputs_group = self.inference_engine.generate(
                            prompts=vllm_inputs_group,  # because we have already convert it to prompt token id
                            sampling_params=send_sampling_params_group,
                            lora_request=lora_requests_group,
                            use_tqdm=True,
                        )
                        for output_idx, out in zip(indices, outputs_group):
                            outputs[output_idx] = out
                # Verify all outputs are filled
                assert all(o is not None for o in outputs), "Some outputs are not filled in ctrlg generation"
                
            else:
                if self.config.custom_rollout_args.debug_skip_gen:
                    assert not self.config.calculate_log_probs, "Debug skip gen cannot calculate log probs during rollout"
                    _filled_input_ids = random.choices(list(range(100, 10000)), k = self.config.response_length)
                    outputs = [self.custom_vllm_output(token_ids=_filled_input_ids) for _ in range(len(vllm_inputs))]
                else:
                    outputs = self.inference_engine.generate(
                        prompts=vllm_inputs,  # because we have already convert it to prompt token id
                        sampling_params=send_sampling_params,
                        lora_request=lora_requests,
                        use_tqdm=True,
                    )
            # Cleanup ctrlg logits processor for more memory during update_actor
            if self.config.custom_rollout_flag in ["ctrlg"] and not is_validate:
                cleanup_sp = deepcopy(self.sampling_params)
                setattr(cleanup_sp, 'extra_args', {"clean_up": True})
                setattr(cleanup_sp, 'max_tokens', 1) # only need to generate 1 token for cleanup
                _cleanup_output = self.inference_engine.generate(
                    prompts=vllm_inputs[:1],  # dummy call to warm up
                    sampling_params=cleanup_sp,
                    lora_request=lora_requests,
                    use_tqdm=False,
                )
                del _cleanup_output

            # rm_correct overwrite the outputs_exploration element if the rm is not empty
            if self.config.custom_rollout_flag in ["rm_correct"] and not is_validate:
                assert not self.config.calculate_log_probs, "rm_correct cannot calculate log probs during rollout"
                # Force the entire response if reasoning module is not empty
                for rm_idx, rm in enumerate(response_prefix_list):
                    # Check if rm is not empty, we update the outputs_exploration
                    if len(rm) > 0:
                        # Force the response. Overwrite the outputs_exploration with empty output
                        empty_output = self.custom_vllm_output(token_ids=[])
                        # Check eos at end of reasoning module. Add if not exists, add eos token at the end
                        if rm[-1] != eos_token_id:
                            rm.append(eos_token_id)
                        # Overwrite the outputs_exploration element with empty output
                        outputs[rm_idx] = empty_output
                        # The final response is the response_prefix + output. Here it will be response_prefix (with eos) + []

            # TODO(sgm): disable logprob when recompute_log_prob is enable
            # if n = 1: (bs, response_length) ; if n > 1: (bs * n, response_length)

            response = []
            rollout_log_probs = []
            for output in outputs:
                for sample_id in range(len(output.outputs)):
                    response_ids = output.outputs[sample_id].token_ids
                    response.append(response_ids)
                    if self.config.calculate_log_probs:
                        # TODO: verify if the current logprob calculation is based on the raw logits or after logits processors
                        curr_log_prob = []
                        for i, logprob in enumerate(output.outputs[sample_id].logprobs):
                            curr_log_prob.append(logprob[response_ids[i]].logprob)
                        rollout_log_probs.append(curr_log_prob)

            
            #  Replay rollout for ctrlg
            if self.config.custom_rollout_flag == "ctrlg" and self.config.custom_rollout_args.replay_rollout and not is_validate:
                # Try to load the replay rollout from the path
                id_to_cnst_to_replay_rollout = None
                if self.config.custom_rollout_args.replay_rollout_dir is not None:
                    if global_steps == 1:
                        replay_rollout_path = self.config.custom_rollout_args.replay_rollout_init_file
                    else:
                        replay_rollout_path = os.path.join(self.config.custom_rollout_args.replay_rollout_dir, f"{global_steps-1}.pkl") # use the previous step rollout
                    # load the replay rollout from the path
                    if os.path.exists(replay_rollout_path):
                        try:
                            with open(replay_rollout_path, "rb") as f:
                                id_to_cnst_to_replay_rollout = pickle.load(f)
                            print(f"✅ =>>Successfully load replay rollout from {replay_rollout_path}, #data_id: {len(id_to_cnst_to_replay_rollout)}")
                        except Exception as e:
                            print(f"⚠️ Warning: Failed to load replay rollout from {replay_rollout_path}, error: {e}")
                    else:
                        print(f"⚠️ Warning: replay rollout path {replay_rollout_path} does not exist. Cannot replay rollout.")
                if id_to_cnst_to_replay_rollout is not None:
                    assert not self.config.calculate_log_probs, "Replay cannot calculate log probs during rollout"
                    repeat_log = {}
                    # Ctrlg replay. Replace the one with repetitive answers
                    for data_idx in range(0, len(vllm_inputs), self.config.n):
                        # Get data_id
                        data_id_group = non_tensor_batch['id'][data_idx: data_idx + self.config.n]
                        assert all(x == data_id_group[0] for x in data_id_group), "Error: data_id_group should be the same for all items in the group"
                        data_id = data_id_group[0]
                        # Get response group and send_sampling_params group
                        response_group = response[data_idx: data_idx + self.config.n]
                        sampling_params_group = send_sampling_params[data_idx: data_idx + self.config.n]
                        # Get constraints group from sampling_params_group
                        cnst_group = []
                        for sp in sampling_params_group:
                            if hasattr(sp, 'extra_args') and sp.extra_args is not None and 'clp_id' in sp.extra_args:
                                cnst_group.append(sp.extra_args['clp_id'])
                            else:
                                cnst_group.append(None) # no constraint
                        # Start replacing repetitive rollout
                        for i, (resp, cnst) in enumerate(zip(response_group, cnst_group)):
                            # Check for repetitive "Answer:" term (To replace with replay rollout if exists)
                            if cnst is not None:
                                if cnst not in repeat_log:
                                    repeat_log[cnst] = {"repeat": 0, "replace": 0, "total": 0}
                                repeat_log[cnst]["total"] += 1
                                # Only check the response with constraints
                                if has_repeated_token_ids(resp):
                                    repeat_log[cnst]["repeat"] += 1
                                    # print(f"♻️ =>>Found repetitive answer for data_id {data_id}, constraint: {cnst}, use replay rollout if exists")
                                    # Try to replace with replay rollout if exists
                                    try: 
                                        replay_rollout_list = id_to_cnst_to_replay_rollout[data_id][cnst]
                                        if len(replay_rollout_list) > 0:
                                            replay_rollout = random.choice(replay_rollout_list)
                                            response[data_idx + i] = replay_rollout
                                            repeat_log[cnst]["replace"] += 1
                                            # print(f"🔁 =>>Replace the response with replay rollout for data_id {data_id}, constraint: {cnst}, #token_ids: {len(replay_rollout)}")
                                        else:
                                            print(f"⚠️ Warning: Empty replay rollout list for data_id {data_id}, constraint: {cnst}")
                                    except KeyError:
                                        print(f"⚠️ Warning: No replay rollout found for data_id {data_id}, constraint: {cnst}")
                                # TODO: Actually, the save part should be done in the ray_trainer to share the replay rollout among different workers
                                # So here we don't need to send the answer
                                # The save can be written with the dump_rollout function in the ray_trainer. Also can use the existing one to collect
                                # Need to load the replay rollout from the path everytime enter the function. Need to check whether it is set
                    # Print the repeat log
                    for cnst, log in repeat_log.items():
                        print(f"♻️ =>>Repeat log for constraint '{cnst}': {log['repeat']} / {log['total']} = {log['repeat'] / log['total']:.2%}, replaced with replay rollout: {log['replace']}")


            

            if self.config.custom_rollout_flag is not None and not is_validate:
                if self.config.custom_rollout_flag in ["drm", "dcs", "rm_correct"]: # Diverse Reasoning Module or Diverse Concept and Strategy
                    assert not self.config.calculate_log_probs, "\"drm\", \"dcs\", \"rm_correct\" cannot calculate log probs during rollout"
                    # Add the response prefix to the outputs
                    for i in range(len(response)):
                        if self.config.custom_rollout_flag == "rm_correct":
                            assert (len(response[i]) == 0) or (len(response_prefix_list[i]) == 0), f"rm_correct should have empty response (got {len(response[i])}) or empty response_prefix (got {len(response_prefix_list[i])}), please check your reasoning module"
                        response[i] = response_prefix_list[i] + response[i]
            # add use_reasoning_modules_bool to non_tensor_batch
            non_tensor_batch["use_rm"] = use_reasoning_modules_bool
            response = pad_2d_list_to_length(response, self.pad_token_id, max_length=self.config.response_length).to(idx.device)

            if self.config.calculate_log_probs:
                # raise NotImplementedError(
                #     "Currently the modification code does not support log probs calculation, \
                #     please use the original vllm_rollout_spmd.py"
                # )
                rollout_log_probs = pad_2d_list_to_length(
                    rollout_log_probs, -1, max_length=self.config.response_length
                ).to(idx.device)
                rollout_log_probs = rollout_log_probs.to(torch.float32)
            seq = torch.cat([idx, response], dim=-1)

        response_length = response.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).expand(batch_size, -1)
        if position_ids.dim() == 3:  # qwen2vl mrope
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, 3, -1)

        # TODO(sgm): fix position_ids on right_pad
        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1, | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3, | 4,5,6,7,8,9,10,11]
        response_position_ids = position_ids[..., -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        response_attention_mask = get_response_mask(
            response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype
        )
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)
        
        # Log response and attention mask details for debugging
        # if not is_validate:
        #     print(f"🐞 Response[0] token_ids: {response[0].tolist()}")
        #     print(f"🐞 Response_attention_mask[0]: {response_attention_mask[0].tolist()}")
        #     print(f"🐞 Response[7] token_ids: {response[7].tolist()}")
        #     print(f"🐞 Response_attention_mask[7]: {response_attention_mask[7].tolist()}")

        # all the tp ranks should contain the same data here. data in all ranks are valid
        batch = TensorDict(
            {
                "prompts": idx,
                "responses": response,
                "input_ids": seq,  # here input_ids become the whole sentences
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            batch_size=batch_size,
        )
        if self.config.calculate_log_probs:
            # we will recompute old log prob with actor
            batch["rollout_log_probs"] = rollout_log_probs

        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)


# https://github.com/vllm-project/vllm/issues/13175
def _monkey_patch_compute_logits(model, vocab_size: int):
    original_compute_logits = model.compute_logits

    def compute_logits(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        logits = original_compute_logits(*args, **kwargs)
        logits[..., vocab_size:] = float("-inf")
        return logits

    model.compute_logits = MethodType(compute_logits, model)


class vLLMAsyncRollout:
    """vLLMAsyncRollout is a thin wrapper of WorkerWrapperBase,
    which is engine in single worker process.
    """

    def __init__(self, model_path: str, config: DictConfig, tokenizer, model_hf_config, **kwargs):
        self.tokenizer = tokenizer

        # Engine is deferred to be initialized in init_worker
        self.config = config
        self.inference_engine: WorkerWrapperBase = None
        self.sharding_manager = None
        self.is_sleep = False
        self.address = self._init_zeromq()

    def _init_zeromq(self) -> str:
        tensor_parallel_size = self.config.tensor_model_parallel_size

        # single node: ipc, multi nodes: tcp
        local_world_size = int(os.environ["RAY_LOCAL_WORLD_SIZE"])
        socket_type = "ipc" if tensor_parallel_size <= local_world_size else "tcp"

        # File lock to prevent multiple workers listen to same port
        with FileLock(f"/tmp/verl_vllm_zmq_{getpass.getuser()}.lock"):
            if socket_type == "ipc":
                pid = os.getpid()
                address = f"ipc:///tmp/verl_vllm_zmq_{pid}_{getpass.getuser()}.ipc"
            else:
                ip, port = self._get_free_port()
                address = f"tcp://{ip}:{port}"
            context = zmq.Context()
            self.socket = context.socket(zmq.REP)
            self.socket.bind(address)

        self.loop_thread = threading.Thread(target=self._loop_forever)
        self.loop_thread.start()

        return address

    def _get_free_port(self):
        ip = ray.util.get_node_ip_address()
        with socket.socket() as sock:
            sock.bind(("", 0))
            port = sock.getsockname()[1]
        return ip, port

    def _loop_forever(self):
        while True:
            message = self.socket.recv()
            method, args, kwargs = pickle.loads(message)
            result = self.execute_method(method, *args, **kwargs)
            self.socket.send(pickle.dumps(result))

    def get_zeromq_address(self):
        return self.address

    def init_worker(self, all_kwargs: list[dict[str, Any]]):
        """Initialize worker engine."""
        all_kwargs[0]["rank"] = int(os.environ["RANK"])
        all_kwargs[0]["local_rank"] = 0

        self.vllm_config = all_kwargs[0]["vllm_config"]
        self.inference_engine = WorkerWrapperBase(vllm_config=self.vllm_config)
        self.inference_engine.init_worker(all_kwargs)

    def load_model(self, *args, **kwargs):
        self.inference_engine.load_model(*args, **kwargs)

        # inference engine is initialized now, update sharding manager
        self.sharding_manager.inference_engine = self.inference_engine
        self.sharding_manager.model_runner = self.inference_engine.worker.model_runner

        _monkey_patch_compute_logits(self.inference_engine.worker.model_runner.model, len(self.tokenizer))

    def sleep(self, *args, **kwargs):
        """Offload model weights and discard kv cache."""
        if self.is_sleep:
            return
        self.sharding_manager.__exit__(None, None, None)
        self.is_sleep = True

    def wake_up(self, *args, **kwargs):
        """Load model weights and build kv cache."""
        if not self.is_sleep:
            return
        self.sharding_manager.__enter__()  # pylint: disable=C2801
        self.is_sleep = False

    def execute_method(self, method: str | bytes, *args, **kwargs):
        if method == "init_worker":
            return self.init_worker(*args, **kwargs)
        elif method == "load_model":
            return self.load_model(*args, **kwargs)
        elif method == "sleep":
            return self.sleep(*args, **kwargs)
        elif method == "wake_up":
            return self.wake_up(*args, **kwargs)
        else:
            return self.inference_engine.execute_method(method, *args, **kwargs)
