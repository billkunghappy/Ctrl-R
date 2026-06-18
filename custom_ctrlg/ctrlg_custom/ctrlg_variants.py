from .ctrlg_batch_logprocs import CtrlgBatchLogitsProcessor
from vllm.config import VllmConfig
from .keyphrases.v1 import CONSTRAINTS_DICT as CONSTRAINTS_V1
import torch


class Qwen3BaseCtrlgProcessorV1(CtrlgBatchLogitsProcessor):
    """Qwen3-8B-Base controlled-rollout processor (final 8B setting)."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device, is_pin_memory: bool):
        super().__init__(
            vllm_config=vllm_config,
            device=device,
            is_pin_memory=is_pin_memory,
            hmm_model_path='billkunghappy/hmm_Qwen3-8B-Base-Dapo-V7-S60-Step2000',
            tokenizer_path='Qwen/Qwen3-8B-Base',
            min_new_tokens=1,
            max_new_tokens=1024*12,
            alpha=1.0,
            constraints_dict=CONSTRAINTS_V1,
            soft_constraints=True,
        )
        print("⚙️ Initialized Qwen3BaseCtrlgProcessorV1")


class Qwen3BaseCtrlgProcessor1p7BV1(CtrlgBatchLogitsProcessor):
    """Qwen3-1.7B-Base controlled-rollout processor (final 1.7B setting)."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device, is_pin_memory: bool):
        super().__init__(
            vllm_config=vllm_config,
            device=device,
            is_pin_memory=is_pin_memory,
            hmm_model_path='billkunghappy/hmm_Qwen3-1.7B-Base-Dapo-V6-S60-4096-Step2000',
            tokenizer_path='Qwen/Qwen3-1.7B-Base',
            min_new_tokens=1,
            max_new_tokens=1024*6,
            alpha=1.0,
            constraints_dict=CONSTRAINTS_V1,
            soft_constraints=True,
        )
        print("⚙️ Initialized Qwen3BaseCtrlgProcessor1p7BV1")
