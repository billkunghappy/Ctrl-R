# ctrlg_custom

Custom Ctrl-G logits processors for vLLM, used to control the RL rollout process
in Ctrl-R. Each processor wraps a distilled HMM and steers generation toward
target reasoning patterns (see `ctrlg_custom/ctrlg_variants.py`).

## Installation

```bash
pip install -e .
```

## Usage

vLLM resolves a processor by `"<module>:<ClassName>"`, e.g. the training entry
scripts set `logits_processors=["ctrlg_custom:Qwen3BaseCtrlgProcessorV1"]`.

```python
from ctrlg_custom import Qwen3BaseCtrlgProcessorV1        # final 8B setting
from ctrlg_custom import Qwen3BaseCtrlgProcessor1p7BV1    # final 1.7B setting
```

Each variant pins its HMM checkpoint, tokenizer, the per-class HMM-logits weight
`alpha`, and the constraint dictionary (`keyphrases/v1.py`).
