# AGENTS.md

Research fork of **MMDetection v3.3.0** (OpenMMLab) focused on **GroundingCLIP**
-- open-vocabulary object detection replacing BERT with CLIP text encoders.
Custom work lives in `mmdet/models/language_models/`, `mmdet/models/detectors/`,
and `configs/groundingCLIP/`. Target hardware: NVIDIA H200 GPUs (CUDA 12.4+).

## Build & Environment Setup

```bash
# Full environment setup (Conda + PyTorch 2.4.1 + MMCV + mmdet)
bash setup.sh

# Or manually after Conda env is active:
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
mim install "mmengine>=0.10.0"
# Build MMCV from source (v2.1.0) with MMCV_WITH_OPS=1
pip install transformers nltk fairscale
pip install -e .   # Install this project in editable mode
```

## Train & Test Commands

```bash
# Single-GPU training
python tools/train.py <config_path>
# Multi-GPU distributed training (e.g. 4 GPUs)
bash tools/dist_train.sh <config_path> 4
# Single-GPU evaluation (requires checkpoint)
python tools/test.py <config_path> <checkpoint_path>
# Multi-GPU distributed evaluation
bash tools/dist_test.sh <config_path> <checkpoint_path> 4
# Useful flags: --work-dir <dir>, --amp, --auto-scale-lr, --resume [path|auto]
```

## Tests

There is **no formal unit test suite** (no pytest, no `tests/` directory).
Files named `*_test.py` are model implementation variants, not tests.
Validation is done via `tools/test.py` against datasets with mAP evaluation.

## Linting & Formatting

Configured in `setup.cfg`. **Line length: 79 characters.**

```bash
yapf -i <file.py>        # Formatting (PEP 8 based)
isort <file.py>           # Import sorting (line_length=79, multi_line_output=0)
flake8 <file.py>          # Linting (mmdet/configs/* ignores F401,F403,F405)
codespell <file.py>       # Spell checking
```

Run all four on any file you modify:
`isort <file.py> && yapf -i <file.py> && flake8 <file.py> && codespell <file.py>`

## Code Style Guidelines

### File Header

Every `.py` file starts with: `# Copyright (c) OpenMMLab. All rights reserved.`

### Imports

Four groups separated by blank lines, in this order:
1. **Standard library** (`import os`, `from typing import ...`)
2. **Third-party** (`import torch`, `from mmengine...`, `from mmcv...`)
3. **Local absolute** (`from mmdet.registry import MODELS`)
4. **Local relative** (`from .bert import BertModel`, `from ..layers import ...`)

Use `try/except ImportError` for optional deps (e.g., `transformers`), setting
them to `None` on failure, with a runtime `raise RuntimeError(...)` when needed.

```python
try:
    from transformers import CLIPTokenizerFast
except ImportError:
    CLIPTokenizerFast = None
```

### Type Annotations

- **Always annotate** function signatures (args and return type).
- Use `typing` imports: `Dict`, `List`, `Optional`, `Tuple`, `Union`, `Sequence`.
- Use `Tensor` from `torch`, custom aliases from `mmdet.utils` (`ConfigType`,
  `InstanceList`) and `mmdet.structures` (`SampleList`, `OptSampleList`).
- **Do not annotate** local variables.

### Naming Conventions

| Element       | Convention              | Example                              |
|---------------|-------------------------|--------------------------------------|
| Classes       | PascalCase              | `GroundingDINOIndependent`           |
| Class variants| PascalCase + underscore | `GroundingDINO_MoE`                  |
| Functions     | snake_case              | `forward_encoder`, `get_positive_map`|
| Private       | `_` prefix              | `_init_layers`, `_parse_class_names` |
| Variables     | snake_case              | `text_token_mask`, `eot_embeddings`  |
| Constants     | UPPER_SNAKE_CASE        | `MODELS`, `DATASETS`                 |

### Docstrings

Google-style with `Args:`, `Returns:`, optional `Example:`.
Document tensor shapes in brackets: `[B, C, hidden_dim]`.

```python
def forward(self, captions: Sequence[str]) -> dict:
    """Forward pass with independent class processing.

    Args:
        captions (Sequence[str]): List of class names.

    Returns:
        dict: Dictionary containing:
            - eot_embeddings (Tensor): [num_classes, hidden_dim]
            - num_classes (int): Number of classes
    """
```

### Error Handling

- **`assert`** for invariants and pre-conditions (very common in this codebase).
- **`raise ValueError`/`TypeError`** for invalid arguments with f-string messages.
- **`warnings.warn()`** for non-fatal issues and user guidance.
- **`raise RuntimeError`** for missing optional dependencies.
- **`raise NotImplementedError`** for unimplemented code paths.

### Logging

Use MMEngine logging, not Python's `logging` module directly:
```python
from mmengine.logging import MMLogger
logger = MMLogger.get_current_instance()
logger.info(...)
```

### Registry Pattern

All models/components must be registered to be usable from configs:

```python
from mmdet.registry import MODELS

@MODELS.register_module()
class MyNewDetector(BaseDetector):
    ...
```

Then add to the relevant `__init__.py` and `__all__`.

### Config System

- Configs use Python files with `_base_` inheritance.
- Use `_delete_=True` to fully replace an inherited dict (e.g., swapping
  language_model from BERT to CLIP).
- Use `dict()` constructor style (not `{}` literals) in config files.
- Config naming: `{backbone}_{text-encoder}_{mode}_{schedule}_{dataset}{variant}.py`
  e.g., `swin-t_clip-large_scratch_30e_obj365FreezeCLIP.py`

### String Formatting

Use f-strings exclusively in new code. Prefer `dict()` constructor in
config-style code.

## Key Architecture Notes

- **GroundingDINO** (`grounding_dino.py`): Base open-set detector using BERT
  token-level text features fused with visual features via cross-attention.
- **GroundingDINOIndependent** (`grounding_dino_independent.py`): Custom variant
  using sentence-level CLIP features instead of token-level BERT. Each class
  processed independently. Skips text self-attention.
- **CLIPTextModelIndependent** (`clip_text_independent.py`): Extracts per-class
  EOT embeddings from CLIP. Supports `freeze=True` for frozen CLIP weights.
- **MoE variants** (`grounding_dino_moe.py`): Mixture-of-Experts FFN variants.
- Registries defined in `mmdet/registry.py` (17 registries, children of
  MMEngine root registries).

## Dependencies

- Python 3.8, PyTorch 2.4.1, CUDA 12.4
- mmcv 2.0.0-2.2.0, mmengine 0.7.1-1.0.0
- transformers (for CLIP/BERT), nltk, fairscale

