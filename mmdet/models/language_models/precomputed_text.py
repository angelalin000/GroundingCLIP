# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from mmengine.model import BaseModel
from torch import nn

from mmdet.registry import MODELS


@MODELS.register_module()
class PrecomputedTextModel(BaseModel):
    """Language model that returns precomputed class embeddings.

    This bypasses text input entirely and returns fixed embeddings loaded
    from a .npy file. Intended for OVOD-style inference where you want to
    replace text prompts with precomputed CLIP embeddings.

    Args:
        embedding_path (str): Path to .npy file with shape [C, D].
        l2_normalize (bool): Whether to L2-normalize embeddings.
            Defaults to True.
        dtype (str): Torch dtype for embeddings. Defaults to 'float32'.
    """

    def __init__(self,
                 embedding_path: str,
                 l2_normalize: bool = True,
                 dtype: str = 'float32',
                 **kwargs) -> None:
        super().__init__(**kwargs)

        embeddings_np = np.load(embedding_path)
        embeddings = torch.from_numpy(embeddings_np)

        torch_dtype = getattr(torch, dtype)
        embeddings = embeddings.to(dtype=torch_dtype)

        if embeddings.dim() != 2:
            raise ValueError(
                f'Expected embeddings with shape [C, D], got {tuple(embeddings.shape)}')

        if l2_normalize:
            embeddings = F.normalize(embeddings, p=2, dim=-1)

        # Register as buffer so it moves with .to(device)
        self.register_buffer('embeddings', embeddings, persistent=False)
        self.language_dim = int(embeddings.shape[1])

        # Provide a minimal language_backbone.body.language_dim for compatibility
        class _LangBody(nn.Module):
            def __init__(self, language_dim: int):
                super().__init__()
                self.language_dim = language_dim

        class _LangBackbone(nn.Module):
            def __init__(self, language_dim: int):
                super().__init__()
                self.body = _LangBody(language_dim)

        self.language_backbone = _LangBackbone(self.language_dim)

    def forward(self, captions: Optional[Sequence[str]] = None) -> dict:
        """Return precomputed embeddings and masks.

        Args:
            captions: Ignored. Kept for interface compatibility.

        Returns:
            dict with keys:
              - embedded: [C, D]
              - eot_embeddings: [C, D]
              - masks: [C] bool
              - text_token_mask: [C] bool
              - num_classes: int
        """
        embeddings = self.embeddings
        num_classes = embeddings.shape[0]
        masks = torch.ones(num_classes, dtype=torch.bool, device=embeddings.device)

        return {
            'embedded': embeddings,
            'eot_embeddings': embeddings,
            'masks': masks,
            'text_token_mask': masks,
            'num_classes': num_classes,
        }
