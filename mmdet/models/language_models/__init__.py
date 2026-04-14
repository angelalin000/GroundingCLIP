# Copyright (c) OpenMMLab. All rights reserved.
from .bert import BertModel
from .clip_text import CLIPTextModel
from .clip_text_independent import CLIPTextModelIndependent
from .precomputed_text import PrecomputedTextModel

# __all__ = ['BertModel', 'CLIPTextModel', 'CLIPTextModelIndependent']
__all__ = [
    'BertModel',
    'CLIPTextModel',
    'CLIPTextModelIndependent',
    'PrecomputedTextModel',
]
