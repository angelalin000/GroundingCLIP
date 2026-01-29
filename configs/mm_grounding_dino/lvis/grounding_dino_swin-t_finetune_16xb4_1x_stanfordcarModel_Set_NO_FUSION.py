"""
GroundingDINO Configuration WITHOUT Vision-Language Fusion
==========================================================

This configuration is for ablation study to test the impact of removing
vision-language cross-modal attention (fusion layers) in the encoder.

Key Modifications:
- Uses GroundingDinoTransformerEncoder_NoFusion instead of original encoder
- use_fusion=False: Disables all fusion layers in encoder
- Vision and language features are processed independently without cross-attention

Expected Impact:
- Faster training (~15-20% speedup)
- Lower memory usage
- Performance may decrease (especially for complex semantic categories)

Base Configuration:
- Inherits from grounding_dino_swin-t_finetune_16xb4_1x_stanfordcarModel_Set_50e_neg40.py
- Stanford Car Model dataset (189 classes)
- Training: 20 epochs with negative sampling (40 negatives)
"""

_base_ = './grounding_dino_swin-t_finetune_16xb4_1x_stanfordcarModel_Set_50e_neg40.py'

# ============================================================================
# Model Configuration: Use NoFusion Detector and Encoder
# ============================================================================
model = dict(
    type='GroundingDINO_NoFusion',  # Use modified detector class
    encoder=dict(
        use_fusion=False,  # Explicitly disable vision-language fusion
        # Other parameters (num_layers, layer_cfg, text_layer_cfg, fusion_layer_cfg)
        # are inherited from base config
    ),
    language_model=dict(
        type='BertModel',
        name='/home/david/mmdetection/checkpoints/distilled_bert_huggingface',
        max_tokens=256,
        pad_to_max=False,
        use_sub_sentence_represent=True,
        special_tokens_list=['[CLS]', '[SEP]', '.', '?'],
        add_pooling_layer=False,
    ),
    # Decoder remains unchanged - still uses text cross-attention at query level
)

# ============================================================================
# Training Configuration
# ============================================================================
# Custom work directory to distinguish from fusion-enabled runs
work_dir = './work_dirs/grounding_dino_stanfordcar_NO_FUSION_50e_neg40'

# Training schedule - inherited from base (50 epochs)
# max_epochs = 50

# Optimizer settings - inherited from base
# lr = 5e-6, with paramwise_cfg for backbone and language_model

# ============================================================================
# Custom Imports (if needed)
# ============================================================================
# Ensure the modified module can be imported
# MMDetection should automatically find it through registry
custom_imports = dict(
    imports=['mmdet.models.layers.transformer.grounding_dino_layers_no_fusion'],
    allow_failed_imports=False
)

# ============================================================================
# Logging and Checkpointing
# ============================================================================
# Inherited from base, but can override if needed
# default_hooks = dict(
#     checkpoint=dict(
#         interval=10,
#         max_keep_ckpts=3,
#         save_best='auto',
#         type='CheckpointHook'
#     ),
#     logger=dict(interval=50, log_metric_by_epoch=False, type='LoggerHook'),
# )

# ============================================================================
# Notes for Experiment
# ============================================================================
# 1. Compare this run with the baseline (with fusion) using same random seed
# 2. Monitor training speed (iterations/sec) - expect 15-20% improvement
# 3. Monitor memory usage - expect reduction in peak memory
# 4. Compare final mAP - expect 2-5 point decrease based on ablation studies
# 5. Analyze per-class AP to see which categories are most affected
