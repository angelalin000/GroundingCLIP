"""⚠️ DEPRECATED - This config has token truncation issues!

This config suffers from CLIP's 77 token limit problem:
- COCO's 80 classes require 177 tokens → truncated to 77
- Loses 56% of class information (classes 40-80)
- Results in catastrophic loss explosions and poor performance (mAP ~22.8%)

**Use the ODVG version instead:**
configs/mm_grounding_dino/coco/grounding_dino_swin-t_clip-large_scratch_16xb2_1x_coco_odvg.py

The ODVG version uses RandomSamplingNegPos to solve the token limit problem
by dynamically sampling classes per image.
"""

# Inherit from CLIP-large config
_base_ = './grounding_dino_swin-t_clip-large_finetune_16xb2_1x_coco.py'

# Remove pretrained GroundingDINO checkpoint - train from scratch
load_from = None

# Add ImageNet pretrained Swin-T backbone
pretrained = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth'

model = dict(
    backbone=dict(
        convert_weights=True,  # Required for loading ImageNet pretrained weights
        init_cfg=dict(type='Pretrained', checkpoint=pretrained)
    )
)

# Training settings for scratch training (encoder/decoder random initialization)
# Extend training epochs since encoder/decoder train from scratch
max_epochs = 24  # 2x longer than fine-tuning (vs 12 epochs)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=1000  # Warmup for 1000 iterations
    ),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[16, 22],  # Decay at epoch 16 and 22
        gamma=0.1)
]

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=1)

# Optimizer settings inherited from base config:
# - optimizer = AdamW, lr=0.0001
# - backbone lr_mult = 0.1 (適合預訓練 backbone)
# - CLIP-large text encoder auto-downloads from HuggingFace

# Weights & Biases (wandb) logging configuration
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='grounding-dino-clip',
            name='swin-t_clip-large_scratch_24ep_coco',
            config=dict(
                epochs=max_epochs,
                backbone='swin-tiny',
                language_model='clip-large',
                pretrained_backbone=True,
                pretrained_grounding_dino=False,
                dataset='coco',
                batch_size=32,  # 16 GPUs × 2 samples
                learning_rate=0.0001,
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# Component initialization summary:
# ✅ Swin-T backbone: ImageNet pretrained (from URL above)
# ✅ CLIP-large text encoder: HuggingFace pretrained (openai/clip-vit-large-patch14)
# ❌ ChannelMapper neck: Random initialization
# ❌ GroundingDINO encoder: Random initialization
# ❌ GroundingDINO decoder: Random initialization
# ❌ Detection head: Random initialization
