# GroundingCLIP with Sigmoid Gating MoE Configuration for Objects365 Dataset
# ===========================================================================
# This configuration uses Sigmoid Gating MoE to replace standard FFN
# in the decoder layers for improved multi-class detection.
#
# Key Features:
# - Sigmoid gating instead of Softmax (allows multiple experts)
# - 16 experts with 1024 channels each (16384 total) - scaled for 365 classes
# - Gate warmup: 10 epochs dense → sparse transition (cosine schedule)
# - Top-2 inference for consistent latency
# - Auxiliary losses: sparsity + balance (low weight to avoid collapse)
#
# Components:
# - CLIP-large text encoder (768-dim, frozen)
# - Swin-Tiny backbone (ImageNet pretrained)
# - GroundingDinoTransformerDecoder_MoE with SigmoidMoEFFN
#
# Scaling from COCO (80 classes) → Objects365 (365 classes):
# - num_experts: 8 → 16 (more experts for 365-class diversity)
# - feedforward_channels: 8192 → 16384 (2x expansion for more capacity)
# - gate_warmup_epochs: 8 → 10 (longer warmup for more classes)
# - Training: 24 → 30 epochs (longer for larger dataset)
# - Milestone: 20 → 25 (83% of training)
#
# Based on validated COCO MoE configuration
# ===========================================================================

_base_ = './swin-t_clip-large_scratch_1x_coco.py'

# Dataset configuration for Objects365 v1
dataset_type = 'Objects365V1Dataset'
data_root = 'data/objects365v1/'
backend_args = None

# Use MoE detector with MoE decoder
model = dict(
    type='GroundingDINOIndependent_MoE',
    # Decoder with SigmoidMoEFFN in each layer
    decoder=dict(
        num_layers=6,
        return_intermediate=True,
        layer_cfg=dict(
            # Query self attention layer
            self_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
            # Cross attention layer query to text
            cross_attn_text_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
            # Cross attention layer query to image
            cross_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
            # Sigmoid Gating MoE FFN (scaled for Objects365 365 classes)
            ffn_cfg=dict(
                type='SigmoidMoEFFN',
                embed_dims=256,
                feedforward_channels=16384,  # 16384 / 16 = 1024 per expert
                num_experts=16,              # 16 experts for 365-class diversity
                threshold=0.5,               # Keep 0.5 for train-inference consistency
                gate_warmup_epochs=10,       # Longer warmup for more classes
                sparsity_loss_weight=0.01,   # Keep low to avoid Router collapse
                balance_loss_weight=0.01,    # Keep low to avoid Router collapse
                topk_inference=2,            # Top-2 for consistent latency
                ffn_drop=0.0,
            ),
        ),
        post_norm_cfg=None,
    ),
)

# Add MoE epoch hook for warmup scheduling
custom_hooks = [dict(type='SetEpochInfoHook_MoE')]

# Training schedule - 30 epochs for Objects365
max_epochs = 30
train_cfg = dict(max_epochs=max_epochs, val_interval=1)

# Learning rate schedule
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=1000),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[25],  # Decay at 83% of training
        gamma=0.1)
]

# Stronger data augmentation for Objects365
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(400, 1333), (500, 1333), (600, 1333)],
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ]
        ]),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities'))
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities'))
]

# Train dataloader for Objects365
train_dataloader = dict(
    _delete_=True,
    batch_size=4,  # Optimized for RTX 4090
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/objects365_train.json',
        data_prefix=dict(img='train/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        return_classes=True,  # Required for GroundingCLIP text prompts
        backend_args=backend_args))

# Validation dataloader
val_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/objects365_val.json',
        data_prefix=dict(img='val/'),
        test_mode=True,
        pipeline=test_pipeline,
        return_classes=True,
        backend_args=backend_args))

test_dataloader = val_dataloader

# Evaluator
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/objects365_val.json',
    sort_categories=True,  # Required for Objects365v1
    metric='bbox',
    format_only=False,
    backend_args=backend_args)
test_evaluator = val_evaluator

# Weights & Biases logging configuration
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip',
            name='swin-t_clip-large_moe_scratch_30ep_obj365v1',
            config=dict(
                architecture='GroundingCLIP-MoE',
                backbone='swin-tiny',
                language_model='clip-large-patch14',
                text_encoder_dim=768,
                processing='sentence-level-independent',
                pretrained_backbone=True,
                pretrained_grounding_dino=False,
                training_mode='moe-scratch',
                dataset='objects365v1',
                num_classes=365,
                # MoE specific
                num_experts=16,
                expert_channels=1024,
                total_ffn_channels=16384,
                topk_inference=2,
                gate_warmup_epochs=10,
                threshold=0.5,
                # Training
                batch_size=4,
                max_epochs=30,
                lr_decay_milestones=[25],
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# ===========================================================================
# Expected Training Behavior (30 epochs with 10-epoch warmup):
# ===========================================================================
# Epoch 0-9 (Warmup with Cosine Schedule):
#   - gate_override follows cosine decay: 1.0 → 0.0
#   - Epoch 0: 100% dense (all 16 experts active)
#   - Epoch 5: ~75% dense (gradual transition)
#   - Epoch 9: ~7% dense (almost sparse)
#   - loss_moe_sparsity = 0, loss_moe_balance = 0 (no aux loss)
#   - Router learns meaningful expert specialization for 365 classes
#
# Epoch 10-29 (Full Sparse Mode):
#   - Sigmoid gating active (threshold = 0.5)
#   - loss_moe_sparsity > 0, loss_moe_balance > 0
#   - Experts specialize for different object categories
#
# Monitoring Metrics:
#   - loss_moe_sparsity: 0.01-0.02 is healthy (weighted by 0.01)
#   - loss_moe_balance: <0.001 is healthy (weighted by 0.01)
#
# Memory Notes:
#   - 16 experts x 1024 channels = higher memory than COCO config
#   - If OOM with batch_size=4, try batch_size=2 or add --amp flag
#   - Estimated VRAM: ~23-24GB with batch_size=4 + AMP
# ===========================================================================

# Recommended training command:
# python tools/train.py configs/groundingCLIP/sigmoid_moe_scratch_2x_obj365.py \
#     --work-dir work_dirs/sigmoid_moe_obj365 \
#     --amp  # Enable AMP to reduce memory usage
