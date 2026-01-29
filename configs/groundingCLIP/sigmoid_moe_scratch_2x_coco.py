# GroundingCLIP with Sigmoid Gating MoE Configuration for COCO Dataset
# ===========================================================================
# This configuration uses Sigmoid Gating MoE to replace standard FFN
# in the decoder layers for improved multi-class detection.
#
# Key Features:
# - Sigmoid gating instead of Softmax (allows multiple experts)
# - 8 experts with 1024 channels each (8192 total) - scaled for 80 classes
# - Gate warmup: 8 epochs dense → sparse transition (cosine schedule)
# - Top-2 inference for consistent latency
# - Auxiliary losses: sparsity + balance (low weight to avoid collapse)
#
# Components:
# - CLIP-large text encoder (768-dim, frozen)
# - Swin-Tiny backbone (ImageNet pretrained)
# - GroundingDinoTransformerDecoder_MoE with SigmoidMoEFFN
#
# Scaling from Cat → COCO:
# - num_experts: 4 → 8 (more experts for 80-class diversity)
# - feedforward_channels: 4096 → 8192 (2x expansion)
# - gate_warmup_epochs: 12 → 8 (1/3 of 24 epochs, same ratio)
# - Training: 55 → 24 epochs (standard 2x schedule)
#
# Based on validated Cat MoE v2 configuration (+6.7% mAP improvement)
# ===========================================================================

_base_ = './swin-t_clip-large_scratch_1x_coco.py'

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
            # Sigmoid Gating MoE FFN (scaled for COCO 80 classes)
            ffn_cfg=dict(
                type='SigmoidMoEFFN',
                embed_dims=256,
                feedforward_channels=8192,  # 8192 / 8 = 1024 per expert
                num_experts=8,              # 8 experts for 80-class diversity
                threshold=0.5,              # Keep 0.5 for train-inference consistency
                gate_warmup_epochs=8,       # 1/3 of 24 epochs (cosine schedule)
                sparsity_loss_weight=0.01,  # Keep low to avoid Router collapse
                balance_loss_weight=0.01,   # Keep low to avoid Router collapse
                topk_inference=2,           # Top-2 for consistent latency
                ffn_drop=0.0,
            ),
        ),
        post_norm_cfg=None,
    ),
)

# Add MoE epoch hook for warmup scheduling
custom_hooks = [dict(type='SetEpochInfoHook_MoE')]

# Training schedule - 2x schedule (24 epochs)
max_epochs = 24
train_cfg = dict(max_epochs=max_epochs, val_interval=1)

# Learning rate schedule
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=30),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[20],  # Decay at 83% of training
        gamma=0.1)
]

# Batch size configuration (RTX 4090 optimized)
# MoE 8×1024 uses more memory than baseline, but batch_size=4 should fit
train_dataloader = dict(
    batch_size=4,  # Same as baseline, may need --amp flag
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
)

# Weights & Biases logging configuration
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip',
            name='swin-t_clip-large_moe_scratch_2x_coco',
            config=dict(
                architecture='GroundingCLIP-MoE',
                backbone='swin-tiny',
                language_model='clip-large-patch14',
                text_encoder_dim=768,
                processing='sentence-level-independent',
                pretrained_backbone=True,
                pretrained_grounding_dino=False,
                training_mode='moe-scratch',
                dataset='coco',
                num_classes=80,
                # MoE specific
                num_experts=8,
                expert_channels=1024,
                total_ffn_channels=8192,
                topk_inference=2,
                gate_warmup_epochs=8,
                threshold=0.5,
                # Training
                batch_size=4,
                max_epochs=24,
                lr_decay_milestones=[20],
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# ===========================================================================
# Expected Training Behavior (2x schedule with 8-epoch warmup):
# ===========================================================================
# Epoch 0-7 (Warmup with Cosine Schedule):
#   - gate_override follows cosine decay: 1.0 → 0.0
#   - Epoch 0: 100% dense (all 8 experts active)
#   - Epoch 4: ~75% dense (gradual transition)
#   - Epoch 7: ~7% dense (almost sparse)
#   - loss_moe_sparsity = 0, loss_moe_balance = 0 (no aux loss)
#   - Router learns meaningful expert specialization for 80 classes
#
# Epoch 8-23 (Full Sparse Mode):
#   - Sigmoid gating active (threshold = 0.5)
#   - loss_moe_sparsity > 0, loss_moe_balance > 0
#   - Experts specialize for different object categories
#
# Monitoring Metrics:
#   - loss_moe_sparsity: 0.01-0.02 is healthy (weighted by 0.01)
#   - loss_moe_balance: <0.001 is healthy (weighted by 0.01)
#   - mAP variance: should be < ±0.5 between epochs (COCO scale)
#
# Memory Notes:
#   - If OOM with batch_size=4, try batch_size=3 or add --amp flag
#   - Estimated VRAM: ~22-23GB with batch_size=4
# ===========================================================================

# Recommended training command:
# python tools/train.py configs/groundingCLIP/sigmoid_moe_scratch_2x_coco.py \
#     --work-dir work_dirs/sigmoid_moe_coco \
#     --amp  # Enable AMP to reduce memory usage
