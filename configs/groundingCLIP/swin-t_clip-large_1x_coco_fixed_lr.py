# GroundingCLIP CLIP-large Fixed LR Configuration for Single V100-32GB
# ===========================================================================
# This config fixes the auto_scale_lr issue found in the optimized version.
#
# Key Changes from swin-t_clip-large_1x_coco_optimized.py:
# - ❌ Disabled auto_scale_lr (was causing LR to be 6.4x too small)
# - ✅ Use original LR = 0.0001 (instead of auto-scaled 1.5625e-05)
# - ✅ Backbone LR = 0.00001 (instead of 1.5625e-06)
#
# Expected Improvements:
# - enc_loss_bbox: should decrease instead of increasing
# - enc_loss_iou: should decrease instead of increasing
# - loss_bbox & loss_iou: faster convergence
# ===========================================================================

_base_ = './swin-t_clip-large_1x_coco.py'

# ============================================================================
# TRAINING OPTIMIZATION
# ============================================================================

# Conservative batch size for CLIP-large (uses ~40% more memory than CLIP-base)
train_dataloader = dict(
    batch_size=5,  # Conservative start (can try 6 if no OOM)
    num_workers=4,  # Keep workers for fast data loading
    persistent_workers=True,  # Keep workers alive
    pin_memory=True,  # Faster GPU transfer
    prefetch_factor=2,  # Prefetch batches
)

# ============================================================================
# MEMORY OPTIMIZATION (CRITICAL for CLIP-large)
# ============================================================================

model = dict(
    # Gradient checkpointing REQUIRED for CLIP-large
    language_model=dict(
        use_checkpoint=True,  # Already enabled in base config
    ),

    # Swin backbone checkpointing (already enabled)
    backbone=dict(
        with_cp=True,  # Gradient checkpointing
    ),
)

# Optional: Gradient accumulation for larger effective batch
# Uncomment to simulate batch_size=10 (5 batch × 2 accumulation)
# This gives better convergence without OOM
# optim_wrapper = dict(
#     accumulative_counts=2,  # Effective batch = 5 × 2 = 10
# )

# ============================================================================
# LEARNING RATE - FIXED (NOT AUTO-SCALED)
# ============================================================================

# ❌ DISABLE auto_scale_lr for single GPU training
# Auto-scale LR is designed for multi-GPU distributed training.
# With single GPU and small batch_size=5, it reduces LR too much:
#   - Auto-scaled: lr = 0.0001 × (5/32) = 1.5625e-05 ❌ TOO SMALL
#   - Fixed:       lr = 0.0001 ✅ CORRECT
auto_scale_lr = dict(enable=False)

# With auto_scale disabled, the base config's LR settings are used:
#   - Main LR: 0.0001 (from base config)
#   - Backbone LR: 0.0001 × 0.1 = 0.00001 (from paramwise_cfg)
#
# This is 6.4x higher than auto-scaled version, which should fix:
#   1. enc_loss_bbox and enc_loss_iou now will decrease
#   2. Faster bbox regression convergence
#   3. Better text-vision fusion learning

# ============================================================================
# WEIGHTS & BIASES LOGGING UPDATE
# ============================================================================

vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip',
            name='swin-t_clip-large_bs5_fixed_lr_coco',
            config=dict(
                architecture='GroundingCLIP',
                backbone='swin-tiny',
                language_model='clip-large-patch14',
                text_encoder_dim=768,
                text_model_params='428M',
                processing='sentence-level-independent',
                dataset='coco',
                num_classes=80,
                batch_size=5,
                num_gpus=1,
                effective_batch_size=5,
                learning_rate=0.0001,
                backbone_lr=0.00001,
                # auto_scale_lr=False,   <--- 請刪除或註解掉這一行
                max_epochs=12,
                gpu_type='V100-32GB',
                gradient_checkpointing=True,
                prompt_template='a photo of a {}',
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# ============================================================================
# PERFORMANCE EXPECTATIONS (with Fixed LR)
# ============================================================================
# Expected improvements over auto-scaled version:
#
# Loss Improvements:
#   enc_loss_bbox: FROM increasing 11.94% → TO decreasing 20-30%
#   enc_loss_iou:  FROM increasing 6.10%  → TO decreasing 15-25%
#   loss_bbox:     FROM decreasing 9.92%  → TO decreasing 25-35%
#   loss_iou:      FROM decreasing 7.27%  → TO decreasing 20-30%
#
# Training Metrics:
#   - VRAM usage: ~26-30GB (80-95% utilization) - same as before
#   - Training speed: ~2.2s/iter - same as before
#   - Final mAP: Expected +2-5% improvement over auto-scaled version
#
# Gradient norm should be reasonable (50-150), not too high (>500)

# ============================================================================
# TROUBLESHOOTING
# ============================================================================
#
# If you see very high grad_norm (>500):
#   - The fixed LR might be too high for your data
#   - Try reducing: optim_wrapper = dict(optimizer=dict(lr=0.00005))
#
# If enc_loss still doesn't decrease after 1000 iterations:
#   - Check if checkpoint loading is correct
#   - Consider using gradient accumulation for larger effective batch
#
# If OOM occurs:
#   1. Reduce batch_size to 4
#   2. Reduce num_workers to 2
#   3. Check nothing else is using GPU memory (nvidia-smi)

# ============================================================================
# RECOMMENDED TRAINING COMMAND
# ============================================================================
#
# python tools/train.py \
#     configs/groundingCLIP/swin-t_clip-large_1x_coco_fixed_lr.py \
#     --work-dir work_dirs/groundingclip_large_fixed_lr
#
# Monitor these metrics in first 500 iterations:
#   ✅ enc_loss_bbox should DECREASE (not increase)
#   ✅ enc_loss_iou should DECREASE (not increase)
#   ✅ grad_norm should be 50-150 (not >500 or <10)
#   ✅ loss should decrease from ~20 → ~10 in first 500 iters
