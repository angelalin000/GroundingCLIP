# GroundingCLIP CLIP-large Optimized Configuration for Single V100-32GB
# ===========================================================================
# Optimizations for CLIP-large (higher memory requirements):
# - Conservative batch_size: 4-6 (vs 8 for CLIP-base)
# - Gradient checkpointing: ENABLED (required for CLIP-large)
# - Memory-efficient dataloader settings
# - Optional gradient accumulation for larger effective batch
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
# LEARNING RATE SCALING
# ============================================================================

# Auto-scale LR based on actual batch size
# With batch_size=5: lr = 0.0001 × (5 / 32) = 0.00015625
auto_scale_lr = dict(
    enable=True,
    base_batch_size=32  # Original: 16 GPUs × 2 samples
)

# ============================================================================
# WEIGHTS & BIASES LOGGING UPDATE
# ============================================================================

# vis_backends = [
#     dict(type='LocalVisBackend'),
#     dict(
#         type='WandbVisBackend',
#         init_kwargs=dict(
#             project='groundingclip',
#             name='swin-t_clip-large_bs5_1gpu_coco',
#             config=dict(
#                 architecture='GroundingCLIP',
#                 backbone='swin-tiny',
#                 language_model='clip-large-patch14',
#                 text_encoder_dim=768,
#                 text_model_params='428M',
#                 processing='sentence-level-independent',
#                 dataset='coco',
#                 num_classes=80,
#                 batch_size=5,
#                 num_gpus=1,
#                 effective_batch_size=5,  # Or 10 with gradient accumulation
#                 learning_rate='auto',
#                 max_epochs=12,
#                 gpu_type='V100-32GB',
#                 gradient_checkpointing=True,
#                 prompt_template='a photo of a {}',
#             )
#         )
#     )
# ]

# visualizer = dict(
#     type='DetLocalVisualizer',
#     vis_backends=vis_backends,
#     name='visualizer')

# ============================================================================
# ADDITIONAL OPTIMIZATIONS
# ============================================================================

# Mixed precision training (NOT RECOMMENDED for GroundingCLIP)
# ⚠️ WARNING: AMP causes GIoU Loss numerical instability (loss_iou: -inf)
#
# Issues with --amp:
# - GIoU Loss overflows in float16 (bboxes scaled to pixel coordinates)
# - Gradients become NaN
# - Training slower due to frequent loss scaling
# - Memory savings minimal (<10% for GroundingDINO)
#
# Recommendation: Train WITHOUT --amp flag
#   python tools/train.py <config>  # No --amp!
#
# Note: AMP works well for pure CNN models but not for DETR-like detectors

# ============================================================================
# PERFORMANCE EXPECTATIONS
# ============================================================================
# With batch_size=5:
# - Expected VRAM usage: ~26-30GB (80-95% utilization)
# - Training speed: Similar to CLIP-base with batch_size=8
# - Quality: +2-3% mAP improvement over CLIP-base
#
# With batch_size=5 + AMP:
# - Expected VRAM usage: ~18-22GB (60-70% utilization)
# - Training speed: ~15-20% faster than without AMP
#
# If OOM occurs:
# 1. Reduce batch_size to 4
# 2. Enable AMP (--amp flag)
# 3. Use gradient accumulation instead of larger batch
# 4. Reduce num_workers to 2 (saves CPU RAM)

# ============================================================================
# BATCH SIZE RECOMMENDATIONS
# ============================================================================
# GPU Memory          | Recommended batch_size | With AMP  | Notes
# --------------------|------------------------|-----------|------------------
# V100-32GB (you)     | 5-6                    | 8-10      | With checkpointing
# V100-16GB           | 2-3                    | 4-5       | With checkpointing
# A100-40GB           | 8-10                   | 12-16     | With checkpointing
# A100-80GB           | 16-20                  | 24-32     | With checkpointing
# RTX 3090-24GB       | 3-4                    | 6-8       | With checkpointing
