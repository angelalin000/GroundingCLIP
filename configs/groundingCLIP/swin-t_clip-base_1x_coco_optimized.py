# GroundingCLIP Optimized Configuration for Single V100-32GB
# ===========================================================================
# Optimizations:
# - Increased batch_size: 2 → 8 (4x larger, better GPU utilization)
# - Gradient accumulation support for even larger effective batch size
# - Automatic learning rate scaling
# - Optimized memory usage with gradient checkpointing option
# ===========================================================================

_base_ = './swin-t_clip-base_1x_coco.py'

# ============================================================================
# TRAINING OPTIMIZATION
# ============================================================================

# Increase batch size to utilize more VRAM
train_dataloader = dict(
    batch_size=8,  # 2 → 8 (4x increase)
    num_workers=4,  # Increase dataloader workers for faster loading
    persistent_workers=True,  # Keep workers alive between epochs
    pin_memory=True,  # Pin memory for faster GPU transfer
)

# Optional: Enable gradient accumulation for even larger effective batch size
# Uncomment to simulate 16 samples per step (8 batch × 2 accumulation)
# optim_wrapper = dict(
#     accumulative_counts=2,  # Gradient accumulation steps
# )

# ============================================================================
# MEMORY OPTIMIZATION (if OOM occurs)
# ============================================================================

# If you get OOM with batch_size=8, enable these optimizations:
# model = dict(
#     # Enable gradient checkpointing in CLIP text encoder
#     language_model=dict(use_checkpoint=True),
#
#     # Enable gradient checkpointing in Swin backbone
#     backbone=dict(with_cp=True),  # Already enabled by default
# )

# ============================================================================
# LEARNING RATE SCALING
# ============================================================================

# Auto-scale LR based on actual batch size
# Formula: lr_new = lr_base × (actual_batch_size / base_batch_size)
# With batch_size=8: lr = 0.0001 × (8 / 32) = 0.000025
auto_scale_lr = dict(
    enable=True,
    base_batch_size=32  # Original base: 16 GPUs × 2 samples
)

# Manual LR override (if you want to disable auto-scaling):
# optim_wrapper = dict(
#     optimizer=dict(lr=0.00005),  # Manually adjust for your batch size
# )

# ============================================================================
# WEIGHTS & BIASES LOGGING UPDATE
# ============================================================================

vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip',
            name='swin-t_clip-base_bs8_1gpu_coco',  # Updated name
            config=dict(
                architecture='GroundingCLIP',
                backbone='swin-tiny',
                language_model='clip-base-patch32',
                text_encoder_dim=512,
                processing='sentence-level-independent',
                dataset='coco',
                num_classes=80,
                batch_size=8,  # Updated
                num_gpus=1,  # Updated
                effective_batch_size=8,  # Can be larger with gradient accumulation
                learning_rate='auto',  # Auto-scaled
                max_epochs=12,
                gpu_type='V100-32GB',
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# ============================================================================
# ADDITIONAL OPTIMIZATIONS
# ============================================================================

# Enable mixed precision training for faster training (optional)
# Uncomment if you want to use AMP (Automatic Mixed Precision):
# optim_wrapper = dict(
#     type='AmpOptimWrapper',
#     loss_scale='dynamic',
# )

# Increase evaluation frequency to save time (optional)
# train_cfg = dict(
#     val_interval=2,  # Validate every 2 epochs instead of every epoch
# )

# ============================================================================
# PERFORMANCE EXPECTATIONS
# ============================================================================
# With batch_size=8:
# - Expected VRAM usage: ~24-28GB (75-85% utilization)
# - Training speed: ~2-3x faster than batch_size=2
# - Convergence: Similar or better (larger batch = more stable gradients)
#
# If OOM occurs:
# 1. Enable gradient checkpointing (see MEMORY OPTIMIZATION section)
# 2. Reduce batch_size to 6 or 4
# 3. Enable mixed precision training (AMP)
