# GroundingCLIP with Sigmoid Gating MoE Configuration for Cat Dataset
# ===========================================================================
# This configuration uses Sigmoid Gating MoE to replace standard FFN
# in the decoder layers for improved polysemy handling.
#
# Key Features:
# - Sigmoid gating instead of Softmax (allows multiple experts)
# - 4 experts with 1024 channels each (4096 total) - doubled for capacity
# - Gate warmup: 12 epochs dense → sparse transition (cosine schedule)
# - Top-2 inference for consistent latency
# - Auxiliary losses: sparsity + balance (low weight to avoid collapse)
#
# Components:
# - CLIP-large text encoder (768-dim, frozen)
# - Swin-Tiny backbone (ImageNet pretrained)
# - GroundingDinoTransformerDecoder_MoE with SigmoidMoEFFN
#
# v2 Changes (based on training stability analysis):
# - feedforward_channels: 2048 → 4096 (each expert: 512 → 1024)
# - gate_warmup_epochs: 6 → 12 (with cosine schedule)
# - threshold: keep 0.5 (avoid training-inference mismatch)
# - loss weights: keep 0.01 (avoid Router collapse)
# ===========================================================================

_base_ = './swin-t_clip-large_scratch_1x_cat.py'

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
            # Sigmoid Gating MoE FFN (v2: increased capacity + extended warmup)
            ffn_cfg=dict(
                type='SigmoidMoEFFN',
                embed_dims=256,
                feedforward_channels=4096,  # v2: doubled (1024 × 4 experts)
                num_experts=4,
                threshold=0.5,              # Keep 0.5 for train-inference consistency
                gate_warmup_epochs=12,      # v2: extended (with cosine schedule)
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

# Training schedule - slightly longer for MoE to learn expert specialization
max_epoch = 55  # Increased from 20 to allow more learning after warmup
train_cfg = dict(max_epochs=max_epoch, val_interval=1)

# Learning rate schedule
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=30),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epoch,
        by_epoch=True,
        milestones=[15],
        gamma=0.1)
]

# ===========================================================================
# Expected Training Behavior (v2 with extended warmup):
# ===========================================================================
# Epoch 0-11 (Extended Warmup with Cosine Schedule):
#   - gate_override follows cosine decay: 1.0 → 0.0
#   - Epoch 0: 100% dense (all experts active)
#   - Epoch 6: ~75% dense (gradual transition)
#   - Epoch 11: ~7% dense (almost sparse)
#   - loss_moe_sparsity = 0, loss_moe_balance = 0 (no aux loss)
#   - Router learns meaningful expert specialization
#
# Epoch 12+ (Full Sparse Mode):
#   - Sigmoid gating active (threshold = 0.5)
#   - loss_moe_sparsity > 0, loss_moe_balance > 0
#   - Experts specialize for different inputs
#
# Monitoring Metrics:
#   - loss_moe_sparsity: 0.01-0.02 is healthy (weighted by 0.01)
#   - loss_moe_balance: <0.001 is healthy (weighted by 0.01)
#   - mAP variance: should be < ±0.03 between epochs
# ===========================================================================
