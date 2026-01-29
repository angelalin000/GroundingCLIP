# GroundingDINO with Sigmoid Gating MoE Configuration for Cat Dataset
# ===========================================================================
# This configuration uses Sigmoid Gating MoE to replace standard FFN
# in the decoder layers for improved polysemy handling.
#
# Key Features:
# - Sigmoid gating instead of Softmax (allows multiple experts)
# - 4 experts with 512 channels each (2048 total)
# - Gate warmup: 6 epochs dense → sparse transition
# - Top-2 inference for consistent latency
# - Auxiliary losses: sparsity + balance
#
# Components:
# - BERT text encoder (frozen)
# - Swin-Tiny backbone (ImageNet pretrained)
# - GroundingDinoTransformerDecoder_MoE with SigmoidMoEFFN
# ===========================================================================

_base_ = './grounding_dino_swin-t_scratch_8xb2_1x_cat.py'

# Use MoE detector with MoE decoder
model = dict(
    type='GroundingDINO_MoE',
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
            # Sigmoid Gating MoE FFN
            ffn_cfg=dict(
                type='SigmoidMoEFFN',
                embed_dims=256,
                feedforward_channels=2048,  # Total capacity: 512 × 4 experts
                num_experts=4,
                threshold=0.5,
                gate_warmup_epochs=6,  # Dense → sparse transition
                sparsity_loss_weight=0.01,
                balance_loss_weight=0.01,
                topk_inference=2,  # Top-2 for consistent latency
                ffn_drop=0.0,
            ),
        ),
        post_norm_cfg=None,
    ),
)

# Add MoE epoch hook for warmup scheduling
custom_hooks = [dict(type='SetEpochInfoHook_MoE')]

# Training schedule - slightly longer for MoE to learn expert specialization
max_epoch = 30  # Increased from 20 to allow more learning after warmup
train_cfg = dict(max_epochs=max_epoch, val_interval=1)

# Learning rate schedule
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=30),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epoch,
        by_epoch=True,
        milestones=[20, 26],  # Decay points
        gamma=0.1)
]

# ===========================================================================
# Expected Training Behavior:
# ===========================================================================
# Epoch 0-5 (Warmup):
#   - All experts active (gate_override = 1.0)
#   - loss_moe_sparsity = 0, loss_moe_balance = 0
#   - Model learns basic representations
#
# Epoch 6+ (Sparse):
#   - Sigmoid gating active (threshold = 0.5)
#   - loss_moe_sparsity > 0, loss_moe_balance > 0
#   - Experts specialize for different inputs
#
# Monitoring Metrics:
#   - loss_moe_sparsity: 0.5-2.0 is healthy (0 = all closed, >4 = all open)
#   - loss_moe_balance: <0.1 is healthy (>0.5 = uneven expert usage)
# ===========================================================================
