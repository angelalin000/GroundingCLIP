_base_ = './grounding_dino_swin-t_clip-independent_finetune_16xb2_1x_coco.py'

# ============================================================================
# CLIP-Large Independent Processing Configuration
# ============================================================================
# This config uses CLIP-large (768-dim) for better text representation quality
# while maintaining all benefits of independent class processing.
#
# CLIP-large vs CLIP-base:
# - Hidden size: 768-dim (same as BERT-base) vs 512-dim
# - Parameters: ~428M vs ~63M
# - Speed: ~20% slower vs baseline
# - Quality: Best text understanding
# ============================================================================

lang_model_name = 'openai/clip-vit-large-patch14'

model = dict(
    language_model=dict(
        name=lang_model_name,  # CLIP-large
        use_checkpoint=True,  # Enable gradient checkpointing to save memory
    ))

# Note: CLIP-large uses 768-dim embeddings (same as BERT-base)
# The text_feat_map projection layer will automatically adjust via
# language_model.language_backbone.body.language_dim (768 → 256)
#
# Recommended for:
# - Best quality text understanding
# - Attribute-rich class names (e.g., "red car", "person wearing hat")
# - Fine-grained classification tasks
# - When GPU memory allows (use_checkpoint=True helps)
