_base_ = './grounding_dino_swin-t_finetune_16xb2_1x_coco.py'

# Auto-apply GroundingDINO encoder patch for CLIP + PyTorch 2.x compatibility
# This import will automatically fix the attention mask shape issue
custom_imports = dict(
    imports=['mmdet.models.layers.transformer.grounding_dino_layers_fix'],
    allow_failed_imports=False)

# ============================================================================
# Independent Class Processing Configuration
# ============================================================================
# This config uses GroundingDINOIndependent detector with:
# - Independent class processing: Each class processed separately through CLIP
# - EOT (end-of-text) extraction: Sentence-level embeddings [C, D]
# - Sentence-level fusion: Direct class scores [B, Q, C]
#
# Key advantages:
# - Solves token length limitation (supports 1000+ classes)
# - 3x faster fusion (C=80 vs L=256 for COCO)
# - No SOT pollution between classes
# - No background misleading (pure sentence semantics)
# ============================================================================

lang_model_name = 'openai/clip-vit-base-patch32'

model = dict(
    type='GroundingDINOIndependent',  # Use independent processing detector
    language_model=dict(
        _delete_=True,  # Delete all inherited BERT parameters
        type='CLIPTextModelIndependent',  # Use independent CLIP model
        name=lang_model_name,
        max_tokens=77,  # CLIP has fixed max of 77 tokens
        pad_to_max=False,  # No need to pad (each class processed independently)
        prompt_template='a photo of a {}',  # Recommended for CLIP
        num_layers_of_embedded=1,
        use_checkpoint=False,
    ),
    bbox_head=dict(
    type='GroundingDINOHeadIndependent',
    contrastive_cfg=dict(
        _delete_=True,  # ← 添加這行！刪除所有繼承的參數
        log_scale='auto',
        bias=True,
        # No max_text_len needed! Dynamic based on num_classes
    ),
))

# Note: CLIP-base uses 512-dim embeddings vs BERT-base's 768-dim
# The text_feat_map projection layer will automatically adjust via
# language_model.language_backbone.body.language_dim (512 → 256)
#
# Performance expectations:
# - Encoder fusion: ~3x faster (80 classes vs 256 tokens)
# - End-to-end: ~20% faster inference
# - Memory: ~3.2x less text memory (80 vs 256)
# - Quality: Comparable or better (pure sentence semantics)
