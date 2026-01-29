_base_ = './grounding_dino_swin-t_finetune_16xb2_1x_coco.py'

# Auto-apply GroundingDINO encoder patch for CLIP + PyTorch 2.x compatibility
custom_imports = dict(
    imports=['mmdet.models.layers.transformer.grounding_dino_layers_fix'],
    allow_failed_imports=False
)

# Replace BERT with CLIP text encoder (large model for best quality)
lang_model_name = 'openai/clip-vit-large-patch14'

model = dict(
    language_model=dict(
        _delete_=True,  # Delete all inherited BERT parameters
        type='CLIPTextModel',
        name=lang_model_name,
        max_tokens=77,  # CLIP has fixed max of 77 tokens
        pad_to_max=False,
        prompt_template=None,
        num_layers_of_embedded=1,
        use_checkpoint=True,  # Enable gradient checkpointing for memory efficiency
    ))

# CLIP-large specifications:
# - Hidden size: 768-dim (same as BERT-base)
# - Parameters: ~428M (vs BERT-base's ~110M)
# - Best quality but slower inference
# - Use gradient checkpointing to reduce memory usage
