_base_ = './grounding_dino_swin-t_finetune_16xb2_1x_coco.py'

# Auto-apply GroundingDINO encoder patch for CLIP + PyTorch 2.x compatibility
# This import will automatically fix the attention mask shape issue
custom_imports = dict(
    imports=['mmdet.models.layers.transformer.grounding_dino_layers_fix'],
    allow_failed_imports=False
)

# Replace BERT with CLIP text encoder (base model)
lang_model_name = 'openai/clip-vit-base-patch32'

model = dict(
    language_model=dict(
        _delete_=True,  # Delete all inherited BERT parameters
        type='CLIPTextModel',
        name=lang_model_name,
        max_tokens=77,  # CLIP has fixed max of 77 tokens
        pad_to_max=False,
        prompt_template=None,  # No prompt template by default
        num_layers_of_embedded=1,
        use_checkpoint=False,
    ))

# Note: CLIP-base uses 512-dim embeddings vs BERT-base's 768-dim
# The text_feat_map projection layer will automatically adjust via
# language_model.language_backbone.body.language_dim
