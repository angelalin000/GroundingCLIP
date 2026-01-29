_base_ = './grounding_dino_swin-t_finetune_16xb2_1x_coco.py'

# Auto-apply GroundingDINO encoder patch for CLIP + PyTorch 2.x compatibility
custom_imports = dict(
    imports=['mmdet.models.layers.transformer.grounding_dino_layers_fix'],
    allow_failed_imports=False
)

# Replace BERT with CLIP text encoder + prompt template for better performance
lang_model_name = 'openai/clip-vit-base-patch32'

model = dict(
    language_model=dict(
        _delete_=True,  # Delete all inherited BERT parameters
        type='CLIPTextModel',
        name=lang_model_name,
        max_tokens=77,  # CLIP has fixed max of 77 tokens
        pad_to_max=False,
        prompt_template='a photo of a {}',  # Recommended for CLIP
        num_layers_of_embedded=1,
        use_checkpoint=False,
    ))

# Prompt template improves CLIP performance by converting class names
# (e.g., "cat") into natural language descriptions (e.g., "a photo of a cat")
# which better matches CLIP's pre-training objective.
