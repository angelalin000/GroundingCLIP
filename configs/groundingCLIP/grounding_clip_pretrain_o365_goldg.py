# GroundingCLIP Mixed Training: Objects365 + GQA/Flickr (GoldG)
# ===========================================================================
# This configuration enables mixed multi-modal training with:
# - Objects365 v1 (365 fixed classes): Uses MultiModalDataset wrapper
# - GQA (dynamic phrases): Uses MixedGroundingDataset
# - Flickr30k (dynamic phrases): Uses MixedGroundingDataset
#
# Key Features:
# - Per-image dynamic class support (YOLO-World style)
# - RandomLoadText transform for unified sampling:
#   - O365: positive + negative sampling, label remapping
#   - GQA/Flickr: all positives + padding
# - Frozen CLIP text encoder with batch processing
# - ConcatDataset for mixed training
#
# Training Flow:
# Dataset -> texts: List[List[str]] per-image class texts
#    ↓
# RandomLoadText -> texts: List[str], text_masks: List[bool]
#    ↓
# CLIPTextModelIndependent.forward_batch -> embedded: [B, C, D]
#    ↓
# GroundingDINOIndependent.loss_with_batch_texts -> per-image handling
# ===========================================================================

_base_ = './swin-t_clip-base_scratch_1x_cocoFreezeCLIP.py'

# Configuration
max_num_samples = 80  # Maximum classes per image (configurable)
backend_args = None

# Training schedule - longer for mixed dataset
max_epochs = 30
train_cfg = dict(max_epochs=max_epochs, val_interval=1)

# Learning rate schedule
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=1000),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[25],
        gamma=0.1)
]

# Model with frozen CLIP and no prompt template
# (class names are used directly without "a photo of a {}" template)
lang_model_name = 'openai/clip-vit-base-patch32'

model = dict(
    type='GroundingDINOIndependent',
    language_model=dict(
        _delete_=True,
        type='CLIPTextModelIndependent',
        name=lang_model_name,
        max_tokens=77,
        pad_to_max=False,
        prompt_template=None,  # No template for mixed training
        num_layers_of_embedded=1,
        use_checkpoint=False,
        freeze=True,  # Frozen CLIP
    )
)

# Training pipeline with RandomLoadText
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(400, 1333), (500, 1333), (600, 1333)],
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ]
        ]),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    # RandomLoadText: unified sampling for O365 and GQA/Flickr
    dict(
        type='RandomLoadText',
        max_num_samples=max_num_samples,
        padding_to_max=True,
        padding_value=""
    ),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction',
                   'texts', 'text_masks'))  # Include texts and text_masks
]

# Test pipeline (standard, no RandomLoadText needed for inference)
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities'))
]

# Objects365 dataset (wrapped with MultiModalDataset)
o365_dataset = dict(
    type='MultiModalDataset',
    class_text_path='data/objects365v1/o365v1_class_texts.json',
    dataset=dict(
        type='Objects365V1Dataset',
        data_root='data/objects365v1/',
        ann_file='objects365_train.json',
        data_prefix=dict(img='train/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        backend_args=backend_args))

# GQA dataset (uses MixedGroundingDataset)
gqa_dataset = dict(
    type='MixedGroundingDataset',
    data_root='data/gqa/',
    ann_file='annotations/final_mixed_train_no_coco.json',  # COCO-style JSON with tokens_positive
    data_prefix=dict(img='images/'),
    filter_cfg=dict(filter_empty_gt=False),
    pipeline=train_pipeline,
    backend_args=backend_args)

# Flickr30k dataset (uses MixedGroundingDataset)
flickr_dataset = dict(
    type='MixedGroundingDataset',
    data_root='data/flickr30k/',
    ann_file='annotations/final_flickr_separateGT_train.json',  # COCO-style JSON with tokens_positive
    data_prefix=dict(img='images/'),
    filter_cfg=dict(filter_empty_gt=False),
    pipeline=train_pipeline,
    backend_args=backend_args)

# Combined training dataloader with ConcatDataset
train_dataloader = dict(
    _delete_=True,
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='ConcatDataset',
        datasets=[o365_dataset, gqa_dataset, flickr_dataset]))

# Validation uses COCO for quick evaluation (can be changed to O365)
val_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root='data/coco/',
        ann_file='annotations/instances_val2017.json',
        data_prefix=dict(img='val2017/'),
        test_mode=True,
        pipeline=test_pipeline,
        return_classes=True,
        backend_args=backend_args))

test_dataloader = val_dataloader

# Evaluator
val_evaluator = dict(
    type='CocoMetric',
    ann_file='data/coco/annotations/instances_val2017.json',
    metric='bbox',
    format_only=False,
    backend_args=backend_args)
test_evaluator = val_evaluator

# Optimizer configuration
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,
        weight_decay=0.0001
    ),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.0),  # Frozen CLIP: no gradient
        }
    )
)

# Weights & Biases logging
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip',
            name='grounding_clip_pretrain_o365_goldg',
            config=dict(
                architecture='GroundingCLIP',
                backbone='swin-tiny',
                language_model='clip-base-patch32',
                text_encoder_dim=512,
                processing='per-image-batch',
                pretrained_backbone=True,
                training_mode='mixed-pretrain',
                datasets=['objects365v1', 'gqa', 'flickr30k'],
                max_num_samples=max_num_samples,
                batch_size=4,
                max_epochs=max_epochs,
                clip_frozen=True,
                prompt_template=None,
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# ===========================================================================
# Data Preparation Notes:
#
# 1. Objects365 v1 class texts file (o365v1_class_texts.json):
#    Format: ["person", "car", ..., "airplane"]  (365 classes)
#    Or dict: {"0": ["person"], "1": ["car", "automobile"], ...}
#
# 2. GQA annotation file (gqa_train.json):
#    COCO-style format with tokens_positive:
#    {
#        "images": [{"id": 1, "caption": "A red car...", ...}],
#        "annotations": [{"image_id": 1, "tokens_positive": [[2, 9]], ...}]
#    }
#
# 3. Flickr30k annotation file (flickr30k_train.json):
#    Same format as GQA with tokens_positive
#
# Training Command:
# python tools/train.py configs/groundingCLIP/grounding_clip_pretrain_o365_goldg.py \
#     --work-dir work_dirs/groundingclip_pretrain \
#     --amp
# ===========================================================================
