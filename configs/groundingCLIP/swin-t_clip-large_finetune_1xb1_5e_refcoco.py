# Copyright (c) OpenMMLab. All rights reserved.
# GroundingCLIP with CLIP-large for RefCOCO Dataset
# ===========================================================================
# This configuration trains GroundingCLIP on RefCOCO referring expression
# comprehension task.
#
# Key Design:
# - Each referring expression is treated as a single "class"
# - batch_size=1 is REQUIRED (each image has unique text prompt)
# - Uses sentence-level CLIP encoding for referring expressions
#
# Task: Referring Expression Comprehension (REC)
# - Input: Image + natural language description (e.g., "the man in red shirt")
# - Output: Bounding box of the referred object
#
# Evaluation: Acc@IoU=0.5 (not mAP)
# ===========================================================================

_base_ = './swin-t_clip-large_1x_coco.py'

# Auto-apply GroundingDINO encoder patch for CLIP + PyTorch 2.x compatibility
custom_imports = dict(
    imports=['mmdet.models.layers.transformer.grounding_dino_layers_fix'],
    allow_failed_imports=False)

data_root = 'data/coco/'

# ============================================================================
# Model Configuration
# ============================================================================
# Use CLIP-large with gradient checkpointing for memory efficiency
model = dict(
    language_model=dict(
        name='openai/clip-vit-large-patch14',
        use_checkpoint=True,
        # For RefCOCO, we don't use prompt template since input is already
        # a complete referring expression sentence
        prompt_template=None,
    ),
)

# ============================================================================
# Training Pipeline
# ============================================================================
# RefCOCO uses different augmentation strategy
# - RandomFlip prob=0.0 (following official config)
# - No RandomSamplingNegPos (not applicable for REC task)
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.0),  # Disabled for RefCOCO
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
                    scales=[(400, 4200), (500, 4200), (600, 4200)],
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
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities'))
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None, imdecode_backend='pillow'),
    dict(type='FixScaleResize', scale=(800, 1333), keep_ratio=True, backend='pillow'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                   'tokens_positive'))
]

# ============================================================================
# Training Dataset (RefCOCO)
# ============================================================================
# CRITICAL: batch_size=1 because each image has a unique referring expression
train_dataloader = dict(
    _delete_=True,
    batch_size=1,  # MUST be 1 for RefCOCO (unique text per image)
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='MDETRStyleRefCocoDataset',
        data_root=data_root,
        ann_file='mdetr_annotations/finetune_refcoco_train.json',
        data_prefix=dict(img='train2014/'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        return_classes=True,
        pipeline=train_pipeline))

# ============================================================================
# Validation Datasets (RefCOCO testA, testB)
# ============================================================================
ann_file = 'mdetr_annotations/finetune_refcoco_testA.json'
val_dataset_refcoco_testA = dict(
    type='MDETRStyleRefCocoDataset',
    data_root=data_root,
    ann_file=ann_file,
    data_prefix=dict(img='train2014/'),
    test_mode=True,
    return_classes=True,
    pipeline=test_pipeline,
    backend_args=None)
val_evaluator_refcoco_testA = dict(
    type='RefExpMetric',
    ann_file=data_root + ann_file,
    metric='bbox',
    iou_thrs=0.5,
    topk=(1, 5, 10))

ann_file = 'mdetr_annotations/finetune_refcoco_testB.json'
val_dataset_refcoco_testB = dict(
    type='MDETRStyleRefCocoDataset',
    data_root=data_root,
    ann_file=ann_file,
    data_prefix=dict(img='train2014/'),
    test_mode=True,
    return_classes=True,
    pipeline=test_pipeline,
    backend_args=None)
val_evaluator_refcoco_testB = dict(
    type='RefExpMetric',
    ann_file=data_root + ann_file,
    metric='bbox',
    iou_thrs=0.5,
    topk=(1, 5, 10))

# Combined validation
datasets = [val_dataset_refcoco_testA, val_dataset_refcoco_testB]
dataset_prefixes = ['refcoco_testA', 'refcoco_testB']
metrics = [val_evaluator_refcoco_testA, val_evaluator_refcoco_testB]

val_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='ConcatDataset', datasets=datasets))
test_dataloader = val_dataloader

val_evaluator = dict(
    _delete_=True,
    type='MultiDatasetsEvaluator',
    metrics=metrics,
    dataset_prefixes=dataset_prefixes)
test_evaluator = val_evaluator

# ============================================================================
# Optimizer Configuration
# ============================================================================
# Following official RefCOCO config
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0002, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.1),
        }))

# ============================================================================
# Learning Rate Schedule
# ============================================================================
max_epochs = 5
param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[3],
        gamma=0.1)
]
train_cfg = dict(
    _delete_=True,
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=1)

# Disable auto LR scaling (batch_size=1, fixed LR)
auto_scale_lr = dict(enable=False)

# ============================================================================
# Pretrained Weights
# ============================================================================
# Load from pretrained GroundingDINO (will adapt text encoder)
load_from = 'https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth'  # noqa

# ============================================================================
# Runtime Configuration
# ============================================================================
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='refcoco_precision@1',
        rule='greater'),
    visualization=dict(type='GroundingVisualizationHook'))

# ============================================================================
# Usage
# ============================================================================
# Training:
#   python tools/train.py configs/groundingCLIP/swin-t_clip-large_finetune_1xb1_5e_refcoco.py \
#       --work-dir work_dirs/groundingclip_refcoco
#
# Testing:
#   python tools/test.py configs/groundingCLIP/swin-t_clip-large_finetune_1xb1_5e_refcoco.py \
#       work_dirs/groundingclip_refcoco/best_*.pth
#
# Expected Results:
#   RefCOCO testA @1: ~55-65%
#   RefCOCO testB @1: ~45-55%
