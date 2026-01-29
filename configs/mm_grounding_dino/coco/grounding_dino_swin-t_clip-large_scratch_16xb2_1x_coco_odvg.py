"""GroundingDINO with CLIP-large text encoder, trained from scratch on COCO.

This config uses:
- CLIP-large text encoder (768-dim, max_tokens=77)
- RandomSamplingNegPos transform to handle token length constraints
- ODVGDataset format to support dynamic class sampling
- Swin-T backbone with ImageNet pretrained weights
- Training from scratch (no GroundingDINO pretrained weights)

Key features:
- Solves token truncation problem by sampling classes per image
- Compatible with CLIP's 77 token limit
- Uses contrastive learning with proper log_scale='auto'
"""

_base_ = ['../../_base_/default_runtime.py']

# Pretrained weights
pretrained_swin = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth'  # noqa
lang_model_name = 'openai/clip-vit-large-patch14'

# Auto-apply GroundingDINO encoder patch for CLIP + PyTorch 2.x compatibility
custom_imports = dict(
    imports=['mmdet.models.layers.transformer.grounding_dino_layers_fix'],
    allow_failed_imports=False
)

# Model configuration
model = dict(
    type='GroundingDINO',
    num_queries=900,
    with_box_refine=True,
    as_two_stage=True,
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_mask=False,
    ),
    language_model=dict(
        type='CLIPTextModel',
        name=lang_model_name,
        max_tokens=77,  # CLIP's strict maximum
        pad_to_max=False,
        prompt_template=None,  # No template for object detection
        num_layers_of_embedded=1,
        use_checkpoint=True,  # Enable gradient checkpointing
    ),
    backbone=dict(
        type='SwinTransformer',
        embed_dims=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.2,
        patch_norm=True,
        out_indices=(1, 2, 3),
        with_cp=True,
        convert_weights=True,  # Required for ImageNet pretrained weights
        frozen_stages=-1,
        init_cfg=dict(type='Pretrained', checkpoint=pretrained_swin)),
    neck=dict(
        type='ChannelMapper',
        in_channels=[192, 384, 768],
        kernel_size=1,
        out_channels=256,
        act_cfg=None,
        bias=True,
        norm_cfg=dict(type='GN', num_groups=32),
        num_outs=4),
    encoder=dict(
        num_layers=6,
        num_cp=6,
        # visual layer config
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_levels=4, dropout=0.0),
            ffn_cfg=dict(
                embed_dims=256, feedforward_channels=2048, ffn_drop=0.0)),
        # text layer config
        text_layer_cfg=dict(
            self_attn_cfg=dict(num_heads=4, embed_dims=256, dropout=0.0),
            ffn_cfg=dict(
                embed_dims=256, feedforward_channels=1024, ffn_drop=0.0)),
        # fusion layer config
        fusion_layer_cfg=dict(
            v_dim=256,
            l_dim=256,
            embed_dim=1024,
            num_heads=4,
            init_values=1e-4),
    ),
    decoder=dict(
        num_layers=6,
        return_intermediate=True,
        layer_cfg=dict(
            # query self attention layer
            self_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
            # cross attention layer query to text
            cross_attn_text_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
            # cross attention layer query to image
            cross_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
            ffn_cfg=dict(
                embed_dims=256, feedforward_channels=2048, ffn_drop=0.0)),
        post_norm_cfg=None),
    positional_encoding=dict(
        num_feats=128, normalize=True, offset=0.0, temperature=20),
    bbox_head=dict(
        type='GroundingDINOHead',
        num_classes=256,  # Will be dynamically set by RandomSamplingNegPos
        sync_cls_avg_factor=True,
        # IMPORTANT: Match official BERT config for better convergence
        contrastive_cfg=dict(max_text_len=77, log_scale='auto', bias=True),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=5.0),
        loss_iou=dict(type='GIoULoss', loss_weight=2.0)),
    dn_cfg=dict(
        label_noise_scale=0.5,
        box_noise_scale=1.0,
        group_cfg=dict(dynamic=True, num_groups=None, num_dn_queries=100)),
    # training and testing settings
    train_cfg=dict(
        assigner=dict(
            type='HungarianAssigner',
            match_costs=[
                dict(type='BinaryFocalLossCost', weight=2.0),
                dict(type='BBoxL1Cost', weight=5.0, box_format='xywh'),
                dict(type='IoUCost', iou_mode='giou', weight=2.0)
            ])),
    test_cfg=dict(
        max_per_img=300,
        chunked_size=27))  # Split 80 COCO classes into 3 chunks for CLIP's token limit

# Dataset settings
data_root = 'data/coco/'

# Training pipeline with RandomSamplingNegPos
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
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
    # KEY COMPONENT: RandomSamplingNegPos handles token length constraints
    dict(
        type='RandomSamplingNegPos',
        tokenizer_name=lang_model_name,
        num_sample_negative=40,  # Reduced for CLIP (vs 85 for BERT)
        max_tokens=75,  # Leave 2 tokens for CLIP's BOS/EOS (77 - 2 = 75)
        label_map_file='data/coco/annotations/coco_label_map.json'),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities', 'tokens_positive', 'dataset_mode'))
]

# Test pipeline
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None, imdecode_backend='pillow'),
    dict(type='FixScaleResize', scale=(800, 1333), keep_ratio=True, backend='pillow'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities', 'tokens_positive'))
]

# Dataset configuration (ODVG format)
dataset_type = 'ODVGDataset'

train_dataloader = dict(
    batch_size=4,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/instances_train2017_od.json',  # ODVG format
        label_map_file='annotations/coco_label_map.json',
        data_prefix=dict(img='train2017/'),
        filter_cfg=dict(filter_empty_gt=False),
        pipeline=train_pipeline,
        return_classes=True,
        backend_args=None))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/instances_val2017.json',
        data_prefix=dict(img='val2017/'),
        test_mode=True,
        pipeline=test_pipeline,
        return_classes=True,
        backend_args=None))

test_dataloader = val_dataloader

# Evaluation
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val2017.json',
    metric='bbox',
    format_only=False,
    backend_args=None)

test_evaluator = val_evaluator

# Optimizer
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={
        'absolute_pos_embed': dict(decay_mult=0.),
        'backbone': dict(lr_mult=0.1),
        'language_model': dict(lr_mult=0.1),  # Lower LR for CLIP
    }))

# Learning policy (24 epochs for scratch training)
max_epochs = 24
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=1000),  # Warmup for 1000 iterations
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[16, 22],  # Decay at epoch 16 and 22
        gamma=0.1)
]

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=1)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# Learning rate auto-scaling
# base_batch_size = (16 GPUs) x (2 samples per GPU)
auto_scale_lr = dict(base_batch_size=32)

# Hooks
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=3,
        save_best='coco/bbox_mAP',
        rule='greater'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook', draw=True))

# Visualization backend (optional: add wandb)
vis_backends = [
    dict(type='LocalVisBackend'),
    # Uncomment to enable wandb logging:
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='grounding-dino-clip',
            name='swin-t_clip-large_scratch_odvg_24ep_coco_server',
            config=dict(
                epochs=max_epochs,
                backbone='swin-tiny',
                language_model='clip-large',
                pretrained_backbone=True,
                pretrained_grounding_dino=False,
                dataset='coco-odvg',
                batch_size=32,
                learning_rate=0.0001,
                transform='RandomSamplingNegPos',
                max_tokens=77,
                num_sample_negative=40,
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# Component initialization summary:
# ✅ Swin-T backbone: ImageNet pretrained
# ✅ CLIP-large text encoder: HuggingFace pretrained (openai/clip-vit-large-patch14)
# ❌ ChannelMapper neck: Random initialization
# ❌ GroundingDINO encoder: Random initialization
# ❌ GroundingDINO decoder: Random initialization
# ❌ Detection head: Random initialization
#
# Key differences from standard GroundingDINO config:
# 1. Uses CLIPTextModel instead of BertModel
# 2. Uses RandomSamplingNegPos to handle 77 token limit
# 3. Uses ODVGDataset for dynamic class sampling
# 4. Reduced num_sample_negative from 85 to 40 for CLIP
# 5. contrastive_cfg uses log_scale='auto' and bias=True (same as BERT)
# 6. Training 24 epochs (2x standard 12 epochs for scratch training)
