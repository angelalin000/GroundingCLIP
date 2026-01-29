# GroundingCLIP with CLIP-base Configuration (Train from Scratch)
# ===========================================================================
# This configuration trains the model from scratch WITHOUT pretrained weights
# - CLIP-base (openai/clip-vit-base-patch32): 512-dim text embeddings
# - Swin-Tiny backbone initialized randomly
# - Sentence-level CLIP processing (independent class encoding)
# - GroundingDINOIndependent detector with direct class scores [B, Q, C]
#
# Training from scratch requires:
# - Longer training schedule (36-48 epochs recommended vs 12 for finetuning)
# - More data augmentation
# - Careful learning rate tuning
# - Expect slower convergence and potentially lower final performance
#
# Use this config when:
# - You want full control over training from initialization
# - Working with highly domain-specific data
# - Studying model convergence behavior
# ===========================================================================

_base_ = './swin-t_clip-base_1x_coco.py'

# Remove pretrained checkpoint loading
load_from = None

# Extend training schedule for training from scratch
max_epochs = 36  # 3x longer than finetuning

# Adjust learning rate schedule for longer training
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=500),
    dict(
        type='MultiStepLR',
        by_epoch=True,
        milestones=[27, 33],  # Decay at 75% and 92% of training
        gamma=0.1)
]

# Stronger data augmentation for training from scratch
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
    dict(type='PackDetInputs')
]

# Update train_dataloader with new pipeline
train_dataloader = dict(dataset=dict(pipeline=train_pipeline))

# Training expectations:
# - Convergence: Slower than finetuning (expect meaningful results after epoch 15+)
# - Final mAP: Typically 2-5% lower than finetuning on COCO
# - Training time: 3x longer total training time
# - Benefits: Full control, better for domain adaptation

# Weights & Biases logging configuration
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip',
            name='swin-t_clip-base_scratch_36ep_coco',
            config=dict(
                architecture='GroundingCLIP',
                backbone='swin-tiny',
                language_model='clip-base-patch32',
                text_encoder_dim=512,
                processing='sentence-level-independent',
                pretrained_backbone=False,
                pretrained_grounding_dino=False,
                training_mode='scratch',
                dataset='coco',
                num_classes=80,
                batch_size=32,  # 16 GPUs x 2 samples
                learning_rate=0.0001,
                max_epochs=36,
                lr_decay_milestones=[27, 33],
                prompt_template='a photo of a {}',
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# Recommended training command:
# python tools/train.py configs/groundingCLIP/swin-t_clip-base_scratch_1x_coco.py \
#     --work-dir work_dirs/groundingclip_base_scratch \
#     --amp  # Enable AMP for faster training

# For quick testing (not recommended for actual training):
# python tools/train.py configs/groundingCLIP/swin-t_clip-base_scratch_1x_coco.py \
#     --work-dir temp_test_scratch \
#     --cfg-options max_epochs=1 train_dataloader.num_workers=0

# W&B logging: Modify vis_backends to customize project/run names
