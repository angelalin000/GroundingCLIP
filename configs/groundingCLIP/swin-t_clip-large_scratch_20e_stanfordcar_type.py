# GroundingCLIP with CLIP-large Configuration for Stanford Cars Type Dataset
# ===========================================================================
# Scratch training on Stanford Cars (14 car types) using GroundingCLIP architecture
# - CLIP-large text encoder (768-dim, pretrained)
# - Swin-Tiny backbone (ImageNet pretrained)
# - Sentence-level independent class processing
# - 20 epochs, batch_size=4 per GPU
# ===========================================================================

_base_ = './swin-t_clip-large_scratch_1x_coco.py'

# Dataset configuration
data_root = 'data/StanfordCar/'

# Class names (MUST match label_map order)
class_name = (
    'SUV', 'Sedan', 'Coupe', 'Hatchback', 'Convertible', 'Wagon', 'Van',
    'CrewCab', 'ExtendedCab', 'RegularCab', 'SuperCab', 'Minivan', 'QuadCab', 'ClubCab'
)
num_classes = len(class_name)

# Generate color palette for visualization
metainfo = dict(
    classes=class_name,
    palette=[
        (220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230),
        (106, 0, 228), (0, 60, 100), (0, 80, 100), (0, 0, 70),
        (0, 0, 192), (250, 170, 30), (100, 170, 30), (220, 220, 0),
        (175, 116, 175), (250, 0, 30)
    ])

# Model: update num_classes
model = dict(bbox_head=dict(num_classes=num_classes))

# Train dataloader
train_dataloader = dict(
    batch_size=8,  # Optimized for RTX 4090 (2x from default)
    num_workers=4,  # Adequate workers for data loading
    persistent_workers=True,  # Keep workers alive between epochs
    pin_memory=True,  # Faster CPU->GPU transfer
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/train14label.json',
        data_prefix=dict(img='images/cars_trainval/')))

# Val dataloader
val_dataloader = dict(
    batch_size=8,  # Optimized for RTX 4090 (2x from default)
    num_workers=4,  # Adequate workers for data loading
    persistent_workers=True,  # Keep workers alive between epochs
    pin_memory=True,  # Faster CPU->GPU transfer
    dataset=dict(
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/val14label.json',
        data_prefix=dict(img='images/cars_trainval/')))

test_dataloader = val_dataloader

# Evaluators with classwise metrics
val_evaluator = dict(
    ann_file=data_root + 'annotations/val14label.json',
    classwise=True)
test_evaluator = val_evaluator

# Training schedule (20 epochs)
max_epochs = 20

# Checkpoint and logging configuration
default_hooks = dict(
    checkpoint=dict(interval=2, max_keep_ckpts=2, save_best='coco/bbox_mAP'),
    logger=dict(type='LoggerHook', interval=50),
    visualization=dict(type='DetVisualizationHook', draw=True))

train_cfg = dict(max_epochs=max_epochs, val_interval=2)

# Learning rate schedule (decay at 75% of training)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=30),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[15],  # 75% of training (15/20)
        gamma=0.1)
]

# Optimizer with frozen CLIP (inherited from base, already set)
optim_wrapper = dict(
    optimizer=dict(lr=0.0001),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.1),
        }))

# Weights & Biases logging configuration
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='groundingclip-stanfordcar',
            name='groundingclip-large-scratch-type-20e',
            config=dict(
                architecture='GroundingCLIP',
                model_type='GroundingDINOIndependent',
                backbone='swin-tiny',
                language_model='clip-large-patch14',
                text_encoder_dim=768,
                processing='sentence-level-independent',
                pretrained_backbone=True,
                pretrained_language_model=True,
                training_mode='scratch',
                dataset='stanford-car-type',
                num_classes=num_classes,
                batch_size=4,
                base_learning_rate=0.0001,
                backbone_lr_mult=0.1,
                language_model_lr_mult=0.1,
                max_epochs=max_epochs,
                lr_decay_milestones=[15],
                warmup_iterations=30,
                gradient_checkpointing=True,
                prompt_template='a photo of a {}',
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')
