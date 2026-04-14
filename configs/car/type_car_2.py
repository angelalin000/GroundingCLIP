# GroundingCLIP with CLIP-large Configuration for Stanford Cars Type Dataset
# ===========================================================================
# Scratch training on Stanford Cars (14 car types) using GroundingCLIP architecture
# - CLIP-large text encoder (768-dim, pretrained)
# - Swin-Tiny backbone (ImageNet pretrained)
# - Sentence-level independent class processing
# - 20 epochs, batch_size=4 per GPU
# ===========================================================================

_base_ = '../groundingCLIP/swin-t_clip-large_scratch_1x_coco.py'

load_from = 'checkpoints/epoch_26.pth'

# Dataset configuration
data_root = '/home/u7418086/stanfordcar/'
ann_root = 'StanfordCar_Type_COCO_format_JSON_File/'
test_f = 'test14label.json'
# test_f = 'test_demo.json'

# Class names (MUST match label_map order)
class_name = (
    'SUV', 'Sedan', 'Coupe', 'Hatchback', 'Convertible', 'Wagon', 'CrewCab',
    'ExtendedCab', 'RegularCab', 'SuperCab', 'Van', 'Minivan', 'QuadCab',
    'ClubCab'
)
num_classes = len(class_name)

# Generate color palette for visualization
metainfo = dict(
    classes=class_name,
    palette=[
        (220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230),
        (106, 0, 228), (0, 60, 100), (0, 0, 70),
        (0, 0, 192), (250, 170, 30), (100, 170, 30), (220, 220, 0), (0, 80, 100),
        (175, 116, 175), (250, 0, 30)
    ])

# Model: update num_classes
model = dict(
    bbox_head=dict(
        num_classes=num_classes,
    ),
    language_model=dict(
        prompt_template='A {}, which is a car',    # Recommended for CLIP
    ),
)


# Train dataloader
train_dataloader = dict(
    batch_size=2,  # Optimized for RTX 4090 (2x from default)8
    num_workers=2,  # Adequate workers for data loading 4
    persistent_workers=True,  # Keep workers alive between epochs
    pin_memory=True,  # Faster CPU->GPU transfer
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file=ann_root + 'train14label.json',
        data_prefix=dict(img='cars_train/')))

# Val dataloader
val_dataloader = dict(
    batch_size=2,  # Optimized for RTX 4090 (2x from default)
    num_workers=2,  # Adequate workers for data loading
    persistent_workers=True,  # Keep workers alive between epochs
    pin_memory=True,  # Faster CPU->GPU transfer
    dataset=dict(
        metainfo=metainfo,
        data_root=data_root,
        ann_file=ann_root + 'val14label.json',
        data_prefix=dict(img='cars_train/')))

test_dataloader = dict(
    batch_size=2,  # Optimized for RTX 4090 (2x from default)
    num_workers=2,  # Adequate workers for data loading
    persistent_workers=True,  # Keep workers alive between epochs
    pin_memory=True,  # Faster CPU->GPU transfer
    dataset=dict(
        metainfo=metainfo,
        data_root=data_root,
        ann_file=ann_root + test_f,
        data_prefix=dict(img='cars_test/')))

# Evaluators with classwise metrics
val_evaluator = dict(
    ann_file=data_root + ann_root + 'val14label.json',
    classwise=True)
test_evaluator = dict(
    ann_file=data_root + ann_root + test_f,
    classwise=True)

# Training schedule (40 epochs)
max_epochs = 40

# Checkpoint and logging configuration
default_hooks = dict(
    checkpoint=dict(interval=2, max_keep_ckpts=2, save_best='coco/bbox_mAP'),
    logger=dict(type='LoggerHook', interval=50),
    visualization=dict(type='DetVisualizationHook', draw=True))

custom_hooks = [
    dict(
        type='EarlyStoppingHook',
        monitor='coco/bbox_mAP',    # 監控的指標，通常是驗證集的 mAP
        rule='greater',             # 規則：指標是「越大越好」
        min_delta=0.005,            # 最小上升幅度。如果上升小於 0.005，就不算進步
        patience=3,                 # 耐心值。如果連續 3 次驗證(Validation)都沒有進步，就停止訓練
    )
]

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
    accumulative_counts=2,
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
            name='car_14type_swin-t_clip-large_scratch_20e',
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
                batch_size=2,
                base_learning_rate=0.0001,
                backbone_lr_mult=0.1,
                language_model_lr_mult=0.1,
                max_epochs=max_epochs,
                lr_decay_milestones=[15],
                warmup_iterations=30,
                gradient_checkpointing=True,
                prompt_template= 'A {}, which is a car',
            )
        )
    )
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')
