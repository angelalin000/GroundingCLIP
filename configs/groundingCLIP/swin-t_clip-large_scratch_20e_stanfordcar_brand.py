# GroundingCLIP with CLIP-large Configuration for Stanford Cars Brand Dataset
# ===========================================================================
# Scratch training on Stanford Cars (50 car brands) using GroundingCLIP architecture
# - CLIP-large text encoder (768-dim, pretrained)
# - Swin-Tiny backbone (ImageNet pretrained)
# - Sentence-level independent class processing
# - 20 epochs, batch_size=4 per GPU
# ===========================================================================

_base_ = './swin-t_clip-large_scratch_1x_coco.py'

# Dataset configuration
data_root = 'data/StanfordCar/'

# Class names - 50 car brands (MUST match JSON annotation category order)
# Order from annotations/val50Brandlabel.json categories (ID 1-50)
class_name = (
    'AM General', 'Acura', 'Aston Martin', 'Audi', 'Bentley', 'BMW', 'Bugatti',
    'Buick', 'Cadillac', 'Chevrolet', 'Chrysler', 'Dodge', 'Eagle', 'FIAT',
    'Ferrari', 'Fisker', 'Ford', 'GMC', 'Geo', 'HUMMER', 'Honda', 'Hyundai',
    'Infiniti', 'Isuzu', 'Jaguar', 'Jeep', 'Kia', 'Lamborghini', 'Land Rover',
    'Lincoln', 'Maybach', 'Mazda', 'McLaren', 'Mercedes-Benz', 'MINI',
    'Mitsubishi', 'Nissan', 'Plymouth', 'Porsche', 'Ram', 'Rolls-Royce',
    'Scion', 'smart', 'Spyker', 'Suzuki', 'Tesla', 'Toyota', 'Volkswagen',
    'Volvo', 'Daewoo'
)
num_classes = len(class_name)  # 50 classes

# Generate color palette for visualization
base_colors = [
    (220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228),
    (0, 60, 100), (0, 80, 100), (0, 0, 70), (0, 0, 192), (250, 170, 30),
    (100, 170, 30), (220, 220, 0), (175, 116, 175), (250, 0, 30), (165, 42, 42),
    (255, 77, 255), (0, 226, 252), (182, 182, 255), (0, 82, 0), (120, 166, 157),
    (180, 130, 70), (128, 128, 0), (255, 192, 203), (75, 0, 130), (139, 69, 19),
    (255, 215, 0), (0, 128, 128), (128, 0, 128), (255, 140, 0), (70, 130, 180),
    (210, 105, 30), (34, 139, 34), (255, 20, 147), (0, 191, 255), (255, 99, 71),
    (124, 252, 0), (230, 230, 250), (255, 228, 181), (127, 255, 212), (238, 130, 238),
    (32, 178, 170), (189, 183, 107), (255, 105, 180), (205, 92, 92), (240, 230, 140),
    (144, 238, 144), (255, 160, 122), (135, 206, 250), (221, 160, 221), (173, 216, 230)
]
palette = base_colors[:num_classes]

metainfo = dict(classes=class_name, palette=palette)

# Model: update num_classes
model = dict(bbox_head=dict(num_classes=num_classes),
            language_model=dict(
                prompt_template='a photo of a {} car',
            )
            )

# Train dataloader
train_dataloader = dict(
    batch_size=8,  # Optimized for RTX 4090 (2x from default)
    num_workers=4,  # Adequate workers for data loading
    persistent_workers=True,  # Keep workers alive between epochs
    pin_memory=True,  # Faster CPU->GPU transfer
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/train29Brandlabel.json',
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
        ann_file='annotations/val50Brandlabel.json',
        data_prefix=dict(img='images/cars_trainval/')))

test_dataloader = val_dataloader

# Evaluators with classwise metrics
val_evaluator = dict(
    ann_file=data_root + 'annotations/val50Brandlabel.json',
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

# Optimizer with reduced learning rates for pretrained components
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
            name='groundingclip-large-scratch-brand-20e',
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
                dataset='stanford-car-brand',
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
