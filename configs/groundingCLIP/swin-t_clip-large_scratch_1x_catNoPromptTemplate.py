# GroundingCLIP with CLIP-large Configuration for Cat Dataset
# ===========================================================================
# Scratch training on data/cat/ dataset using GroundingCLIP architecture
# - CLIP-large text encoder (768-dim, frozen)
# - Swin-Tiny backbone (ImageNet pretrained)
# - Sentence-level independent class processing
# ===========================================================================

_base_ = './swin-t_clip-large_scratch_1x_coco.py'

# Dataset configuration
data_root = 'data/cat/'
class_name = ('cat', )
num_classes = len(class_name)
metainfo = dict(classes=class_name, palette=[(220, 20, 60)])

# Model: update num_classes and disable prompt_template
model = dict(
    bbox_head=dict(num_classes=num_classes),
    language_model=dict(prompt_template='')  # Disable prompt template
)

# Train dataloader
train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/trainval.json',
        data_prefix=dict(img='images/')))

# Val dataloader
val_dataloader = dict(
    dataset=dict(
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/test.json',
        data_prefix=dict(img='images/')))

test_dataloader = val_dataloader

# Evaluators
val_evaluator = dict(ann_file=data_root + 'annotations/test.json')
test_evaluator = val_evaluator

# Training schedule (shorter for small dataset)
max_epoch = 20

default_hooks = dict(
    checkpoint=dict(interval=1, max_keep_ckpts=1, save_best='auto'),
    logger=dict(type='LoggerHook', interval=5),
    visualization=dict(type='DetVisualizationHook', draw=True))

train_cfg = dict(max_epochs=max_epoch, val_interval=1)

# Learning rate schedule
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=30),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epoch,
        by_epoch=True,
        milestones=[15],
        gamma=0.1)
]

# Optimizer with frozen CLIP
optim_wrapper = dict(
    optimizer=dict(lr=0.00005),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.1),
        }))

auto_scale_lr = dict(base_batch_size=16)

# Disable W&B to avoid config conflict with base
vis_backends = [dict(type='LocalVisBackend')]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')
