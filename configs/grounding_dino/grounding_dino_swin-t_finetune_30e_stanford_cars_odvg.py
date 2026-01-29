_base_ = '../mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365.py'

# Stanford Cars ODVG Dataset Configuration
data_root = 'data/StanfordCar/'
num_classes = 189  # Stanford Cars Model-level classification

# Model configuration with token control
model = dict(
    bbox_head=dict(num_classes=num_classes),
    test_cfg=dict(
        max_per_img=300,
        chunked_size=30,  # For inference with large vocabulary
    ),
    language_model=dict(
        type='BertModel',
        name='bert-base-uncased',
        max_tokens=256,
        pad_to_max=False,
        use_sub_sentence_represent=True,
        special_tokens_list=['[CLS]', '[SEP]', '.', '?'],
        add_pooling_layer=False,
    ),
)

# Training pipeline with RandomSamplingNegPos for token control
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=_base_.backend_args),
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
    dict(
        type='RandomSamplingNegPos',
        tokenizer_name='bert-base-uncased',
        num_sample_negative=50,  # Conservative setting for 189 classes
        label_map_file='data/StanfordCar/annotations/stanford_car_label_map_Model.json',
        max_tokens=256),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities', 'tokens_positive', 'dataset_mode'))
]

test_pipeline = [
    dict(
        type='LoadImageFromFile', backend_args=None,
        imdecode_backend='pillow'),
    dict(
        type='FixScaleResize',
        scale=(800, 1333),
        keep_ratio=True,
        backend='pillow'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='LoadClassTextPrompts',
        label_map_file='data/StanfordCar/annotations/stanford_car_label_map_Model.json',
        concat_classes=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                   'tokens_positive'))
]

# Evaluation pipeline for CocoDataset with text support for Grounding DINO
eval_pipeline = [
    dict(
        type='LoadImageFromFile', backend_args=None,
        imdecode_backend='pillow'),
    dict(
        type='FixScaleResize',
        scale=(800, 1333),
        keep_ratio=True,
        backend='pillow'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='LoadClassTextPrompts',
        label_map_file='data/StanfordCar/annotations/stanford_car_label_map_Model.json',
        concat_classes=True,
        use_chunked_text=False),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                   'tokens_positive'))
]

# Dataset configuration using ODVGDataset
dataset_type = 'ODVGDataset'

stanford_cars_dataset = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/train189Modellabel_OD.json',
    label_map_file='annotations/stanford_car_label_map_Model.json',
    data_prefix=dict(img='images/cars_trainval/'),
    filter_cfg=dict(filter_empty_gt=False),
    pipeline=train_pipeline,
    return_classes=True,
    need_text=False,  # Let RandomSamplingNegPos handle text generation
    backend_args=None)

train_dataloader = dict(
    _delete_=True,
    batch_size=2,  # Reduced batch size for memory efficiency
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=stanford_cars_dataset)

val_dataloader = dict(
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/val189Modellabel.json',
        data_prefix=dict(img='images/cars_trainval/'),
        pipeline=eval_pipeline,
        test_mode=True,
        backend_args=None))

test_dataloader = dict(
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/test189Modelabel.json',
        data_prefix=dict(img='images/cars_test/'),
        pipeline=eval_pipeline,
        test_mode=True,
        backend_args=None))

# Evaluation configuration - using COCO format annotation files
val_evaluator = dict(
    _delete_=True,
    type='CocoMetric',
    ann_file=data_root + 'annotations/val189Modellabel.json',
    metric='bbox',
    format_only=False,
    backend_args=None)

test_evaluator = dict(
    _delete_=True,
    type='CocoMetric',
    ann_file=data_root + 'annotations/test189Modelabel.json',
    metric='bbox',
    format_only=False,
    backend_args=None)

# Optimizer configuration
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.1),  # Unfreeze language model
        }))

# Learning rate scheduler
max_epochs = 30
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, by_epoch=False, begin=0, end=1000),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[20, 25],
        gamma=0.1)
]

# Training configuration
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=5)

# Hooks configuration
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=1,
        save_best='auto',
        rule='greater'),
    logger=dict(type='LoggerHook', interval=50),
    visualization=dict(
        type='GroundingVisualizationHook',
        draw=True,
        interval=1,
        test_out_dir='work_dirs/grounding_dino_swin-t_finetune_30e_stanford_cars_odvg/vis_data'))

# Auto scale learning rate
auto_scale_lr = dict(base_batch_size=16)

# Work directory
work_dir = './work_dirs/grounding_dino_swin-t_finetune_30e_stanford_cars_odvg'

# Load pretrained weights
load_from = 'https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth'