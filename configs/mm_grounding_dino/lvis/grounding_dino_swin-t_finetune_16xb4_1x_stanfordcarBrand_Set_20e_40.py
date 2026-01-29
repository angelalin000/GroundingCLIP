_base_ = '../grounding_dino_swin-t_pretrain_obj365.py'

class_name = (
     'AM General', 'Acura', 'Audi', 'BMW', 'Buick', 'Cadillac', 'Chevrolet',
    'Chrysler', 'Daewoo', 'Dodge', 'Eagle', 'FIAT', 'Ford', 'GMC', 'Geo',
    'HUMMER', 'Honda', 'Hyundai', 'Infiniti', 'Isuzu', 'Jaguar', 'Jeep',
    'Kia', 'Land Rover', 'Lincoln', 'MINI', 'Mazda', 'Mercedes-Benz',
    'Mitsubishi', 'Nissan', 'Plymouth', 'Porsche', 'Ram', 'Scion', 'Suzuki',
    'Tesla', 'Toyota', 'Volkswagen', 'Volvo', 'smart','Aston Martin', 'Bentley', 'Bugatti', 'Ferrari', 'Fisker',
    'Lamborghini', 'Maybach', 'McLaren', 'Rolls-Royce', 'Spyker'
)

data_root = 'data/StanfordCar/'
num_classes = len(class_name)
metainfo = dict(
    classes=class_name,
    palette=[(int(i * 255 / num_classes), int((1 - i / num_classes) * 255), int(127 + i * 128 / num_classes)) 
             for i in range(0, num_classes)])

model = dict(
    test_cfg=dict(
        max_per_img=300,
        chunked_size=40,
    ),
    bbox_head=dict(
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(loss_weight=2.0),
    )
)

# 調整 language model 訓練策略
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.00001, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.1),  # 降低語言模型學習率，保持 open vocab 能力
        }))

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18),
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
        tokenizer_name=_base_.lang_model_name,
        num_sample_negative=40,
        label_map_file='data/StanfordCar/annotations/stanford_car_label_brand.json',
        max_tokens=256),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities', 'tokens_positive', 'dataset_mode'))
]

# 使用 ODVGDataset 而非 CocoDataset 以保持 open vocabulary
train_dataloader = dict(
    dataset=dict(
        _delete_=True,
        type='ClassBalancedDataset',
        oversample_thr=1e-4,
        dataset=dict(
            type='ODVGDataset',
            data_root=data_root,
            need_text=True,  # 啟用文本輸入
            label_map_file='annotations/stanford_car_label_brand.json',
            ann_file='annotations/train50Brandlabel_OD.json',
            data_prefix=dict(img='images/cars_trainval/'),
            filter_cfg=dict(filter_empty_gt=False, min_size=32),
            return_classes=True,
            pipeline=train_pipeline)),
    batch_size=2,
    num_workers=4,
    pin_memory=True)

# 修正 test_pipeline - 保留文本相關字段以支援 Open Vocabulary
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
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                   'tokens_positive'))
]

# 修正 val_dataloader - 使用 ODVGDataset 以支援 Open Vocabulary
# val_dataloader = dict(
#     batch_size=1,
#     num_workers=2,
#     persistent_workers=True,
#     drop_last=False,
#     sampler=dict(type='DefaultSampler', shuffle=False),
#     dataset=dict(
#         type='ODVGDataset',
#         data_root=data_root,
#         need_text=True,  # 啟用文本輸入以支援 Open Vocabulary
#         label_map_file='annotations/stanford_car_label_map_Model.json',
#         ann_file='annotations/val189Modellabel_OD.json',  # 使用 OD 格式
#         data_prefix=dict(img='images/cars_trainval/'),
#         test_mode=True,
#         pipeline=test_pipeline,
#         return_classes=True,
#     ))

# test_dataloader = val_dataloader


val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/val50Brandlabel.json',
        data_prefix=dict(img='images/cars_trainval/'),
        test_mode=True,
        pipeline=test_pipeline,
        return_classes=True,
    ))
test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/test29Brandlabel.json',
        data_prefix=dict(img='images/cars_test/')
    ),
    batch_size=1,
    num_workers=4,
    pin_memory=True
)
#test_dataloader = val_dataloader
# 保持 CocoMetric 評估器
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val50Brandlabel.json',
    metric=['bbox'],
    classwise=True,
    format_only=False)
test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/test29Brandlabel.json',
    metric=['bbox'],
    classwise=True,
    format_only=False)
#test_evaluator = val_evaluator

# 優化訓練配置 - 降低學習率並調整調度
max_epochs = 20  # 適度減少 epochs
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=1000),  # warmup 步數
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[50, 70],  # 調整里程碑
        gamma=0.1)  # 使用標準的衰減率
]

train_cfg = dict(max_epochs=max_epochs, val_interval=4)  # 減少驗證頻率

# 優化 hooks 配置
default_hooks = dict(
    checkpoint=dict(
        interval=10, max_keep_ckpts=3, save_best='auto', type='CheckpointHook'),
    logger=dict(interval=50, log_metric_by_epoch=False, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(draw=False, type='DetVisualizationHook'))  # 關閉可視化節省時間

load_from = 'https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth'  # noqa
