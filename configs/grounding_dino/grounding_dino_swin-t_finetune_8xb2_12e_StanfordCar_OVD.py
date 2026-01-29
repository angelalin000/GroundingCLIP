_base_ = '../mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365.py'

# 配置數據根目錄
data_root = 'data/StanfordCar/'

# 車型類別列表
class_names = (
    'SUV', 'Sedan', 'Coupe', 'Hatchback', 'Convertible', 'Wagon', 'CrewCab', 
    'ExtendedCab', 'RegularCab', 'SuperCab', 'Van', 'Minivan', 'QuadCab', 'ClubCab'
)

# 定義已見類別和未見類別
base_classes = ('SUV', 'Sedan', 'Coupe', 'Hatchback', 'Convertible', 'Wagon', 'Van')  # 常見車型
novel_classes = ('CrewCab', 'ExtendedCab', 'RegularCab', 'SuperCab', 'Minivan', 'QuadCab', 'ClubCab')  # 較少見車型

# 構建文本提示
text_prompt = ' . '.join(class_names)

# 為訓練和測試設置不同的元信息
train_metainfo = dict(classes=base_classes)  # 訓練只使用已見類別
test_metainfo = dict(classes=class_names)    # 測試使用所有類別

# 訓練流程
train_pipeline = [
    dict(type='LoadImageFromFile'),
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
                    # The radio of all image in train dataset < 7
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
    dict(
        type='RandomSamplingNegPos',
        tokenizer_name=_base_.lang_model_name,
        num_sample_negative=50,  # 增加負樣本數量以提高開放類別泛化能力
        label_map_file=data_root + 'annotations/stanford_car_label_map.json',
        max_tokens=256),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities', 'tokens_positive', 'tokens_negative', 'dataset_mode'))
]

test_pipeline = [
    dict(
        type='LoadImageFromFile',
        backend_args=None,
        imdecode_backend='pillow'),
    dict(
        type='FixScaleResize',
        scale=(800, 1333),
        keep_ratio=True,
        backend='pillow'),
    dict(
        type='LoadTextAnnotations',
        text=text_prompt,
        delimiter='.'),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities'))
]

# 數據加載器
train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        _delete_=True,
        type='ODVGDataset',
        data_root=data_root,
        ann_file='annotations/train14label_seen_odvg.jsonl',  # 使用已見類別的ODVG格式數據
        label_map_file='annotations/stanford_car_label_map.json',
        data_prefix=dict(img='images/cars_trainval/'),
        need_text=True,
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        pipeline=train_pipeline,
        return_classes=True,
    ))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='ODVGDataset',
        data_root=data_root,
        ann_file='annotations/val14label_all_odvg.jsonl',  # 驗證使用所有類別
        label_map_file='annotations/stanford_car_label_map.json',
        data_prefix=dict(img='images/cars_trainval/'),
        need_text=True,
        test_mode=True,
        pipeline=test_pipeline,
        return_classes=True,
    ))

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='ODVGDataset',
        data_root=data_root,
        ann_file='annotations/test_updated_annotations_14_categories_all_odvg.jsonl',  # 測試使用所有類別
        label_map_file='annotations/stanford_car_label_map.json',
        data_prefix=dict(img='images/cars_test/'),
        need_text=True,
        test_mode=True,
        pipeline=test_pipeline,
        return_classes=True,
    ))

# 評估指標
val_evaluator = dict(
    type='ODVGCocoMetric',
    ann_file=data_root + 'annotations/val14label_all.json',
    metric='bbox',
    classwise=True,
    format_only=False)

test_evaluator = dict(
    type='ODVGCocoMetric',
    ann_file=data_root + 'annotations/test_updated_annotations_14_categories_all.json',
    metric='bbox',
    classwise=True,
    format_only=False)

# 模型配置
model = dict(
    bbox_head=dict(
        num_classes=256,  # 修改為開放類別設置
        contrastive_cfg=dict(
            bias=True,  
            log_scale='auto',  # 使用自動尺度設定
            max_text_len=256
        ),
    )
)

# 優化器設置
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.00005, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            # 啟用語言模型進行微調，使用較小的學習率
            'language_model': dict(lr_mult=0.0001),
        })
)

# 學習率調度
max_epochs = 12
param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[8, 11],
        gamma=0.1)
]

# 訓練設置
train_cfg = dict(max_epochs=max_epochs, val_interval=1)

# 默認鉤子
default_hooks = dict(
    checkpoint=dict(
        max_keep_ckpts=1, save_best='auto'))

# 可視化設置
visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(
            type='TensorboardVisBackend',
            save_dir='{{work_dir}}/tf_logs'
        )
    ],
    name='visualizer')

# 使用官方預訓練模型
load_from = 'https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth' 