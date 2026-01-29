_base_ = '../grounding_dino_swin-t_pretrain_obj365.py'

class_name = (
    'AM General Hummer SUV',
    'Acura Integra Type R',
    'Acura RL Sedan',
    'Acura TL Sedan',
    'Acura TL Type-S',
    'Acura TSX Sedan',
    'Acura ZDX Hatchback',
    'Aston Martin V8 Vantage Convertible',
    'Aston Martin V8 Vantage Coupe',
    'Aston Martin Virage Convertible',
    'Aston Martin Virage Coupe',
    'Audi 100 Sedan',
    'Audi 100 Wagon',
    'Audi A5 Coupe',
    'Audi R8 Coupe',
    'Audi RS 4 Convertible',
    'Audi S4 Sedan',
    'Audi S5 Convertible',
    'Audi S5 Coupe',
    'Audi S6 Sedan',
    'Audi TT Hatchback',
    'Audi TT RS Coupe',
    'Audi TTS Coupe',
    'Audi V8 Sedan',
    'BMW 1 Series Convertible',
    'BMW 1 Series Coupe',
    'BMW 3 Series Sedan',
    'BMW 3 Series Wagon',
    'BMW 6 Series Convertible',
    'BMW ActiveHybrid 5 Sedan',
    'BMW M3 Coupe',
    'BMW M5 Sedan',
    'BMW M6 Convertible',
    'BMW X3 SUV',
    'BMW X5 SUV',
    'BMW X6 SUV',
    'BMW Z4 Convertible',
    'Bentley Arnage Sedan',
    'Bentley Continental Flying Spur Sedan',
    'Bentley Continental GT Coupe',
    'Bentley Continental Supersports Conv. Convertible',
    'Bentley Mulsanne Sedan',
    'Bugatti Veyron 16.4 Convertible',
    'Bugatti Veyron 16.4 Coupe',
    'Buick Enclave SUV',
    'Buick Rainier SUV',
    'Buick Regal GS',
    'Buick Verano Sedan',
    'Cadillac CTS-V Sedan',
    'Cadillac Escalade EXT Crew Cab',
    'Cadillac SRX SUV',
    'Chevrolet Avalanche Crew Cab',
    'Chevrolet Camaro Convertible',
    'Chevrolet Cobalt SS',
    'Chevrolet Corvette Convertible',
    'Chevrolet Corvette Ron Fellows Edition Z06',
    'Chevrolet Corvette ZR1',
    'Chevrolet Express Cargo Van',
    'Chevrolet Express Van',
    'Chevrolet HHR SS',
    'Chevrolet Impala Sedan',
    'Chevrolet Malibu Hybrid Sedan',
    'Chevrolet Malibu Sedan',
    'Chevrolet Monte Carlo Coupe',
    'Chevrolet Silverado 1500 Classic Extended Cab',
    'Chevrolet Silverado 1500 Extended Cab',
    'Chevrolet Silverado 1500 Hybrid Crew Cab',
    'Chevrolet Silverado 1500 Regular Cab',
    'Chevrolet Silverado 2500HD Regular Cab',
    'Chevrolet Sonic Sedan',
    'Chevrolet Tahoe Hybrid SUV',
    'Chevrolet TrailBlazer SS',
    'Chevrolet Traverse SUV',
    'Chrysler 300 SRT-8',
    'Chrysler Aspen SUV',
    'Chrysler Crossfire Convertible',
    'Chrysler PT Cruiser Convertible',
    'Chrysler Sebring Convertible',
    'Chrysler Town and Country Minivan',
    'Daewoo Nubira Wagon',
    'Dodge Caliber Wagon',
    'Dodge Caravan Minivan',
    'Dodge Challenger SRT8',
    'Dodge Charger SRT-8',
    'Dodge Charger Sedan',
    'Dodge Dakota Club Cab',
    'Dodge Dakota Crew Cab',
    'Dodge Durango SUV',
    'Dodge Journey SUV',
    'Dodge Magnum Wagon',
    'Dodge Ram Pickup 3500 Crew Cab',
    'Dodge Ram Pickup 3500 Quad Cab',
    'Dodge Sprinter Cargo Van',
    'Eagle Talon Hatchback',
    'FIAT 500 Abarth',
    'FIAT 500 Convertible',
    'Ferrari 458 Italia Convertible',
    'Ferrari 458 Italia Coupe',
    'Ferrari California Convertible',
    'Ferrari FF Coupe',
    'Fisker Karma Sedan',
    'Ford E-Series Wagon Van',
    'Ford Edge SUV',
    'Ford Expedition EL SUV',
    'Ford F-150 Regular Cab',
    'Ford F-450 Super Duty Crew Cab',
    'Ford Fiesta Sedan',
    'Ford Focus Sedan',
    'Ford Freestar Minivan',
    'Ford GT Coupe',
    'Ford Mustang Convertible',
    'Ford Ranger SuperCab',
    'GMC Acadia SUV',
    'GMC Canyon Extended Cab',
    'GMC Savana Van',
    'GMC Terrain SUV',
    'GMC Yukon Hybrid SUV',
    'Geo Metro Convertible',
    'HUMMER H2 SUT Crew Cab',
    'HUMMER H3T Crew Cab',
    'Honda Accord Coupe',
    'Honda Accord Sedan',
    'Honda Odyssey Minivan',
    'Hyundai Accent Sedan',
    'Hyundai Azera Sedan',
    'Hyundai Elantra Sedan',
    'Hyundai Elantra Touring Hatchback',
    'Hyundai Genesis Sedan',
    'Hyundai Santa Fe SUV',
    'Hyundai Sonata Hybrid Sedan',
    'Hyundai Sonata Sedan',
    'Hyundai Tucson SUV',
    'Hyundai Veloster Hatchback',
    'Hyundai Veracruz SUV',
    'Infiniti G Coupe IPL',
    'Infiniti QX56 SUV',
    'Isuzu Ascender SUV',
    'Jaguar XK XKR',
    'Jeep Compass SUV',
    'Jeep Grand Cherokee SUV',
    'Jeep Liberty SUV',
    'Jeep Patriot SUV',
    'Jeep Wrangler SUV',
    'Lamborghini Aventador Coupe',
    'Lamborghini Diablo Coupe',
    'Lamborghini Gallardo LP 570-4 Superleggera',
    'Lamborghini Reventon Coupe',
    'Land Rover LR2 SUV',
    'Land Rover Range Rover SUV',
    'Lincoln Town Car Sedan',
    'MINI Cooper Roadster Convertible',
    'Maybach Landaulet Convertible',
    'Mazda Tribute SUV',
    'McLaren MP4-12C Coupe',
    'Mercedes-Benz 300-Class Convertible',
    'Mercedes-Benz C-Class Sedan',
    'Mercedes-Benz E-Class Sedan',
    'Mercedes-Benz S-Class Sedan',
    'Mercedes-Benz SL-Class Coupe',
    'Mercedes-Benz Sprinter Van',
    'Mitsubishi Lancer Sedan',
    'Nissan 240SX Coupe',
    'Nissan Juke Hatchback',
    'Nissan Leaf Hatchback',
    'Nissan NV Passenger Van',
    'Plymouth Neon Coupe',
    'Porsche Panamera Sedan',
    'Ram C/V Cargo Van Minivan',
    'Rolls-Royce Ghost Sedan',
    'Rolls-Royce Phantom Drophead Coupe Convertible',
    'Rolls-Royce Phantom Sedan',
    'Scion xD Hatchback',
    'Spyker C8 Convertible',
    'Spyker C8 Coupe',
    'Suzuki Aerio Sedan',
    'Suzuki Kizashi Sedan',
    'Suzuki SX4 Hatchback',
    'Suzuki SX4 Sedan',
    'Tesla Model S Sedan',
    'Toyota 4Runner SUV',
    'Toyota Camry Sedan',
    'Toyota Corolla Sedan',
    'Toyota Sequoia SUV',
    'Volkswagen Beetle Hatchback',
    'Volkswagen Golf Hatchback',
    'Volvo 240 Sedan',
    'Volvo C30 Hatchback',
    'Volvo XC90 SUV',
    'smart fortwo Convertible'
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
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),  # 从1e-5改为1e-4
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0.1),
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
        num_sample_negative=30,
        label_map_file='data/StanfordCar/annotations/stanford_car_label_map_Model.json',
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
            label_map_file='annotations/stanford_car_label_map_Model.json',
            ann_file='annotations/train189Modellabel_OD.json',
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
        ann_file='annotations/val189Modellabel.json',
        data_prefix=dict(img='images/cars_trainval/'),
        test_mode=True,
        pipeline=test_pipeline,
        return_classes=True,
    ))
test_dataloader = val_dataloader
# 保持 CocoMetric 評估器
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val189Modellabel.json',
    metric=['bbox'],
    classwise=True,
    format_only=False)
test_evaluator = val_evaluator

# 優化訓練配置 - 降低學習率並調整調度
max_epochs = 50
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=1000),  
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[35, 45],  # ✅ 从[50, 70]改为[35, 45]，确保有学习率衰减
        gamma=0.1)
]
train_cfg = dict(max_epochs=max_epochs, val_interval=10)  # 減少驗證頻率

# 優化 hooks 配置
default_hooks = dict(
    checkpoint=dict(
        interval=4, max_keep_ckpts=2, save_best='coco/bbox_mAP', type='CheckpointHook'),
    logger=dict(interval=50, log_metric_by_epoch=False, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(draw=False, type='DetVisualizationHook'))  # 關閉可視化節省時間

vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='grounding-dino-stanford-car',
            name='swin-t_model_50e_neg30_fixlr',
            config=dict(
                epochs=max_epochs,
                backbone='swin-tiny',
                language_model='bert-base-uncased',
                dataset='stanford-car-model',
                num_classes=num_classes,
                batch_size=2,
                learning_rate=0.0001,
                num_sample_negative=30,
                max_tokens=256,
                optimizer='AdamW',
                weight_decay=0.0001,
                lr_schedule='MultiStepLR',
                milestones=[35, 45],
                label_map='stanford_car_label_map_Model.json',
            )
        )
    )
]
visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

load_from = 'https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth'  # noqa
