_base_ = 'grounding_dino_swin-t_finetune_16xb2_1x_coco.py'

# 添加這行來定義語言模型名稱
lang_model_name = 'bert-base-uncased'

# 讀取 label_map.txt 並提取類別名稱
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
num_classes = len(class_name)  # 實際車輛類別數量（不包括背景類）
metainfo = dict(
    classes=class_name,  # 不包括背景類的類別列表
    palette=[(int(i * 255 / num_classes), int((1 - i / num_classes) * 255), int(127 + i * 128 / num_classes)) 
             for i in range(0, num_classes)]  # 從 1 開始生成調色板
)

# 定義訓練管道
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
    # 加入 RandomSamplingNegPos 設定
    dict(
        type='RandomSamplingNegPos',
        tokenizer_name=lang_model_name,  # 使用繼承的語言模型名稱
        num_sample_negative=10,  # 負樣本數量，可根據需要調整
        label_map_file='data/StanfordCar/annotations/stanford_car_label_map_Model.json',  # 使用剛剛生成的標籤映射文件路徑
        max_tokens=256),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities', 'tokens_positive', 'dataset_mode'))
]

# 模型設定
model = dict(
    bbox_head=dict(num_classes=num_classes),
    test_cfg=dict(
        max_per_img=300,
        chunked_size=10  # 每批次處理10個類別，用於測試階段
    ),
    # train_cfg=dict(
    #     chunked_size=10  # 每批次處理10個類別，用於訓練階段
    # )
)

# 數據加載器設定
train_dataloader = dict(
    dataset=dict(
        type='ODVGDataset',  # 明確指定使用 ODVGDataset
        data_root=data_root,
        metainfo=metainfo,
        need_text=True,
        label_map_file='annotations/stanford_car_label_map_Model.json',
        ann_file='annotations/train189Modellabel_OD.json',
        data_prefix=dict(img='images/cars_trainval/'),
        pipeline=train_pipeline,
        return_classes=True
    ),
    batch_size=4,
    num_workers=4,
    pin_memory=True
)

val_dataloader = dict(
    dataset=dict(
        type='ODVGDataset',
        data_root=data_root,
        metainfo=metainfo,
        need_text=True,  # 重要：生成文本字典
        label_map_file='annotations/stanford_car_label_map_Model.json',
        ann_file='annotations/val189Modellabel_OD.json',
        data_prefix=dict(img='images/cars_trainval/')
    ),
    batch_size=1,  # 驗證時必須使用batch size=1，因為chunked_size的緣故
    num_workers=4,
    pin_memory=True
)

test_dataloader = dict(
    dataset=dict(
        type='ODVGDataset',
        data_root=data_root,
        metainfo=metainfo,
        need_text=True,  # 重要：生成文本字典
        label_map_file='annotations/stanford_car_label_map_Model.json',
        ann_file='annotations/test189Modelabel_OD.json',
        data_prefix=dict(img='images/cars_test/')
    ),
    batch_size=1,  # 測試時必須使用batch size=1，因為chunked_size的緣故
    num_workers=4,
    pin_memory=True
)
# test_dataloader = dict(
#     dataset=dict(
#         data_root=data_root,
#         metainfo=metainfo,
#         ann_file='annotations/train14label.json',
#         data_prefix=dict(img='images/cars_trainval/')
#     ),
#     batch_size=4,
#     num_workers=4,
#     pin_memory=True
# )

#評估器設定
val_evaluator = dict(
    type='OVCocoMetric',
    ann_file=data_root + 'annotations/val189Modellabel_OD_coco.json',
    metric=['bbox'],
    classwise=True,
    format_only=False)

test_evaluator = dict(
    type='OVCocoMetric',
    ann_file=data_root + 'annotations/test189Modelabel_OD_coco.json',
    metric=['bbox'],
    classwise=True,
    format_only=False)
# test_evaluator = dict(
#     type='CocoMetric',
#     ann_file=data_root + 'annotations/train14label.json',
#     metric=['bbox'],
#     classwise=True,
#     format_only=False)

# 訓練設定
max_epoch = 20
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=1, save_best='auto'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook', draw=True)
)
train_cfg = dict(max_epochs=max_epoch, val_interval=1)

# 學習率調度器
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=30),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epoch,
        by_epoch=True,
        milestones=[15],
        gamma=0.1
    )
]

# 優化器設定
optim_wrapper = dict(
    optimizer=dict(lr=0.0001),
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'backbone': dict(lr_mult=0.1),
            'language_model': dict(lr_mult=0),
        }
    )
)

auto_scale_lr = dict(base_batch_size=32) 

# 修改 visualizer 設定
visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(
            type='TensorboardVisBackend',
            #save_dir='work_dirs/grounding_dino_swin-t_finetune_8xb2_20e_StanfordCarType/tf_logs'
            save_dir='{{work_dir}}/tf_logs'
        )
    ],
    name='visualizer'
)

