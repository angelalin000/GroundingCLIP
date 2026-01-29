_base_ = 'grounding_dino_swin-t_finetune_16xb2_1x_coco.py'

# 讀取 label_map.txt 並提取類別名稱
class_name = (
    'AM General Hummer SUV',
    'Acura Integra Type R',
    'Aston Martin V8 Vantage Convertible',
    'Audi 100 Sedan',
    'BMW 1 Series Convertible',
    'Bentley Arnage Sedan',
    'Bugatti Veyron 16.4 Convertible',
    'Buick Enclave SUV',
    'Cadillac CTS-V Sedan',
    'Chevrolet Avalanche Crew Cab',
    'Chrysler 300 SRT-8',
    'Daewoo Nubira Wagon',
    'Dodge Caliber Wagon',
    'Eagle Talon Hatchback',
    'FIAT 500 Abarth',
    'Ferrari 458 Italia Convertible',
    'Fisker Karma Sedan',
    'Ford E-Series Wagon Van',
    'GMC Acadia SUV',
    'Geo Metro Convertible',
    'HUMMER H2 SUT Crew Cab',
    'Honda Accord Coupe',
    'Hyundai Accent Sedan',
    'Infiniti G Coupe IPL',
    'Isuzu Ascender SUV',
    'Jaguar XK XKR',
    'Jeep Compass SUV',
    'Lamborghini Aventador Coupe',
    'Land Rover LR2 SUV',
    'Lincoln Town Car Sedan',
    'MINI Cooper Roadster Convertible',
    'Maybach Landaulet Convertible',
    'Mazda Tribute SUV',
    'McLaren MP4-12C Coupe',
    'Mercedes-Benz 300-Class Convertible',
    'Mitsubishi Lancer Sedan',
    'Nissan 240SX Coupe',
    'Plymouth Neon Coupe',
    'Porsche Panamera Sedan',
    'Ram C/V Cargo Van Minivan',
    'Rolls-Royce Ghost Sedan',
    'Scion xD Hatchback',
    'Spyker C8 Convertible',
    'Suzuki Aerio Sedan',
    'Tesla Model S Sedan',
    'Toyota 4Runner SUV',
    'Volkswagen Beetle Hatchback',
    'Volvo 240 Sedan',
    'smart fortwo Convertible'

)
data_root = 'data/StanfordCar/'
num_classes = len(class_name)  # 實際車輛類別數量（不包括背景類）
metainfo = dict(
    classes=class_name,  # 不包括背景類的類別列表
    palette=[(int(i * 255 / num_classes), int((1 - i / num_classes) * 255), int(127 + i * 128 / num_classes)) 
             for i in range(0, num_classes)]  # 從 1 開始生成調色板
)

# 模型設定
model = dict(
    bbox_head=dict(num_classes=num_classes),
    test_cfg=dict(
        max_per_img=300,
        chunked_size=15  # 每批次處理15個類別
    )
)

# 數據加載器設定
train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/train49Modellabel.json',
        data_prefix=dict(img='images/cars_trainval/')
    ),
    batch_size=4,
    num_workers=4,
    pin_memory=True
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/val49Modellabel.json',
        data_prefix=dict(img='images/cars_trainval/')
    ),
    batch_size=4,
    num_workers=4,
    pin_memory=True
)

test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/test49Modelabel.json',
        data_prefix=dict(img='images/cars_test/')
    ),
    batch_size=4,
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
    type='CocoMetric',
    ann_file=data_root + 'annotations/val49Modellabel.json',
    metric=['bbox'],
    classwise=True,
    format_only=False)

test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/test49Modelabel.json',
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

