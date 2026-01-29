_base_ = 'grounding_dino_swin-t_finetune_16xb2_1x_coco.py'

# 數據集設定
data_root = 'data/BITVehicle/'
class_name = ('Bus', 'Microbus', 'Minivan', 'Sedan', 'SUV', 'Truck')
num_classes = len(class_name)
metainfo = dict(
    classes=class_name,
    palette=[(220, 20, 60), (119, 11, 32), (0, 0, 142), 
             (0, 0, 230), (106, 0, 228), (0, 60, 100),
             ]
)

# 模型設定
model = dict(bbox_head=dict(num_classes=num_classes))

# 數據加載器設定
train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img='images/')
    ),
    batch_size=4,
    num_workers=4,
    pin_memory=True
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='images/')
    ),
    batch_size=4,
    num_workers=4,
    pin_memory=True
)

test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/instances_test.json',
        data_prefix=dict(img='images/')
    ),
    batch_size=4,
    num_workers=4,
    pin_memory=True
)

# 評估器設定
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val.json',
    metric=['bbox'],
    classwise=True,
    format_only=False)

test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_test.json',
    metric=['bbox'],
    classwise=True,
    format_only=False)

# 訓練設定
max_epoch = 20
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=1),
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
            save_dir='work_dirs/grounding_dino_swin-t_finetune_8xb2_20e_bitvehicle/tf_logs'
        )
    ],
    name='visualizer'
)

# # 添加 custom_hooks 配置
# custom_hooks = [
#     dict(
#         type='FeatureVisualizationHook',
#         output_dir='feature_vis',  # 特徵圖保存路徑
#         interval=1,  # 每隔多少個 iteration 保存一次
#         # 選擇要視覺化的階段，可以是 'train', 'val', 'test'
#         phases=('train',),
#         # 是否保存原始特徵圖
#         save_feature_maps=True,
#         # 是否生成熱力圖
#         generate_heatmap=True,
#         # 選擇要視覺化的層
#         selected_modules=['backbone'],
#     )
# ]
 