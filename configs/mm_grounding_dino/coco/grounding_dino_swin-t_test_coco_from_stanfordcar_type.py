"""
測試配置：使用 Stanford Car Type (14類) 訓練的 GroundingDINO 模型在 COCO 資料集上測試
目的：評估模型從車輛類型識別（14類）泛化到通用物件檢測（80類）的能力

訓練資訊：
- 訓練類別：14 個車輛類型
  * Base Classes (8): SUV, Sedan, Coupe, Hatchback, Convertible, Wagon, Van, Minivan
  * Novel Classes (6): CrewCab, ExtendedCab, RegularCab, SuperCab, QuadCab, ClubCab
- 訓練方式：Few-Shot / Open Vocabulary Detection
- 訓練 epochs：20
- 訓練權重：experiments/work_dirs/OD_stanfordcarType_0521/epoch_20.pth
- 評估器類型：OVCocoMetric (Open Vocabulary COCO Metric)

使用方法：
python tools/test.py \
    configs/mm_grounding_dino/coco/grounding_dino_swin-t_test_coco_from_stanfordcar_type.py \
    experiments/work_dirs/OD_stanfordcarType_0521/epoch_20.pth \
    --work-dir experiments/work_dirs/StanfordCarType_epoch20_test_on_COCO
"""

_base_ = '../grounding_dino_swin-t_pretrain_obj365.py'

# COCO 80 個類別名稱
class_name = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
    'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep',
    'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
    'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv',
    'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair drier', 'toothbrush'
)

# COCO 資料集配置
data_root = 'data/coco/'
num_classes = len(class_name)  # 80 類

metainfo = dict(
    classes=class_name,
    palette=[(int(i * 255 / num_classes), int((1 - i / num_classes) * 255),
              int(127 + i * 128 / num_classes)) for i in range(num_classes)]
)

# 模型配置
# 注意：模型使用 14 個車輛類型類別訓練（Few-Shot / Open Vocabulary）
# GroundingDINO 的 Open Vocabulary 特性讓模型可以識別訓練時未見過的類別
model = dict(
    test_cfg=dict(
        max_per_img=300,
        chunked_size=80,  # COCO 80 類，可以一次處理所有類別
    ),
)

# 測試 pipeline - 標準 GroundingDINO 測試流程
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
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                   'tokens_positive'))
]

# 測試資料載入器 - COCO val2017
test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        metainfo=metainfo,
        data_root=data_root,
        ann_file='annotations/instances_val2017.json',
        data_prefix=dict(img='val2017/'),
        test_mode=True,
        pipeline=test_pipeline,
    ))

# 評估器配置 - 使用 COCO 標準評估指標
test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val2017.json',
    metric=['bbox'],
    classwise=True,  # 顯示每個類別的 AP
    format_only=False,
)

# Validation dataloader 與 test dataloader 相同
val_dataloader = test_dataloader
val_evaluator = test_evaluator

# 可視化配置
visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
    ],
    name='visualizer'
)

# 測試配置
test_cfg = dict(type='TestLoop')

# 註解：
# 分析重點：
# 1. 從車輛類型識別到通用物件檢測的遷移能力
# 2. COCO 車輛相關類別的表現：
#    - Index 2: 'car' (訓練時見過類似的 Sedan, Coupe, Hatchback)
#    - Index 5: 'bus' (訓練時見過 Van, Minivan)
#    - Index 7: 'truck' (訓練時見過 CrewCab, RegularCab 等)
#    - Index 3: 'motorcycle' (訓練時未見過，測試 Open Vocabulary 能力)
# 3. 與其他兩個模型的對比：
#    - Car Type (14類) vs Car Brand (29類) vs Car Model (189類)
#    - 不同訓練粒度對 COCO 泛化的影響
