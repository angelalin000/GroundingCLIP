"""
測試配置（修正版）：使用 Stanford Car Model (189類) 訓練的 GroundingDINO 模型在 COCO 資料集上測試
目的：評估模型從車輛型號識別（189類）泛化到通用物件檢測（80類）的能力

修正說明：
- 確保配置正確使用 GroundingDINO 的 Open Vocabulary 特性
- 不修改 bbox_head.num_classes，保持 256 維度（文本嵌入維度）
- 模型通過文本提示動態處理 COCO 80 類

訓練資訊：
- 訓練類別：189 個車輛型號（細粒度識別）
- 訓練 epochs：80
- 訓練權重：experiments/work_dirs/StanfordCarModel0523SET/epoch_80.pth

使用方法：
python tools/test.py \
    configs/mm_grounding_dino/lvis/grounding_dino_swin-t_test_coco_from_stanfordcar_fixed.py \
    experiments/work_dirs/StanfordCarModel0523SET/epoch_80.pth \
    --work-dir experiments/work_dirs/StanfordCar_epoch80_test_on_COCO_fixed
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
# 重要：保持 GroundingDINO 的 Open Vocabulary 特性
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

# 測試資料載入器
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
# 本配置繼承自 grounding_dino_swin-t_pretrain_obj365.py
# 該 base 配置使用：
# - num_classes=256（文本嵌入維度）
# - contrastive_cfg=dict(log_scale='auto', bias=True)
#
# 這些設置確保模型能正確使用 Open Vocabulary 能力
#
# 實驗對比：
# 1. Car Model (189類) - 細粒度型號識別
# 2. Car Brand (29類) - 品牌級別識別
# 3. Car Type (14類) - 類型級別識別
#
# 分析重點：不同訓練粒度對 COCO 泛化的影響
