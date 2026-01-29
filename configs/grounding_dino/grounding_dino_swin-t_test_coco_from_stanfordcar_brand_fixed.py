"""
測試配置（修正版）：使用 Stanford Car Brand (29類) 訓練的 GroundingDINO 模型在 COCO 資料集上測試
目的：評估模型從車輛品牌識別（29類）泛化到通用物件檢測（80類）的能力

修正說明：
- 原配置錯誤地設置了 bbox_head.num_classes=80，導致模型結構與 pretrain 權重不匹配
- 本配置移除了該設置，保持 GroundingDINO 的 Open Vocabulary 特性
- num_classes=256 是文本嵌入維度，不是真正的類別數
- COCO 80 類通過 metainfo.classes 和文本提示動態處理

訓練資訊：
- 訓練類別：29 個汽車品牌 (Audi, BMW, Toyota, etc.)
- 訓練 epochs：20
- 訓練權重：experiments/work_dirs/StanfordCarBrand20Epoch0414/epoch_20.pth

使用方法：
python tools/test.py \
    configs/grounding_dino/grounding_dino_swin-t_test_coco_from_stanfordcar_brand_fixed.py \
    experiments/work_dirs/StanfordCarBrand20Epoch0414/epoch_20.pth \
    --work-dir experiments/work_dirs/StanfordCarBrand_epoch20_test_on_COCO_fixed
"""

_base_ = 'grounding_dino_swin-t_finetune_16xb2_1x_coco.py'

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
# 重要：不要設置 bbox_head.num_classes！
# GroundingDINO 是 Open Vocabulary 模型，num_classes=256 是文本嵌入維度
model = dict(
    # 移除 bbox_head.num_classes 設置，保持 pretrain 的 256 維度
    # bbox_head=dict(
    #     num_classes=num_classes,  # 錯誤！不要設置這個
    # ),
    test_cfg=dict(
        max_per_img=300,
        chunked_size=80,  # COCO 80 類，可以一次處理所有類別
    ),
)

# 測試 pipeline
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
    classwise=True,  # 顯示每個類別的 AP，特別關注車輛類別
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
# 關鍵修正：
# 1. 移除了 bbox_head.num_classes=80 的錯誤設置
# 2. 保持 GroundingDINO 原始的 num_classes=256（文本嵌入維度）
# 3. 這樣才能正確載入 pretrain 權重
# 4. COCO 80 類通過 metainfo.classes 自動處理，不需要改變模型結構
#
# 預期效果：
# - 使用 pretrain 權重測試：mAP 應該在 50% 左右（Open Vocabulary 能力）
# - 使用訓練權重測試：mAP 可能會更高（在車輛數據上訓練過）
#
# 重點關注的 COCO 車輛相關類別：
# - Index 2: 'car'（訓練時見過類似車輛）
# - Index 3: 'motorcycle'
# - Index 5: 'bus'
# - Index 7: 'truck'
