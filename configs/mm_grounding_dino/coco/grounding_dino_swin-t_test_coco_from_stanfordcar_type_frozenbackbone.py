"""
測試配置：使用 Stanford Car Type (14類) Frozen Backbone 訓練的 GroundingDINO 模型在 COCO 資料集上測試
目的：評估凍結 Backbone 訓練的模型從車輛類型識別（14類）泛化到通用物件檢測（80類）的能力

訓練資訊：
- 訓練類別：14 個車輛類型
  * Base Classes (8): SUV, Sedan, Coupe, Hatchback, Convertible, Wagon, Van, Minivan
  * Novel Classes (6): CrewCab, ExtendedCab, RegularCab, SuperCab, QuadCab, ClubCab
- 訓練方式：Open Vocabulary Detection with Frozen Backbone
- Backbone 設置：frozen_stages=3 (凍結所有 backbone stages)
- 訓練 epochs：20
- 最佳權重：best_coco_bbox_mAP_epoch_11.pth
- 權重路徑：work_dirs/grounding_dino_swin-t_finetune_16xb4_1x_stanfordcarType_frozenImgBackbone/

實驗目的：
對比凍結 Backbone vs 未凍結 Backbone 對 COCO 泛化能力的影響

使用方法：
python tools/test.py \
    configs/mm_grounding_dino/coco/grounding_dino_swin-t_test_coco_from_stanfordcar_type_frozenbackbone.py \
    work_dirs/grounding_dino_swin-t_finetune_16xb4_1x_stanfordcarType_frozenImgBackbone/best_coco_bbox_mAP_epoch_11.pth \
    --work-dir experiments/work_dirs/StanfordCarType_frozenbackbone_test_on_COCO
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
# 注意：保持 GroundingDINO 的 Open Vocabulary 特性
# 不修改 num_classes，保持 256 維度
model = dict(
    backbone=dict(
        frozen_stages=3,  # 保持與訓練時相同的 frozen 設置
    ),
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
# 實驗對比分析：
#
# 1. Frozen Backbone (本配置)
#    - 訓練時凍結 backbone，只訓練 neck 和 head
#    - 保留 pretrain 的視覺特徵提取能力
#    - 預期：泛化能力強，因為 backbone 未被車輛數據過度擬合
#
# 2. Unfrozen Backbone (原始 Type 配置)
#    - 訓練時更新整個網絡
#    - 可能過度擬合到車輛領域
#    - 已知結果：mAP 50.4%
#
# 對比重點：
# - Frozen vs Unfrozen 對 COCO 泛化的影響
# - 車輛相關類別 (car, bus, truck, motorcycle) 的表現差異
# - 非車輛類別的泛化能力比較
#
# 預期假設：
# - Frozen Backbone 可能在 COCO 上表現更好（保留通用視覺特徵）
# - 或者相近（因為 neck 和 head 已經足夠強大）
