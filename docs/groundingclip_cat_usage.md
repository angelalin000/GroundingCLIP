# GroundingCLIP 快速上手

這份文件是給第一次接觸 GroundingCLIP 的使用者看的。
目標不是說明所有實作細節，而是讓你可以用最短路徑完成：

- 建立環境
- 準備資料
- 開始訓練
- 測試模型
- 做單張圖片 inference

如果你只想看主要命令，請先讀
[`../configs/groundingCLIP/README.md`](../configs/groundingCLIP/README.md)。

## 1. 你需要先準備什麼

建議先確認以下條件：

- 有一個可用的 CUDA GPU 環境
- 可以使用 `conda`
- repo 已經 clone 到本機

如果要在 Docker 中使用，可以直接使用 repo 內的
`setup_ngc_mmcv.sh` 進行環境安裝。

## 2. 建立環境

### 2.1 Docker 方式

```bash
docker run --gpus all -it --rm --shm-size=16g \
  -v $(pwd):/workspace -w /workspace \
  nvcr.io/nvidia/cuda:12.4.1-devel-ubuntu22.04 \
  bash setup_ngc_mmcv.sh
```

安裝完成後進入環境：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate mmdet
```

### 2.2 Conda 方式

如果你不使用 Docker，建議直接依照 repo 內的
`openmmlab.yml` 建立完整 Conda 環境：

```bash
conda env create -f openmmlab.yml
conda activate openmmlab
```

`openmmlab.yml` 已經包含這個專案常用的主要相依套件，會比手動安裝
更穩定。

如果你在建立 `openmmlab.yml` 環境後遇到 `mmcv` 與顯卡 / CUDA 編譯環境
不相容的問題，建議改成手動安裝對應的 `mmcv` 版本。可參考 MMCV 官方文件：
<https://mmcv.readthedocs.io/en/latest/get_started/build.html>

依照官方文件，手動安裝前請先確認：

- PyTorch 已能正常 import
- `nvcc --version` 可正常輸出
- `gcc --version` 符合需求
- 必要時設定 `CUDA_HOME` 與 `TORCH_CUDA_ARCH_LIST`

## 3. 準備資料集

如果你是第一次嘗試 GroundingCLIP，建議先用 cat dataset。

```bash
wget https://download.openmmlab.com/mmyolo/data/cat_dataset.zip
unzip cat_dataset.zip -d data/cat/
```

下載完成後，至少要有：

```text
data/cat/
├── annotations/
│   ├── trainval.json
│   └── test.json
└── images/
```

## 4. 如果你要換成自己的資料集

GroundingCLIP 最容易上手的方式，是把自己的資料整理成 COCO detection
格式。

建議結構：

```text
data/your_dataset/
├── images/
└── annotations/
    ├── train.json
    └── val.json
```

標註檔要包含：

- `images`
- `annotations`
- `categories`

其中 bbox 必須是 COCO 的 `[x, y, width, height]`。

最小範例如下：

```json
{
  "images": [
    {"id": 1, "file_name": "000001.jpg", "width": 1280, "height": 720}
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [100, 120, 320, 240],
      "area": 76800,
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 1, "name": "cat"},
    {"id": 2, "name": "dog"}
  ]
}
```

如果你已經有 cat config，最簡單的方法是先複製
`configs/groundingCLIP/swin-t_clip-large_1x_cat.py`，再修改：

- `data_root`
- `class_name`
- `metainfo`
- `train_dataloader.dataset.ann_file`
- `val_dataloader.dataset.ann_file`
- `data_prefix`
- `model.bbox_head.num_classes`

## 5. 使用的教學設定檔

本文件使用：

```bash
configs/groundingCLIP/swin-t_clip-large_1x_cat.py
```

這個 config 代表：

- 類別只有 `cat`
- 訓練資料用 `trainval.json`
- 測試資料用 `test.json`
- 總共訓練 20 個 epochs
- 使用 `openai/clip-vit-large-patch14`
- 從 GroundingDINO Swin-T 預訓練權重初始化

第一次 train / test / inference 時，通常會下載：

- GroundingDINO 預訓練權重
- Hugging Face 的 CLIP 模型

## 6. 開始訓練

### 8 卡訓練

```bash
bash tools/dist_train.sh \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  8 \
  --work-dir work_dirs/groundingclip_cat
```

### 單卡訓練

```bash
python tools/train.py \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  --work-dir work_dirs/groundingclip_cat_1gpu
```

## 7. 測試模型

```bash
python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  work_dirs/groundingclip_cat/best_coco_bbox_mAP_epoch_16.pth
```

如果你的最佳 checkpoint 不是 `epoch_16`，請改成實際輸出的檔名。

## 8. 做 inference

### 使用 GroundingCLIP 專用腳本

```bash
python tools/inference_groundingclip.py \
  data/cat/images/IMG_20211205_120756.jpg \
  --config configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  --weights work_dirs/groundingclip_cat/best_coco_bbox_mAP_epoch_16.pth \
  --texts 'cat' \
  --device cuda:0 \
  --out-dir outputs/cat_infer
```

### 使用 `demo/image_demo.py`

```bash
python demo/image_demo.py \
  data/cat/images/IMG_20211205_120756.jpg \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  --weights work_dirs/groundingclip_cat/best_coco_bbox_mAP_epoch_16.pth \
  --texts 'cat .' \
  -c \
  --out-dir outputs/cat_demo
```

## 9. 第一次使用常見問題

### 權重下載失敗

- 請確認可以連到 OpenMMLab 與 Hugging Face
- 若在離線環境，請改成本地模型路徑

### 找不到資料集

請確認這些路徑存在：

- `data/cat/images/`
- `data/cat/annotations/trainval.json`
- `data/cat/annotations/test.json`

### 找不到 checkpoint

請確認你使用的是實際訓練輸出的：

- `epoch_*.pth`
- `best_coco_bbox_mAP_epoch_*.pth`

### 記憶體不足

- 先改用單卡訓練
- 視需要調小 batch size
