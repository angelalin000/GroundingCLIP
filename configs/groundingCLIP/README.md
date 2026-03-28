# GroundingCLIP 使用教學

本文件只保留 GroundingCLIP 的實際使用方式，示範如何以
`cat dataset` 完成資料準備、訓練、測試與單張圖片推論。

本文使用的設定檔為
`configs/groundingCLIP/swin-t_clip-large_1x_cat.py`。
更完整的新手說明，請參考
[`../../docs/groundingclip_cat_usage.md`](../../docs/groundingclip_cat_usage.md)。

## 1. 環境準備

如果要在 Docker 中使用，建議直接使用 `setup_ngc_mmcv.sh` 建立環境。

在 repo 根目錄執行：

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

如果你不是在 Docker 中使用，建議直接依照 repo 內的
`openmmlab.yml` 建立完整 Conda 環境：

```bash
conda env create -f openmmlab.yml
conda activate openmmlab
```

如果你在建立 `openmmlab.yml` 環境後遇到 `mmcv` 與顯卡 / CUDA 編譯環境
不相容的問題，建議改成手動安裝對應的 `mmcv` 版本。可參考 MMCV 官方文件：
<https://mmcv.readthedocs.io/en/latest/get_started/build.html>

## 2. 準備 cat dataset

`cat dataset` 的準備方式沿用
[`../grounding_dino/README.md`](../grounding_dino/README.md)
中的 custom dataset 教學。

在 repo 根目錄執行：

```bash
wget https://download.openmmlab.com/mmyolo/data/cat_dataset.zip
unzip cat_dataset.zip -d data/cat/
```

完成後，資料結構應至少包含：

```text
data/cat/
├── annotations/
│   ├── trainval.json
│   └── test.json
└── images/
```

## 3. 如果要訓練自己的資料集，格式要怎麼準備

GroundingCLIP 最簡單的做法是將資料集整理成 `COCO detection`
格式。建議目錄結構如下：

```text
data/your_dataset/
├── images/
│   ├── 000001.jpg
│   ├── 000002.jpg
│   └── ...
└── annotations/
    ├── train.json
    └── val.json
```

`train.json` / `val.json` 需要包含 COCO 標註常用欄位：

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "000001.jpg",
      "width": 1280,
      "height": 720
    }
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
    {
      "id": 1,
      "name": "cat"
    },
    {
      "id": 2,
      "name": "dog"
    }
  ]
}
```

注意事項：

- `bbox` 要使用 COCO 格式的 `[x, y, width, height]`
- `image_id` 要能對應到 `images[].id`
- `category_id` 要能對應到 `categories[].id`
- `file_name` 要能在 `images/` 目錄中找到實際圖片
- 類別名稱要和 config 中的 `metainfo/classes` 一致

如果你要套用自己的資料集，通常要從
`configs/groundingCLIP/swin-t_clip-large_1x_cat.py` 複製一份新 config，
並至少修改：

- `data_root='data/your_dataset/'`
- `class_name=('class1', 'class2', ...)`
- `metainfo=dict(classes=class_name, palette=[...])`
- `train_dataloader.dataset.ann_file='annotations/train.json'`
- `val_dataloader.dataset.ann_file='annotations/val.json'`
- `data_prefix=dict(img='images/')`
- `model.bbox_head.num_classes=len(class_name)`

## 4. 使用的設定檔

本教學使用：

```bash
configs/groundingCLIP/swin-t_clip-large_1x_cat.py
```

這個設定檔的重點如下：

- 類別只有一個：`cat`
- 訓練資料：`data/cat/annotations/trainval.json`
- 測試資料：`data/cat/annotations/test.json`
- 訓練週期：`20 epochs`
- 文字編碼器：`openai/clip-vit-large-patch14`
- 初始化權重：GroundingDINO Swin-T 預訓練模型

首次訓練時，程式會下載：

- OpenMMLab 的 GroundingDINO 預訓練權重
- Hugging Face 的 CLIP 權重

如果無法連外下載，請改用本地權重路徑，詳細說明見
[`../../docs/groundingclip_cat_usage.md`](../../docs/groundingclip_cat_usage.md)。

### 補充：Objects365 v1 預訓練權重的使用方式

如果你要使用 Objects365 v1 訓練好的權重，請務必搭配對應的 config：
`configs/groundingCLIP/swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200COCOVal.py`。

權重檔不一定會放在固定位置，實際路徑要看你自己存放在哪裡。
建議可以集中放在 `checkpoints/` 目錄下，並在使用時明確指定路徑。

也就是說，checkpoint 和 config 必須成對使用，不要直接拿 Objects365
的 checkpoint 去搭配 cat dataset 的
`configs/groundingCLIP/swin-t_clip-large_1x_cat.py`。

例如你把權重放在：
`checkpoints/groundingclip_obj365_epoch_26.pth`
就可以這樣測試：

```bash
python tools/test.py \
  configs/groundingCLIP/swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200COCOVal.py \
  checkpoints/groundingclip_obj365_epoch_26.pth
```

或做單張圖片 inference：

```bash
python tools/inference_groundingclip.py \
  data/coco/val2017/000000482319.jpg \
  --config configs/groundingCLIP/swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200COCOVal.py \
  --weights checkpoints/groundingclip_obj365_epoch_26.pth \
  --texts 'person . car . bicycle' \
  --device cuda:0 \
  --out-dir outputs/o365_pretrain_demo
```

## 5. 開始訓練

### 5.1 多卡訓練

若你有 8 張 GPU，可直接使用：

```bash
bash tools/dist_train.sh \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  8 \
  --work-dir work_dirs/groundingclip_cat
```

### 5.2 單卡訓練

若你只有 1 張 GPU，建議使用：

```bash
python tools/train.py \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  --work-dir work_dirs/groundingclip_cat_1gpu \
  --amp \
  --auto-scale-lr
```

訓練輸出會保存在 `work_dirs/...`。常用的 checkpoint 包括：

- `epoch_*.pth`
- `best_coco_bbox_mAP_epoch_*.pth`

## 6. 模型測試

完成訓練後，可以用最佳 checkpoint 在 `test.json` 上評估：

```bash
python tools/test.py \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  work_dirs/groundingclip_cat/best_coco_bbox_mAP_epoch_16.pth
```

如果你使用的是單卡訓練目錄，請把 checkpoint 路徑換成實際輸出的檔案。

## 7. 單張圖片 inference

GroundingCLIP 專用推論腳本如下：

```bash
python tools/inference_groundingclip.py \
  data/cat/images/IMG_20211205_120756.jpg \
  --config configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  --weights work_dirs/groundingclip_cat/best_coco_bbox_mAP_epoch_16.pth \
  --texts 'cat' \
  --device cuda:0 \
  --out-dir outputs/cat_infer
```

說明：

- `--texts` 使用類別名稱即可，單類別可直接寫 `cat`
- 若有多個類別，可使用 `class_a . class_b . class_c` 的格式
- 視覺化結果會輸出到 `outputs/cat_infer`

## 8. 使用 image_demo.py 推論

如果你想使用 MMDetection 內建 demo，也可以執行：

```bash
python demo/image_demo.py \
  data/cat/images/IMG_20211205_120756.jpg \
  configs/groundingCLIP/swin-t_clip-large_1x_cat.py \
  --weights work_dirs/groundingclip_cat/best_coco_bbox_mAP_epoch_16.pth \
  --texts 'cat .' \
  -c \
  --out-dir outputs/cat_demo
```

## 9. 常見問題

### 權重下載失敗

- 請確認可以連到 OpenMMLab 與 Hugging Face
- 若在離線環境，請先手動下載權重，再修改 config 內的模型路徑

### 找不到資料集

請確認以下路徑存在：

- `data/cat/images/`
- `data/cat/annotations/trainval.json`
- `data/cat/annotations/test.json`

### 找不到 checkpoint

請先完成訓練，或將 README 中的 checkpoint 路徑改成你實際輸出的檔案。

### 想看更完整的新手說明

請參考
[`../../docs/groundingclip_cat_usage.md`](../../docs/groundingclip_cat_usage.md)。
