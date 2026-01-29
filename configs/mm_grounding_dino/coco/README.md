# GroundingDINO with CLIP Text Encoder on COCO

此配置使用 **CLIP-large** 作為文字編碼器，並使用 **RandomSamplingNegPos** 解決 CLIP 的 77 token 限制問題。

## 🔧 配置文件

- **`grounding_dino_swin-t_clip-large_scratch_16xb2_1x_coco_odvg.py`**
  - CLIP-large text encoder (768-dim, max_tokens=77)
  - Swin-T backbone (ImageNet pretrained)
  - 從頭訓練 (no GroundingDINO pretrained weights)
  - 使用 RandomSamplingNegPos 動態採樣類別
  - 24 epochs (2x standard scratch training)

## 📊 與標準 GroundingDINO 的差異

### 1. 文字編碼器

| 配置 | Text Encoder | Max Tokens | Hidden Dim |
|------|--------------|------------|------------|
| 標準 | BERT-base | 256+ | 768 |
| **本配置** | **CLIP-large** | **77** | **768** |

### 2. 數據處理

**標準方式（會造成問題）：**
```python
# 一次性編碼所有 80 個類別
text = "person . bicycle . car . ... . toothbrush"  # 177 tokens → 截斷至 77
```

**本配置（RandomSamplingNegPos）：**
```python
# 每張圖片動態採樣類別
# 例如：圖片包含 person, car, dog
text = "person . car . dog . bus . truck . ..."  # ~30-40 tokens，在 77 limit 內
```

### 3. 關鍵優勢

✅ **避免 token 截斷** - 每張圖片的 caption 都在 77 tokens 內
✅ **動態負樣本** - 隨機採樣 40 個負樣本類別，防止 overfitting
✅ **正樣本優先** - 確保圖片中實際出現的類別都有對應的 text embedding
✅ **正確的 contrastive learning** - 使用 `log_scale='auto'` 和 `bias=True`

## 🚀 使用方法

### 步驟 1: 準備數據集

確保 COCO 數據集已下載並轉換為 ODVG 格式：

```bash
# 1. 檢查數據集結構
ls data/coco/
# 應包含：
# - train2017/
# - val2017/
# - annotations/instances_train2017.json
# - annotations/instances_val2017.json

# 2. 轉換為 ODVG 格式（已完成）
✓ data/coco/annotations/instances_train2017_od.json
✓ data/coco/annotations/instances_val2017_od.json
✓ data/coco/annotations/coco_label_map.json
✓ data/coco/annotations/coco2017_label_map.json
```

### 步驟 2: 驗證配置

```bash
# 打印配置文件
python tools/misc/print_config.py \
    configs/mm_grounding_dino/coco/grounding_dino_swin-t_clip-large_scratch_16xb2_1x_coco_odvg.py

# 測試數據加載（quick test）
python tools/train.py \
    configs/mm_grounding_dino/coco/grounding_dino_swin-t_clip-large_scratch_16xb2_1x_coco_odvg.py \
    --work-dir temp_test \
    --cfg-options max_epochs=1 train_dataloader.num_workers=0
```

### 步驟 3: 開始訓練

**單 GPU 訓練：**
```bash
python tools/train.py \
    configs/mm_grounding_dino/coco/grounding_dino_swin-t_clip-large_scratch_16xb2_1x_coco_odvg.py \
    --work-dir work_dirs/grounding_dino_swin-t_clip-large_odvg_coco \
    --amp  # 啟用混合精度訓練
```

**多 GPU 訓練（推薦）：**
```bash
# 使用 16 GPUs
bash tools/dist_train.sh \
    configs/mm_grounding_dino/coco/grounding_dino_swin-t_clip-large_scratch_16xb2_1x_coco_odvg.py \
    16 \
    --work-dir work_dirs/grounding_dino_swin-t_clip-large_odvg_coco \
    --amp
```

**使用 slurm（如果有集群）：**
```bash
GPUS=16 bash tools/slurm_train.sh \
    YOUR_PARTITION \
    grounding_dino_clip \
    configs/mm_grounding_dino/coco/grounding_dino_swin-t_clip-large_scratch_16xb2_1x_coco_odvg.py \
    --work-dir work_dirs/grounding_dino_swin-t_clip-large_odvg_coco \
    --amp
```

### 步驟 4: 評估模型

```bash
# 單 GPU 評估
python tools/test.py \
    configs/mm_grounding_dino/coco/grounding_dino_swin-t_clip-large_scratch_16xb2_1x_coco_odvg.py \
    work_dirs/grounding_dino_swin-t_clip-large_odvg_coco/epoch_24.pth \
    --show-dir results/

# 多 GPU 評估
bash tools/dist_test.sh \
    configs/mm_grounding_dino/coco/grounding_dino_swin-t_clip-large_scratch_16xb2_1x_coco_odvg.py \
    work_dirs/grounding_dino_swin-t_clip-large_odvg_coco/epoch_24.pth \
    8
```

## 📈 預期結果

基於對 token 截斷問題的分析，使用 RandomSamplingNegPos 後預期：

- **消除 loss 爆炸** - 不會再出現 1000+ 的 classification loss
- **穩定訓練** - Gradient norm 應該穩定在合理範圍
- **接近 BERT 性能** - 預期 mAP 接近 BERT 的 48.9%

### 與之前 CLIP 配置的對比

| 配置 | Token處理 | Loss穩定性 | 預期 mAP |
|------|----------|-----------|----------|
| 舊配置 | 截斷至77 (丟失56%類別) | ❌ 爆炸 | 22.8% |
| **本配置** | **動態採樣** | **✅ 穩定** | **~45-48%** |

## 🔍 關鍵技術細節

### RandomSamplingNegPos 工作原理

```python
# 在 train_pipeline 中
dict(
    type='RandomSamplingNegPos',
    tokenizer_name='openai/clip-vit-large-patch14',
    num_sample_negative=40,  # 負樣本數量（BERT用85，CLIP用40）
    max_tokens=75,  # CLIP's 77 limit - 2 for BOS/EOS tokens
    label_map_file='data/coco/annotations/coco_label_map.json'
)
```

**流程：**
1. 讀取圖片的 GT labels（例如：person, car, dog）
2. 優先添加這些正樣本類別到 caption
3. 隨機採樣 40 個負樣本類別
4. 檢查 tokenization 是否超過 75 tokens（為 CLIP 的 BOS/EOS 留 2 個位置）
5. 如果超過，移除對應的 boxes（而非盲目截斷）

**重要：** `max_tokens=75` 而非 77，因為 CLIP tokenizer 會自動添加 BOS (beginning of sequence) 和 EOS (end of sequence) tokens，實際 tokenization 結果會是 75 + 2 = 77 tokens。

### Test Config - Chunked Inference（關鍵！）

```python
test_cfg=dict(
    max_per_img=300,
    chunked_size=40  # ✅ 關鍵配置！測試時將80個類別分成2個chunks
)
```

**為什麼需要chunking？**

訓練時：
- RandomSamplingNegPos 動態採樣部分類別（正類 + 40個負類）
- 每張圖的text caption不同，但都在75 token限制內

測試時：
- Dataset返回所有80個COCO類別
- 如果一次性編碼需要177 tokens → 遠超CLIP的75限制
- **chunked_size=40** 自動將80個類別分成2個chunks
  - Chunk 1: classes 0-39
  - Chunk 2: classes 40-79
- 每個chunk獨立推理，最後合併結果

### Contrastive Config 修正

```python
bbox_head=dict(
    contrastive_cfg=dict(
        max_text_len=77,      # CLIP's maximum sequence length
        log_scale='auto',     # ✅ 可學習的溫度參數（之前是0.0）
        bias=True             # ✅ 啟用 bias（之前是False）
    )
)
```

## 📝 重要注意事項

### 1. Label Map 文件

確保使用正確的 label map：
```bash
data/coco/annotations/coco_label_map.json  # ID 0-79 對應類別名稱
```

### 2. ODVG 數據格式

訓練集必須使用 ODVG 格式（`instances_train2017_od.json`），驗證集可以使用標準 COCO 格式。

### 3. 內存和顯存

- **顯存需求**: ~11-12 GB per GPU (batch_size=2, Swin-T + CLIP-large)
- **建議**: 使用 `--amp` 啟用混合精度訓練減少顯存使用

### 4. 訓練時間

- 單 GPU: ~7-8 days (不推薦)
- 16 GPUs: ~12-14 hours per epoch，總共 ~12-16 days
- 建議使用多 GPU 分布式訓練

## 🐛 故障排除

### 問題 1: "FileNotFoundError: coco_label_map.json"

**解決方案：**
```bash
# 確保 label map 存在
ls data/coco/annotations/coco_label_map.json

# 如果不存在，重新生成
python tools/dataset_converters/coco2odvg.py \
    data/coco/annotations/instances_train2017.json \
    --dataset coco
```

### 問題 2: "KeyError: 'ODVGDataset'"

**解決方案：**
```bash
# 確保已安裝最新的 mmdetection
pip install -e .

# 檢查 ODVGDataset 是否已註冊
python -c "from mmdet.datasets import ODVGDataset; print('OK')"
```

### 問題 3: Loss 仍然不穩定

**檢查：**
1. 確認使用了 ODVG 格式數據集
2. 確認 `RandomSamplingNegPos` 在 pipeline 中
3. 檢查 `contrastive_cfg` 設置是否正確

## 📚 相關文檔

- [GroundingDINO 原始論文](https://arxiv.org/abs/2303.05499)
- [CLIP 論文](https://arxiv.org/abs/2103.00020)
- [MMDetection 文檔](https://mmdetection.readthedocs.io/)
- [ODVG 數據格式說明](https://github.com/open-mmlab/mmdetection/blob/main/docs/en/user_guides/dataset_prepare.md)

## 🎯 下一步

訓練完成後，可以：

1. **與 BERT 對比**: 訓練相同配置但使用 BERT 的模型進行對比
2. **嘗試 CLIP-base**: 測試 CLIP-base（512-dim）是否更容易訓練
3. **調整負樣本數量**: 嘗試 `num_sample_negative=30/50` 看效果
4. **Fine-tuning**: 如果結果不錯，可以使用預訓練權重 fine-tune
