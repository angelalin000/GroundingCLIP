import torch

ckpt_path = "/home/u7418086/groundingCLIP/checkpoints/epoch_26.pth"

# ===== 1. Load checkpoint =====
ckpt = torch.load(ckpt_path, map_location="cpu")

# ===== 2. 取出 state_dict =====
if isinstance(ckpt, dict) and "model" in ckpt:
    state_dict = ckpt["model"]
    print("[Info] Using ckpt['model']")
else:
    state_dict = ckpt
    print("[Info] Using ckpt directly")

print("\n===== All Weights (first 50) =====")

# ===== 3. 印前 50 個權重 shape =====
for i, (k, v) in enumerate(state_dict.items()):
    if isinstance(v, torch.Tensor):
        print(f"{k:60s} {tuple(v.shape)}")
    if i > 50:
        break

# ===== 4. 自動偵測 classifier =====
print("\n===== Checking for fixed classifier =====")

found_classifier = False

for k, v in state_dict.items():
    if isinstance(v, torch.Tensor) and len(v.shape) == 2:
        num_classes = v.shape[0]

        # 你可以改這裡（例如 365 / 80 / 1203）
        if num_classes in [365, 80, 1203]:
            print(f"[FOUND] Possible classifier: {k} -> shape {tuple(v.shape)}")
            found_classifier = True

# ===== 5. 判斷結果 =====
print("\n===== RESULT =====")

if found_classifier:
    print("🔴 類型 B：固定 classifier（類別寫在權重裡）")
    print("👉 無法直接換成 14 類（Stanford Cars）")
else:
    print("🟢 類型 A：open-vocab（類別不是固定的）")
    print("👉 可以直接用 14 類 prompt")

# ===== 6. 額外檢查：是否有 text encoder =====
print("\n===== Checking text-related weights =====")

text_keys = [k for k in state_dict.keys() if "text" in k.lower() or "clip" in k.lower()]

if len(text_keys) > 0:
    print("🟢 有 text encoder（可能支援 open-vocab）")
    for k in text_keys[:10]:
        print("  ", k)
else:
    print("🔴 沒有明顯 text encoder（偏向固定 classifier）")