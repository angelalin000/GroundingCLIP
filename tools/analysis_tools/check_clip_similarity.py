"""
Analyze CLIP text embedding similarity between full car names and brand names.
This script helps understand why inference on brand names might differ from
training on full 196-class names.
"""
import torch
from transformers import CLIPProcessor, CLIPModel
import numpy as np
from itertools import combinations

# Load CLIP model (CLIP-large)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
model.eval()

# Define test cases
full_names = [
    "a photo of a Audi RS 4 Convertible 2008",
    "a photo of a Audi R8 Coupe 2012",
    "a photo of a Audi TTS Coupe 2012",
    "a photo of a BMW 1 Series Coupe 2012",
    "a photo of a BMW 3 Series Sedan 2012",
    "a photo of a BMW M3 Coupe 2012",
]

brand_names = [
    "a photo of a Audi",
    "a photo of a BMW",
]

all_texts = full_names + brand_names

print("=" * 80)
print("CLIP Text Embedding Similarity Analysis")
print("=" * 80)

# Encode all texts
with torch.no_grad():
    inputs = processor(text=all_texts, return_tensors="pt", padding=True).to(device)
    text_features = model.get_text_features(**inputs)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

# Compute similarity matrix
similarity = (text_features @ text_features.T).cpu().numpy()

# Print similarity between brand names and corresponding full names
print("\n1. Similarity between BRAND and FULL names:")
print("-" * 60)

audi_brand_idx = all_texts.index("a photo of a Audi")
bmw_brand_idx = all_texts.index("a photo of a BMW")

for i, name in enumerate(full_names):
    if "Audi" in name:
        sim = similarity[i, audi_brand_idx]
        print(f"  {name}")
        print(f"    vs 'a photo of a Audi': {sim:.4f}")
    elif "BMW" in name:
        sim = similarity[i, bmw_brand_idx]
        print(f"  {name}")
        print(f"    vs 'a photo of a BMW' : {sim:.4f}")
    print()

# Print similarity between same-brand full names
print("\n2. Similarity between SAME-BRAND full names:")
print("-" * 60)

# Audi cars
audi_indices = [i for i, name in enumerate(full_names) if "Audi" in name]
print("  Audi full names vs each other:")
for i, j in combinations(audi_indices, 2):
    sim = similarity[i, j]
    print(f"    {full_names[i].replace('a photo of a ', '')} <-> {full_names[j].replace('a photo of a ', '')}: {sim:.4f}")

# BMW cars
bmw_indices = [i for i, name in enumerate(full_names) if "BMW" in name]
print("\n  BMW full names vs each other:")
for i, j in combinations(bmw_indices, 2):
    sim = similarity[i, j]
    print(f"    {full_names[i].replace('a photo of a ', '')} <-> {full_names[j].replace('a photo of a ', '')}: {sim:.4f}")

# Print cross-brand similarity
print("\n3. Cross-brand similarity (Audi vs BMW full names):")
print("-" * 60)
for i in audi_indices[:2]:  # Just show first 2 Audis
    for j in bmw_indices[:2]:  # vs first 2 BMWs
        sim = similarity[i, j]
        print(f"  {full_names[i].replace('a photo of a ', '')} <-> {full_names[j].replace('a photo of a ', '')}: {sim:.4f}")

# Average similarities
print("\n" + "=" * 80)
print("SUMMARY:")
print("=" * 80)

avg_brand_full = np.mean([similarity[i, audi_brand_idx] for i in audi_indices] + 
                          [similarity[i, bmw_brand_idx] for i in bmw_indices])
avg_same_brand = np.mean([similarity[i, j] for i, j in combinations(audi_indices, 2)] +
                          [similarity[i, j] for i, j in combinations(bmw_indices, 2)])
avg_cross_brand = np.mean([similarity[i, j] for i in audi_indices for j in bmw_indices])

print(f"\n  Average 'Brand-to-FullName' similarity:    {avg_brand_full:.4f}")
print(f"  Average 'SameBrand FullName' similarity:   {avg_same_brand:.4f}")  
print(f"  Average 'CrossBrand FullName' similarity:  {avg_cross_brand:.4f}")

print("""
INTERPRETATION:
- If 'Brand-to-FullName' < 'SameBrand FullName', training on full names
  won't easily transfer to brand-only inference.
- The model learns to align visual features with SPECIFIC full-name embeddings,
  not with the brand component of those embeddings.
""")
