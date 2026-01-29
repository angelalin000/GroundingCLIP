#!/bin/bash
# Quick test script for GroundingDINO + CLIP + RandomSamplingNegPos config

set -e  # Exit on error

echo "========================================="
echo "Quick Test: GroundingDINO + CLIP + ODVG"
echo "========================================="
echo ""

CONFIG="configs/mm_grounding_dino/coco/grounding_dino_swin-t_clip-large_scratch_16xb2_1x_coco_odvg.py"

# Step 1: Verify config loads
echo "Step 1: Verifying config loads correctly..."
python tools/misc/print_config.py ${CONFIG} > /dev/null 2>&1
if [ $? -eq 0 ]; then
    echo "✓ Config loads successfully"
else
    echo "✗ Config failed to load"
    exit 1
fi
echo ""

# Step 2: Check required files
echo "Step 2: Checking required files..."
FILES=(
    "data/coco/annotations/instances_train2017_od.json"
    "data/coco/annotations/coco_label_map.json"
    "data/coco/annotations/instances_val2017.json"
)

for file in "${FILES[@]}"; do
    if [ -f "$file" ]; then
        echo "✓ $file exists"
    else
        echo "✗ $file missing!"
        exit 1
    fi
done
echo ""

# Step 3: Quick training test (1 epoch, minimal data)
echo "Step 3: Running quick training test (1 epoch)..."
echo "This will test:"
echo "  - Data loading"
echo "  - RandomSamplingNegPos transform"
echo "  - Model forward/backward"
echo "  - Loss computation"
echo ""

python tools/train.py ${CONFIG} \
    --work-dir temp_quick_test \
    --cfg-options \
        max_epochs=1 \
        train_dataloader.num_workers=0 \
        train_cfg.val_interval=1000 \
        default_hooks.logger.interval=10

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Quick test passed!"
    echo ""
    echo "Next steps:"
    echo "  1. Review temp_quick_test/ directory for logs"
    echo "  2. Check that losses are stable (no explosions)"
    echo "  3. Start full training if everything looks good"
    echo ""
    echo "Full training command:"
    echo "  bash tools/dist_train.sh ${CONFIG} 16 --amp"
else
    echo "✗ Quick test failed!"
    echo "Please check the error messages above"
    exit 1
fi

# Cleanup
echo "Cleaning up temp files..."
rm -rf temp_quick_test
echo "✓ Done"
