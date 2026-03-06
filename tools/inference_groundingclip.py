"""GroundingCLIP inference script with custom text prompts."""
import argparse
import os

import torch
from mmdet.apis import DetInferencer
from mmdet.evaluation.functional.class_names import lvis_classes


def parse_args():
    parser = argparse.ArgumentParser(description='GroundingCLIP Inference')
    parser.add_argument('img', help='Image file path')
    parser.add_argument(
        '--config',
        default='configs/groundingCLIP/'
        'swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200COCOVal.py',
        help='Config file path')
    parser.add_argument(
        '--weights',
        default='work_dirs_H200/'
        'swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200COCOVal/'
        'epoch_26.pth',
        help='Checkpoint file path')
    parser.add_argument(
        '--texts',
        default=' . '.join(lvis_classes()),
        help='Text prompts separated by " . "')
    parser.add_argument('--device', default='cuda:0', help='Device')
    parser.add_argument(
        '--score-thr', type=float, default=0.3,
        help='Score threshold for predictions')
    parser.add_argument(
        '--out-dir', default='outputs/', help='Output directory')
    return parser.parse_args()


def main():
    args = parse_args()

    assert os.path.exists(args.img), f'Image not found: {args.img}'
    assert os.path.exists(args.weights), f'Weights not found: {args.weights}'

    print(f'Config: {args.config}')
    print(f'Weights: {args.weights}')
    print(f'Image: {args.img}')
    print(f'Texts: {args.texts}')
    print(f'Score threshold: {args.score_thr}')

    # Parse class names from text prompt
    class_names = [t.strip() for t in args.texts.strip(' .').split('.')]
    class_names = [c for c in class_names if c]  # remove empty
    print(f'Input classes ({len(class_names)}): {class_names}')

    # Canonical sorting: sort alphabetically so results are order-invariant.
    # The model uses positional encoding on text features, so different input
    # orders produce different results. Sorting ensures deterministic output
    # regardless of user-provided order.
    sorted_classes = sorted(class_names)
    sorted_text = ' . '.join(sorted_classes)
    print(f'Sorted classes: {sorted_classes}')
    print(f'Sorted text prompt: "{sorted_text}"')

    # Initialize inferencer
    inferencer = DetInferencer(
        model=args.config,
        weights=args.weights,
        device=args.device,
    )

    # Override dataset_meta with sorted class names
    # so the visualizer uses them for label display
    inferencer.model.dataset_meta['classes'] = sorted_classes
    inferencer.visualizer.dataset_meta['classes'] = sorted_classes

    # Run inference with canonically sorted text
    result = inferencer(
        args.img,
        texts=sorted_text,
        custom_entities=True,
        pred_score_thr=args.score_thr,
        out_dir=args.out_dir,
        no_save_vis=False,
    )

    # Print results (map sorted indices back to class names)
    preds = result['predictions'][0]
    print(f'\n--- Results ---')
    print(f'Found {len(preds["labels"])} objects')

    for i, (label, score, bbox) in enumerate(
            zip(preds['labels'], preds['scores'], preds['bboxes'])):
        name = sorted_classes[label] if label < len(sorted_classes) else f'class_{label}'
        print(f'  [{i}] {name}: {score:.3f}  bbox={[round(x, 1) for x in bbox]}')

    print(f'\nVisualization saved to: {args.out_dir}')


if __name__ == '__main__':
    main()
