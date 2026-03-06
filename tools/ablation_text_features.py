"""Run ablation experiments on GroundingCLIP text feature processing.

Experiment 1 (--mode clip-eot):
    Skip encoder text processing entirely. Use projected CLIP EOT
    directly as class embeddings for classification.

Experiment 2 (--mode no-text-selfattn):
    Block text self-attention in encoder by using identity mask
    (each class only attends to itself, not to other classes).

Baseline (--mode baseline):
    Normal inference for comparison.

Usage:
    TEXTS="green car . red car . blue car . white car . brown car . yellow car"

    python tools/ablation_text_features.py image/color_car.jpg --mode baseline --texts "$TEXTS"
    python tools/ablation_text_features.py image/color_car.jpg --mode clip-eot --texts "$TEXTS"
    python tools/ablation_text_features.py image/color_car.jpg --mode no-text-selfattn --texts "$TEXTS"
"""
import argparse
import os
import types

import torch
from mmdet.apis import DetInferencer


# ──────────────────────────────────────────────────────────────────
# Monkey-patch functions for forward_encoder
# ──────────────────────────────────────────────────────────────────

def forward_encoder_clip_eot(self, feat, feat_mask, feat_pos,
                              spatial_shapes, level_start_index,
                              valid_ratios, text_dict):
    """Skip encoder text processing. Use projected CLIP EOT directly."""
    B = feat.size(0)
    memory_text_input = text_dict['embedded']
    text_token_mask = text_dict.get('masks')

    if memory_text_input.dim() == 2:
        C, D = memory_text_input.shape
        memory_text_input = memory_text_input.unsqueeze(0).expand(B, C, D)
    if text_token_mask is not None and text_token_mask.dim() == 1:
        text_token_mask = text_token_mask.unsqueeze(0).expand(B, -1)

    C = memory_text_input.size(1)
    text_self_attention_masks = torch.ones(
        B, C, C, dtype=torch.bool, device=memory_text_input.device)
    position_ids = torch.arange(
        C, device=memory_text_input.device).unsqueeze(0).expand(B, C)

    # Save original projected CLIP EOT BEFORE encoder modifies it
    saved_text = memory_text_input.clone()

    # Run encoder normally (visual features still need processing)
    memory, _ = self.encoder(
        query=feat,
        query_pos=feat_pos,
        key_padding_mask=feat_mask,
        spatial_shapes=spatial_shapes,
        level_start_index=level_start_index,
        valid_ratios=valid_ratios,
        memory_text=memory_text_input,
        text_attention_mask=~text_token_mask if text_token_mask is not None else None,
        position_ids=position_ids,
        text_self_attention_masks=text_self_attention_masks)

    # KEY: Use ORIGINAL projected CLIP EOT instead of encoder output
    return dict(
        memory=memory,
        memory_mask=feat_mask,
        spatial_shapes=spatial_shapes,
        memory_text=saved_text,
        text_token_mask=text_token_mask,
    )


def forward_encoder_no_text_selfattn(self, feat, feat_mask, feat_pos,
                                      spatial_shapes, level_start_index,
                                      valid_ratios, text_dict):
    """Block text self-attention: each class only attends to itself."""
    B = feat.size(0)
    memory_text_input = text_dict['embedded']
    text_token_mask = text_dict.get('masks')

    if memory_text_input.dim() == 2:
        C, D = memory_text_input.shape
        memory_text_input = memory_text_input.unsqueeze(0).expand(B, C, D)
    if text_token_mask is not None and text_token_mask.dim() == 1:
        text_token_mask = text_token_mask.unsqueeze(0).expand(B, -1)

    C = memory_text_input.size(1)
    # IDENTITY mask: each class only attends to itself
    text_self_attention_masks = torch.eye(
        C, dtype=torch.bool, device=memory_text_input.device
    ).unsqueeze(0).expand(B, C, C)

    position_ids = torch.arange(
        C, device=memory_text_input.device).unsqueeze(0).expand(B, C)

    memory, memory_text = self.encoder(
        query=feat,
        query_pos=feat_pos,
        key_padding_mask=feat_mask,
        spatial_shapes=spatial_shapes,
        level_start_index=level_start_index,
        valid_ratios=valid_ratios,
        memory_text=memory_text_input,
        text_attention_mask=~text_token_mask if text_token_mask is not None else None,
        position_ids=position_ids,
        text_self_attention_masks=text_self_attention_masks)

    return dict(
        memory=memory,
        memory_mask=feat_mask,
        spatial_shapes=spatial_shapes,
        memory_text=memory_text,
        text_token_mask=text_token_mask,
    )


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────

def run_experiment(args):
    print(f'\n{"="*60}')
    print(f'  Mode: {args.mode}')
    print(f'{"="*60}\n')

    # Parse and sort class names (same as inference_groundingclip.py)
    class_names = [t.strip() for t in args.texts.strip(' .').split('.')]
    class_names = [c for c in class_names if c]
    sorted_classes = sorted(class_names)
    sorted_text = ' . '.join(sorted_classes)
    print(f'Classes: {sorted_classes}')

    # Initialize inferencer
    inferencer = DetInferencer(
        model=args.config,
        weights=args.weights,
        device=args.device,
    )
    model = inferencer.model

    # Apply monkey-patch
    if args.mode == 'clip-eot':
        model.forward_encoder = types.MethodType(
            forward_encoder_clip_eot, model)
        print('[PATCH] Bypassing encoder text → using projected CLIP EOT')
    elif args.mode == 'no-text-selfattn':
        model.forward_encoder = types.MethodType(
            forward_encoder_no_text_selfattn, model)
        print('[PATCH] Blocking text self-attention → identity mask')
    elif args.mode == 'baseline':
        print('[BASELINE] No modifications')

    # Override dataset_meta
    model.dataset_meta['classes'] = sorted_classes
    inferencer.visualizer.dataset_meta['classes'] = sorted_classes

    # Run inference
    out_dir = os.path.join(args.out_dir, args.mode)
    result = inferencer(
        args.image,
        texts=sorted_text,
        custom_entities=True,
        pred_score_thr=args.score_thr,
        out_dir=out_dir,
        no_save_vis=False,
    )

    # Print results
    preds = result['predictions'][0]
    print(f'\nPredictions (score >= {args.score_thr}):')
    for i, (label, score, bbox) in enumerate(
            zip(preds['labels'], preds['scores'], preds['bboxes'])):
        name = sorted_classes[label] if label < len(sorted_classes) else f'cls_{label}'
        print(f'  [{i}] {name}: {score:.4f}  '
              f'bbox={[round(x, 1) for x in bbox]}')

    if not preds['labels']:
        print('  (no detections)')
    print(f'Total detections: {len(preds["labels"])}')
    print(f'Visualization saved to: {out_dir}')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', help='Image path')
    parser.add_argument('--mode', required=True,
                        choices=['baseline', 'clip-eot', 'no-text-selfattn'])
    parser.add_argument('--texts', required=True)
    parser.add_argument(
        '--config',
        default='configs/groundingCLIP/'
        'swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200COCOVal.py')
    parser.add_argument(
        '--weights',
        default='work_dirs_H200/'
        'swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200COCOVal/'
        'epoch_26.pth')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--score-thr', type=float, default=0.1)
    parser.add_argument('--out-dir', default='output_ablation')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_experiment(args)
