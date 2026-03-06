"""Diagnose text feature discriminability at each pipeline stage.

This script measures cosine similarity between class embeddings at:
1. Raw CLIP EOT embeddings (before any projection)
2. After text_feat_map (512→256 projection)
3. After each encoder layer (fusion + text_self_attn)
4. Final encoder output (what the classification head actually sees)

Also compares with training classes (single-word, semantically different)
to show the contrast.

Usage:
    python tools/diagnose_text_features.py image/color_car.jpg
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from mmdet.apis import init_detector
from mmdet.models.layers.transformer.utils import get_text_sine_pos_embed


def cosine_sim_matrix(feats):
    """Compute pairwise cosine similarity matrix. feats: [N, D]"""
    feats_norm = F.normalize(feats.float(), p=2, dim=-1)
    return (feats_norm @ feats_norm.T).cpu().numpy()


def print_sim_matrix(sim_matrix, labels, title):
    """Pretty print a similarity matrix."""
    n = len(labels)
    max_label = max(len(l) for l in labels)

    print(f'\n{"="*60}')
    print(f'  {title}')
    print(f'{"="*60}')

    # Header
    header = ' ' * (max_label + 2)
    for l in labels:
        header += f'{l[:8]:>9s}'
    print(header)

    # Rows
    for i in range(n):
        row = f'{labels[i]:<{max_label}s}  '
        for j in range(n):
            val = sim_matrix[i, j]
            if i == j:
                row += f'  {"1.000":>6s}'
            else:
                row += f'  {val:>6.4f}'
        print(row)

    # Stats (off-diagonal)
    mask = ~np.eye(n, dtype=bool)
    off_diag = sim_matrix[mask]
    print(f'\n  Off-diagonal stats: '
          f'mean={off_diag.mean():.4f}, '
          f'std={off_diag.std():.4f}, '
          f'min={off_diag.min():.4f}, '
          f'max={off_diag.max():.4f}')


def diagnose(args):
    # ── 1. Load model ──
    model = init_detector(args.config, args.weights, device=args.device)
    model.eval()

    # ── 2. Define test class sets ──
    color_classes = [
        'blue car', 'brown car', 'green car',
        'red car', 'white car', 'yellow car'
    ]
    # Training-like classes (semantically diverse, single words)
    training_classes = ['person', 'car', 'bicycle', 'dog', 'chair', 'bottle']

    for class_set, set_name in [
        (color_classes, 'COLOR CARS (inference)'),
        (training_classes, 'TRAINING-LIKE (diverse)')
    ]:
        print(f'\n\n{"#"*70}')
        print(f'#  Class Set: {set_name}')
        print(f'#  Classes: {class_set}')
        print(f'{"#"*70}')

        with torch.no_grad():
            # ── Stage 0: Raw CLIP EOT embeddings ──
            text_dict = model.language_model(class_set)
            clip_eot = text_dict['embedded'].clone()  # [C, hidden_dim]
            sim_0 = cosine_sim_matrix(clip_eot)
            print_sim_matrix(sim_0, class_set,
                             'Stage 0: Raw CLIP EOT (before text_feat_map)')

            # ── Stage 1: After text_feat_map ──
            projected = model.text_feat_map(clip_eot)  # [C, 256]
            sim_1 = cosine_sim_matrix(projected)
            print_sim_matrix(sim_1, class_set,
                             'Stage 1: After text_feat_map (512→256)')

            # ── Stage 2-N: Through each encoder layer ──
            # We need to run the encoder manually, layer by layer
            # First, prepare image features using the model's own pipeline
            from mmdet.structures import DetDataSample
            from mmengine.structures import InstanceData
            import mmcv

            img = mmcv.imread(args.image)
            h, w = img.shape[:2]
            scale = min(1333 / max(h, w), 800 / min(h, w))
            new_h, new_w = int(h * scale), int(w * scale)

            from torchvision import transforms
            img_tensor = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((new_h, new_w)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225])
            ])(img).unsqueeze(0).to(args.device)

            # Extract visual features
            visual_feats = model.extract_feat(img_tensor)

            # Create batch_data_samples for pre_transformer
            data_sample = DetDataSample()
            data_sample.set_metainfo({
                'batch_input_shape': (new_h, new_w),
                'img_shape': (new_h, new_w),
            })
            batch_data_samples = [data_sample]

            # Prepare for encoder
            encoder_inputs_dict, decoder_inputs_dict = model.pre_transformer(
                visual_feats, batch_data_samples)

            feat = encoder_inputs_dict['feat']
            feat_mask = encoder_inputs_dict['feat_mask']
            feat_pos = encoder_inputs_dict['feat_pos']
            spatial_shapes = encoder_inputs_dict['spatial_shapes']
            level_start_index = encoder_inputs_dict['level_start_index']
            valid_ratios = encoder_inputs_dict['valid_ratios']

            # Prepare text inputs for encoder
            B = feat.size(0)
            C = len(class_set)
            D = projected.shape[-1]
            memory_text = projected.unsqueeze(0).expand(B, C, D).clone()
            text_token_mask = torch.ones(
                B, C, dtype=torch.bool, device=feat.device)
            text_self_attention_masks = torch.ones(
                B, C, C, dtype=torch.bool, device=feat.device)
            position_ids = torch.arange(
                C, device=feat.device).unsqueeze(0).expand(B, C)

            # Generate pos_text
            pos_text = get_text_sine_pos_embed(
                position_ids[..., None].float(),
                num_pos_feats=256, exchange_xy=False)

            # Get encoder reference points
            reference_points = model.encoder.get_encoder_reference_points(
                spatial_shapes, valid_ratios, device=feat.device)

            text_attention_mask = ~text_token_mask

            # ── Run encoder layer by layer ──
            output = feat
            for layer_id in range(len(model.encoder.layers)):
                # Fusion layer
                if model.encoder.fusion_layers:
                    output, memory_text = model.encoder.fusion_layers[layer_id](
                        visual_feature=output,
                        lang_feature=memory_text,
                        attention_mask_v=feat_mask,
                        attention_mask_l=text_attention_mask,
                    )

                    sim_fusion = cosine_sim_matrix(memory_text[0])
                    print_sim_matrix(
                        sim_fusion, class_set,
                        f'Stage 2.{layer_id}a: After fusion_layer[{layer_id}]')

                # Text self-attention layer
                if model.encoder.text_layers:
                    text_num_heads = model.encoder.text_layers[
                        layer_id].self_attn_cfg.num_heads
                    memory_text = model.encoder.text_layers[layer_id](
                        query=memory_text,
                        query_pos=pos_text,
                        attn_mask=~text_self_attention_masks.repeat(
                            text_num_heads, 1, 1),
                        key_padding_mask=None,
                    )

                    sim_text = cosine_sim_matrix(memory_text[0])
                    print_sim_matrix(
                        sim_text, class_set,
                        f'Stage 2.{layer_id}b: After text_layer[{layer_id}]')

                # Visual encoder layer
                output = model.encoder.layers[layer_id](
                    query=output,
                    query_pos=feat_pos,
                    reference_points=reference_points,
                    spatial_shapes=spatial_shapes,
                    level_start_index=level_start_index,
                    key_padding_mask=feat_mask)

            # ── Final: after all encoder layers ──
            sim_final = cosine_sim_matrix(memory_text[0])
            print_sim_matrix(sim_final, class_set,
                             'FINAL: Encoder output (used for classification)')

    # ── Summary comparison ──
    print(f'\n\n{"="*70}')
    print('SUMMARY')
    print(f'{"="*70}')
    print('''
Key observations to check:
1. Stage 0 (CLIP EOT): Color cars should have LOWER off-diagonal similarity
   than diverse classes (CLIP CAN distinguish "green car" from "red car")
2. Stage 1 (text_feat_map): Should preserve relative differences
3. Stage 2.x (encoder layers): Watch the off-diagonal similarity INCREASE
   for color cars — this is where discriminability is lost
4. FINAL: Color cars should have near-identical embeddings (sim ≈ 1.0)
''')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', help='Image path')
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
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    diagnose(args)
