"""Diagnose text feature discriminability for LVIS-like fine-grained classes.

Same pipeline as diagnose_text_features.py but focused on LVIS failure modes:
  - Similar animals (zebra, tiger, horse, donkey...)
  - Similar vehicles (truck, pickup_truck, van, car...)
  - Similar clothing (swimsuit, wetsuit, bodysuit, leotard...)
  - Full 80-class COCO vs full 1203-class LVIS (macro similarity)

This tests whether the text_feat_map + encoder bottleneck is the same
root cause as identified in the color car experiment.

Usage:
    python tools/diagnose_lvis_text_features.py image/color_car.jpg
    python tools/diagnose_lvis_text_features.py data/coco/val2017/000000011760.jpg
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from mmdet.apis import init_detector
from mmdet.models.layers.transformer.utils import get_text_sine_pos_embed


# ── LVIS similar-class groups (the hard cases) ──────────────────────────────
LVIS_GROUPS = {
    'Similar Animals (zebra/tiger/horse)': [
        'zebra', 'tiger', 'horse', 'donkey', 'mule',
    ],
    'Similar Vehicles (truck variants)': [
        'truck', 'pickup_truck', 'van', 'minivan', 'car', 'bus',
    ],
    'Similar Clothing': [
        'swimsuit', 'wetsuit', 'bodysuit', 'leotard', 'bikini',
    ],
    'Similar Containers': [
        'bottle', 'jar', 'can', 'vase', 'cup', 'mug',
    ],
    'COCO-like Diverse (baseline)': [
        'person', 'car', 'bicycle', 'dog', 'chair', 'bottle',
    ],
}

# For underscore-separated names, also test with spaces (LVIS format)
LVIS_GROUPS_CLEAN = {
    k: [c.replace('_', ' ') for c in v]
    for k, v in LVIS_GROUPS.items()
}


def cosine_sim_matrix(feats):
    feats_norm = F.normalize(feats.float(), p=2, dim=-1)
    return (feats_norm @ feats_norm.T).cpu().numpy()


def off_diag_stats(sim_matrix):
    n = sim_matrix.shape[0]
    mask = ~np.eye(n, dtype=bool)
    off = sim_matrix[mask]
    return off.mean(), off.std(), off.min(), off.max()


def print_sim_matrix(sim_matrix, labels, title, compact=False):
    n = len(labels)
    mean, std, mn, mx = off_diag_stats(sim_matrix)
    print(f'\n  [{title}]')
    print(f'  Off-diag: mean={mean:.4f}  std={std:.4f}  '
          f'min={mn:.4f}  max={mx:.4f}')

    if not compact:
        max_label = max(len(l) for l in labels)
        header = ' ' * (max_label + 2)
        for l in labels:
            header += f'{l[:9]:>10s}'
        print(header)
        for i in range(n):
            row = f'{labels[i]:<{max_label}s}  '
            for j in range(n):
                val = sim_matrix[i, j]
                row += f'  {"1.000":>7s}' if i == j else f'  {val:>7.4f}'
            print(row)

    return mean


def run_encoder_trace(model, class_set, img_tensor, device, compact=False):
    """Run through CLIP EOT → text_feat_map → encoder layers, measuring sim."""
    B = 1
    C = len(class_set)
    results = {}

    with torch.no_grad():
        # Stage 0: Raw CLIP EOT
        text_dict = model.language_model(class_set)
        clip_eot = text_dict['embedded'].clone()
        sim_0 = cosine_sim_matrix(clip_eot)
        m0 = print_sim_matrix(sim_0, class_set,
                               'Stage 0: Raw CLIP EOT (512-dim)', compact)
        results['clip_eot'] = m0

        # Stage 1: After text_feat_map (512→256)
        projected = model.text_feat_map(clip_eot)
        sim_1 = cosine_sim_matrix(projected)
        m1 = print_sim_matrix(sim_1, class_set,
                               'Stage 1: After text_feat_map (512→256)', compact)
        results['text_feat_map'] = m1
        results['gap_lost'] = (m1 - m0) / max(1 - m0, 1e-6) * 100

        # Encode image to get visual features
        visual_feats = model.extract_feat(img_tensor)

        from mmdet.structures import DetDataSample
        data_sample = DetDataSample()
        h, w = img_tensor.shape[-2:]
        data_sample.set_metainfo({
            'batch_input_shape': (h, w),
            'img_shape': (h, w),
        })
        encoder_inputs_dict, _ = model.pre_transformer(
            visual_feats, [data_sample])

        feat = encoder_inputs_dict['feat']
        feat_mask = encoder_inputs_dict['feat_mask']
        feat_pos = encoder_inputs_dict['feat_pos']
        spatial_shapes = encoder_inputs_dict['spatial_shapes']
        level_start_index = encoder_inputs_dict['level_start_index']
        valid_ratios = encoder_inputs_dict['valid_ratios']

        D = projected.shape[-1]
        memory_text = projected.unsqueeze(0).expand(B, C, D).clone()
        text_token_mask = torch.ones(B, C, dtype=torch.bool, device=device)
        text_self_attention_masks = torch.ones(
            B, C, C, dtype=torch.bool, device=device)
        position_ids = torch.arange(
            C, device=device).unsqueeze(0).expand(B, C)

        pos_text = get_text_sine_pos_embed(
            position_ids[..., None].float(),
            num_pos_feats=256, exchange_xy=False)

        reference_points = model.encoder.get_encoder_reference_points(
            spatial_shapes, valid_ratios, device=device)
        text_attention_mask = ~text_token_mask

        output = feat
        for layer_id in range(len(model.encoder.layers)):
            if model.encoder.fusion_layers:
                output, memory_text = model.encoder.fusion_layers[layer_id](
                    visual_feature=output,
                    lang_feature=memory_text,
                    attention_mask_v=feat_mask,
                    attention_mask_l=text_attention_mask,
                )
                if not compact:
                    sim_f = cosine_sim_matrix(memory_text[0])
                    print_sim_matrix(
                        sim_f, class_set,
                        f'Stage 2.{layer_id}a: After fusion_layer[{layer_id}]',
                        compact=True)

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
                if not compact:
                    sim_t = cosine_sim_matrix(memory_text[0])
                    print_sim_matrix(
                        sim_t, class_set,
                        f'Stage 2.{layer_id}b: After text_layer[{layer_id}]',
                        compact=True)

            output = model.encoder.layers[layer_id](
                query=output,
                query_pos=feat_pos,
                reference_points=reference_points,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                key_padding_mask=feat_mask)

        sim_final = cosine_sim_matrix(memory_text[0])
        m_final = print_sim_matrix(sim_final, class_set,
                                   'FINAL: Encoder output (used for classification)',
                                   compact)
        results['final'] = m_final

    return results


def diagnose(args):
    model = init_detector(args.config, args.weights, device=args.device)
    model.eval()

    import mmcv
    from torchvision import transforms
    img = mmcv.imread(args.image)
    h, w = img.shape[:2]
    scale = min(1333 / max(h, w), 800 / min(h, w))
    new_h, new_w = int(h * scale), int(w * scale)
    img_tensor = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((new_h, new_w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])(img).unsqueeze(0).to(args.device)

    # ── Summary table ──────────────────────────────────────────────────────
    print('\n' + '='*75)
    print('  LVIS FINE-GRAINED TEXT FEATURE DISCRIMINABILITY ANALYSIS')
    print('='*75)
    print(f'  Model: {args.config}')
    print(f'  Image: {args.image}')
    print('='*75)

    summary = {}

    for group_name, classes in LVIS_GROUPS_CLEAN.items():
        print(f'\n\n{"#"*75}')
        print(f'#  Group: {group_name}')
        print(f'#  Classes: {classes}')
        print('#'*75)
        results = run_encoder_trace(
            model, classes, img_tensor, args.device,
            compact=args.compact)
        summary[group_name] = results

    # ── Final summary ──────────────────────────────────────────────────────
    print('\n\n' + '='*75)
    print('  SUMMARY: Mean Off-Diagonal Cosine Similarity by Stage')
    print('='*75)
    header = f'{"Group":<42} {"CLIP EOT":>10} {"feat_map":>10} {"FINAL":>10} {"gap_lost%":>10}'
    print(header)
    print('-'*75)
    for group, r in summary.items():
        print(f'{group:<42} {r["clip_eot"]:>10.4f} {r["text_feat_map"]:>10.4f} '
              f'{r["final"]:>10.4f} {r["gap_lost"]:>9.1f}%')
    print()

    # Key interpretation
    print('\n  INTERPRETATION')
    print('  ' + '-'*60)
    print('  gap_lost% = % of distinguishability lost at text_feat_map step')
    print('  If gap_lost% is high AND FINAL sim is high → same bottleneck')
    print('  as color car experiment: text_feat_map is the main culprit.')
    print()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', help='Any image path (content does not matter much)')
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
    parser.add_argument(
        '--compact', action='store_true',
        help='Skip per-layer matrix prints, only show summary stats')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    diagnose(args)
