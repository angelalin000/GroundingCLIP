"""Full-scale LVIS text feature diagnostic.

Runs ALL 1203 LVIS class names through the encoder simultaneously
(just like real inference), then reports pairwise similarity for
target fine-grained groups within that full 1203-class context.

This reveals the true severity of text feature collapse because:
1. text_self_attn averages over all 1203 tokens (not just 5-6)
2. Scores compete against 1202 other classes

Usage:
    conda run -n openmmlab python tools/diagnose_lvis_full.py \
        data/coco/val2017/000000011760.jpg
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from mmdet.apis import init_detector
from mmdet.datasets import LVISV1Dataset
from mmdet.models.layers.transformer.utils import get_text_sine_pos_embed
from mmdet.structures import DetDataSample

# Target groups to inspect WITHIN the full 1203-class context
TARGET_GROUPS = {
    'Animals (zebra/tiger/horse/donkey/mule)': [
        'zebra', 'tiger', 'horse', 'donkey', 'mule',
    ],
    'Vehicles (truck/pickup_truck/van/minivan/car/bus)': [
        'truck', 'pickup_truck', 'van', 'minivan', 'car', 'bus',
    ],
    'Clothing (swimsuit/wetsuit/bodysuit/leotard/bikini)': [
        'swimsuit', 'wetsuit', 'bodysuit', 'leotard', 'bikini',
    ],
    'COCO Diverse (person/car/bicycle/dog/chair/bottle)': [
        'person', 'car', 'bicycle', 'dog', 'chair', 'bottle',
    ],
}


def cosine_sim_matrix(feats):
    feats_norm = F.normalize(feats.float(), p=2, dim=-1)
    return (feats_norm @ feats_norm.T).cpu().numpy()


def off_diag_stats(sim_matrix):
    n = sim_matrix.shape[0]
    mask = ~np.eye(n, dtype=bool)
    off = sim_matrix[mask]
    return off.mean(), off.std(), off.min(), off.max()


def print_sim_matrix(sim_matrix, labels, title):
    mean, std, mn, mx = off_diag_stats(sim_matrix)
    n = len(labels)
    max_label = max(len(l) for l in labels)

    print(f'\n  [{title}]')
    print(f'  Off-diag: mean={mean:.4f}  std={std:.4f}  '
          f'min={mn:.4f}  max={mx:.4f}')

    # Full matrix
    header = ' ' * (max_label + 2)
    for l in labels:
        header += f'{l[:10]:>11s}'
    print(header)
    for i in range(n):
        row = f'{labels[i]:<{max_label}s}  '
        for j in range(n):
            val = sim_matrix[i, j]
            row += f'  {"1.000":>8s}' if i == j else f'  {val:>8.4f}'
        print(row)
    return mean


def diagnose(args):
    model = init_detector(args.config, args.weights, device=args.device)
    model.eval()

    # ── Get all 1203 LVIS class names ──────────────────────────────────────
    all_classes = list(LVISV1Dataset.METAINFO['classes'])
    # LVIS uses underscore, replace with space for CLIP
    all_classes_clean = [c.replace('_', ' ') for c in all_classes]
    class_to_idx = {c: i for i, c in enumerate(all_classes)}
    N = len(all_classes_clean)
    print(f'\nUsing {N} LVIS classes (full vocabulary)')

    # ── Prep image ──────────────────────────────────────────────────────────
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

    with torch.no_grad():
        # ── Stage 0: Raw CLIP EOT for all 1203 classes ─────────────────────
        print('\nEncoding all 1203 CLIP EOT embeddings...')
        # CLIP model may have a max token limit, encode in batches
        # language_model handles lists
        text_dict = model.language_model(all_classes_clean)
        clip_eot_all = text_dict['embedded'].clone()  # [1203, 512]
        print(f'  clip_eot_all shape: {clip_eot_all.shape}')

        # ── Stage 1: text_feat_map for all 1203 ────────────────────────────
        projected_all = model.text_feat_map(clip_eot_all)  # [1203, 256]
        print(f'  projected_all shape: {projected_all.shape}')

        # ── Stage 2: Encoder with all 1203 classes ─────────────────────────
        data_sample = DetDataSample()
        data_sample.set_metainfo({
            'batch_input_shape': (new_h, new_w),
            'img_shape': (new_h, new_w),
        })
        visual_feats = model.extract_feat(img_tensor)
        encoder_inputs_dict, _ = model.pre_transformer(
            visual_feats, [data_sample])

        feat = encoder_inputs_dict['feat']
        feat_mask = encoder_inputs_dict['feat_mask']
        feat_pos = encoder_inputs_dict['feat_pos']
        spatial_shapes = encoder_inputs_dict['spatial_shapes']
        level_start_index = encoder_inputs_dict['level_start_index']
        valid_ratios = encoder_inputs_dict['valid_ratios']

        B = 1
        D = projected_all.shape[-1]
        # Full 1203-class context in encoder
        memory_text = projected_all.unsqueeze(0)  # [1, 1203, 256]
        text_token_mask = torch.ones(B, N, dtype=torch.bool,
                                     device=args.device)
        text_self_attention_masks = torch.ones(B, N, N, dtype=torch.bool,
                                               device=args.device)
        position_ids = torch.arange(N, device=args.device).unsqueeze(0)

        pos_text = get_text_sine_pos_embed(
            position_ids[..., None].float(),
            num_pos_feats=256, exchange_xy=False)

        reference_points = model.encoder.get_encoder_reference_points(
            spatial_shapes, valid_ratios, device=args.device)
        text_attention_mask = ~text_token_mask

        print(f'\nRunning encoder with all {N} classes...')
        output = feat
        for layer_id in range(len(model.encoder.layers)):
            print(f'  Encoder layer {layer_id}...', end=' ', flush=True)
            if model.encoder.fusion_layers:
                output, memory_text = model.encoder.fusion_layers[layer_id](
                    visual_feature=output,
                    lang_feature=memory_text,
                    attention_mask_v=feat_mask,
                    attention_mask_l=text_attention_mask,
                )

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

            output = model.encoder.layers[layer_id](
                query=output,
                query_pos=feat_pos,
                reference_points=reference_points,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                key_padding_mask=feat_mask)
            print('done')

        # memory_text: [1, 1203, 256] — final encoder text output
        final_text_all = memory_text[0]  # [1203, 256]
        print(f'\nFinal encoder text shape: {final_text_all.shape}')

    # ── Report per-group similarity ────────────────────────────────────────
    print('\n' + '='*75)
    print('  RESULTS: Similarity within target groups (FULL 1203-class context)')
    print('='*75)

    summary_rows = []

    for group_name, target_classes in TARGET_GROUPS.items():
        print(f'\n{"#"*75}')
        print(f'#  Group: {group_name}')
        print('#'*75)

        # Normalize target class names to underscore for lookup
        target_clean = [c.replace('_', ' ') for c in target_classes]
        target_orig = [c.replace(' ', '_') for c in target_classes]

        # Get indices in LVIS class list
        indices = []
        found_names = []
        for orig, clean in zip(target_orig, target_clean):
            if orig in class_to_idx:
                indices.append(class_to_idx[orig])
                found_names.append(clean)
            elif clean.replace(' ', '_') in class_to_idx:
                idx = class_to_idx[clean.replace(' ', '_')]
                indices.append(idx)
                found_names.append(clean)
            else:
                print(f'  WARNING: "{orig}" not found in LVIS classes, skipping')

        if len(indices) < 2:
            print('  Not enough classes found, skipping group.')
            continue

        # Stage 0: CLIP EOT
        subset_eot = clip_eot_all[indices]
        sim_0 = cosine_sim_matrix(subset_eot)
        m0 = print_sim_matrix(sim_0, found_names,
                               'Stage 0: CLIP EOT (512-dim), isolated')

        # Stage 1: text_feat_map output
        subset_proj = projected_all[indices]
        sim_1 = cosine_sim_matrix(subset_proj)
        m1 = print_sim_matrix(sim_1, found_names,
                               'Stage 1: text_feat_map (512→256), isolated')

        # FINAL: encoder output (in full 1203-class context!)
        subset_final = final_text_all[indices]
        sim_final = cosine_sim_matrix(subset_final)
        m_final = print_sim_matrix(
            sim_final, found_names,
            'FINAL: Encoder output IN FULL 1203-CLASS CONTEXT')

        gap_lost = (m1 - m0) / max(1 - m0, 1e-6) * 100
        summary_rows.append((group_name, m0, m1, m_final, gap_lost))

    # ── Summary table ──────────────────────────────────────────────────────
    print('\n\n' + '='*75)
    print('  SUMMARY COMPARISON: Isolated (5-6 cls) vs Full 1203-class context')
    print('='*75)
    print(f'{"Group":<42} {"CLIP EOT":>10} {"feat_map":>10} {"FINAL":>10} {"gap%":>7}')
    print('-'*75)
    for row in summary_rows:
        name, m0, m1, mf, gap = row
        print(f'{name[:42]:<42} {m0:>10.4f} {m1:>10.4f} {mf:>10.4f} {gap:>6.1f}%')

    print('\n  KEY: FINAL here uses ALL 1203 classes in encoder context.')
    print('  Compare with previous run (isolated 5-6 cls) to see the difference.')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', help='Image path')
    parser.add_argument(
        '--config',
        default='configs/groundingCLIP/'
        'swin-t_clip-base_scratch_30e_obj365FreezeCLIPH200.py')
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
