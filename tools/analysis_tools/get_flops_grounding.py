# Copyright (c) OpenMMLab. All rights reserved.
"""Get FLOPs for GroundingDINO/GroundingCLIP models.

This script is specifically designed for models that require text inputs,
such as GroundingDINO, GroundingCLIP, and other vision-language models.

IMPORTANT: Gradient Checkpointing (with_cp) Compatibility
==========================================================
This script uses fvcore's FlopCountAnalysis for accurate backbone FLOPs,
which internally uses PyTorch JIT tracing. However, gradient checkpointing
(with_cp=True) is INCOMPATIBLE with JIT tracing and will cause:

    RuntimeError: _Map_base::at

This script AUTOMATICALLY disables gradient checkpointing (sets with_cp=False)
when building the model for analysis. This does NOT affect:
- Model accuracy or correctness
- Your original config file (no modifications needed)

The with_cp setting only affects:
- Training: GPU memory usage (True = less memory, slower training)
- Analysis: Must be False for FLOPs calculation to work

Usage:
    python tools/analysis_tools/get_flops_grounding.py <config_file>

Example:
    python tools/analysis_tools/get_flops_grounding.py \\
        configs/groundingCLIP/swin-t_clip-large_scratch_50e_stanfordcar_196.py

    # Or manually override other settings:
    python tools/analysis_tools/get_flops_grounding.py <config> \\
        --cfg-options model.backbone.with_cp=False
"""
import argparse
import tempfile
from pathlib import Path

import torch
from mmengine.config import Config, DictAction
from mmengine.logging import MMLogger
from mmengine.model import revert_sync_batchnorm
from mmengine.registry import init_default_scope

from mmdet.registry import MODELS

try:
    from fvcore.nn import FlopCountAnalysis, parameter_count
except ImportError:
    FlopCountAnalysis = None
    parameter_count = None


def parse_args():
    parser = argparse.ArgumentParser(
        description='Get FLOPs for GroundingDINO/GroundingCLIP models')
    parser.add_argument('config', help='train config file path')
    parser.add_argument(
        '--shape',
        type=int,
        nargs='+',
        default=[800, 1333],
        help='input image size (height width)')
    parser.add_argument(
        '--text',
        type=str,
        default='car',
        help='text prompt for computing text encoder FLOPs')
    parser.add_argument(
        '--num-classes',
        type=int,
        default=None,
        help='number of classes (for estimating text encoder FLOPs)')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config')
    args = parser.parse_args()
    return args


def format_flops(flops):
    """Format FLOPs to human readable string."""
    if flops >= 1e12:
        return f'{flops / 1e12:.2f} T'
    elif flops >= 1e9:
        return f'{flops / 1e9:.2f} G'
    elif flops >= 1e6:
        return f'{flops / 1e6:.2f} M'
    else:
        return f'{flops:.2f}'


def format_params(params):
    """Format parameters to human readable string."""
    if params >= 1e9:
        return f'{params / 1e9:.2f} B'
    elif params >= 1e6:
        return f'{params / 1e6:.2f} M'
    elif params >= 1e3:
        return f'{params / 1e3:.2f} K'
    else:
        return f'{params:.0f}'


def count_backbone_flops(model, input_shape, device):
    """Count FLOPs for the vision backbone only."""
    if not hasattr(model, 'backbone'):
        return None, None
    
    backbone = model.backbone
    backbone.eval()
    
    h, w = input_shape
    x = torch.randn(1, 3, h, w).to(device)
    
    if FlopCountAnalysis is not None:
        flops_analyzer = FlopCountAnalysis(backbone, x)
        flops = flops_analyzer.total()
        params = sum(p.numel() for p in backbone.parameters())
        return flops, params
    else:
        # Fallback: estimate from model structure
        params = sum(p.numel() for p in backbone.parameters())
        return None, params


def count_text_encoder_flops(model, text_prompt, num_classes, device):
    """Estimate FLOPs for the text encoder."""
    if not hasattr(model, 'language_model'):
        return None, None
    
    lang_model = model.language_model
    params = sum(p.numel() for p in lang_model.parameters())
    
    # Estimate FLOPs based on model type
    model_name = getattr(lang_model, 'name', '')
    if 'clip' in model_name.lower():
        if 'large' in model_name.lower():
            # CLIP-large: ~10 GFLOPs per forward pass (estimated)
            flops_per_forward = 10e9
        elif 'base' in model_name.lower():
            # CLIP-base: ~4 GFLOPs per forward pass (estimated)
            flops_per_forward = 4e9
        else:
            flops_per_forward = 4e9
    elif 'bert' in model_name.lower():
        # BERT-base: ~11 GFLOPs per forward pass (estimated)
        flops_per_forward = 11e9
    else:
        flops_per_forward = 5e9  # Default estimate
    
    # Multiply by number of classes if processing independently
    if num_classes:
        flops = flops_per_forward * num_classes
    else:
        flops = flops_per_forward
    
    return flops, params


def count_neck_flops(model, input_shape, device):
    """Count FLOPs for the neck (ChannelMapper etc.)."""
    if not hasattr(model, 'neck') or model.neck is None:
        return 0, 0
    
    neck = model.neck
    params = sum(p.numel() for p in neck.parameters())
    
    # Estimate based on typical ChannelMapper computation
    # This is a rough estimate
    h, w = input_shape
    # Assume 3 feature levels from Swin-Tiny: [H/8, H/16, H/32]
    feature_sizes = [(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)]
    in_channels = [192, 384, 768]  # Swin-Tiny
    out_channels = 256
    
    flops = 0
    for (fh, fw), in_c in zip(feature_sizes, in_channels):
        # 1x1 conv: in_c * out_c * H * W
        flops += in_c * out_channels * fh * fw * 2  # 2 for multiply-add
    
    return flops, params


def count_transformer_flops(model, input_shape, num_queries=900):
    """Estimate FLOPs for the transformer encoder/decoder."""
    h, w = input_shape
    
    # Calculate feature map sizes (from Swin-Tiny)
    feat_sizes = [(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)]
    total_tokens = sum(fh * fw for fh, fw in feat_sizes)
    
    embed_dim = 256
    num_encoder_layers = 6
    num_decoder_layers = 6
    num_heads = 8
    ffn_dim = 2048
    
    # Encoder self-attention
    # Attention: 4 * n^2 * d (Q, K, V projections + output)
    encoder_attn_flops = 4 * total_tokens * total_tokens * embed_dim * num_encoder_layers
    # FFN: 2 * n * d * ffn_dim
    encoder_ffn_flops = 2 * total_tokens * embed_dim * ffn_dim * num_encoder_layers
    encoder_flops = encoder_attn_flops + encoder_ffn_flops
    
    # Decoder (with cross-attention to both image and text)
    # Self-attention on queries
    decoder_self_attn = 4 * num_queries * num_queries * embed_dim * num_decoder_layers
    # Cross-attention to image features
    decoder_cross_attn = 4 * num_queries * total_tokens * embed_dim * num_decoder_layers
    # FFN
    decoder_ffn = 2 * num_queries * embed_dim * ffn_dim * num_decoder_layers
    decoder_flops = decoder_self_attn + decoder_cross_attn + decoder_ffn
    
    # Encoder parameters
    encoder_params = 0
    if hasattr(model, 'encoder'):
        encoder_params = sum(p.numel() for p in model.encoder.parameters())
    
    # Decoder parameters
    decoder_params = 0
    if hasattr(model, 'decoder'):
        decoder_params = sum(p.numel() for p in model.decoder.parameters())
    
    return encoder_flops, decoder_flops, encoder_params, decoder_params


def main():
    args = parse_args()
    logger = MMLogger.get_instance(name='MMLogger')
    
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f'{config_path} not found.')
        return
    
    cfg = Config.fromfile(args.config)
    cfg.work_dir = tempfile.TemporaryDirectory().name
    
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    
    # =========================================================================
    # IMPORTANT: Disable gradient checkpointing for FLOPs analysis
    # =========================================================================
    # Gradient checkpointing (with_cp=True) is incompatible with JIT tracing
    # which is used by fvcore's FlopCountAnalysis. This will cause:
    #     RuntimeError: _Map_base::at
    #
    # We automatically set with_cp=False here. This does NOT modify your
    # original config file - it only affects this analysis run.
    # =========================================================================
    with_cp_disabled = False
    if hasattr(cfg.model, 'backbone'):
        original_with_cp = cfg.model.backbone.get('with_cp', None)
        if original_with_cp is True:
            cfg.model.backbone.with_cp = False
            with_cp_disabled = True
            print('⚠️  Auto-disabled gradient checkpointing (with_cp=False) for analysis')
            print('   Original config has with_cp=True, which is incompatible with FLOPs calculation.')
            print('   This does NOT affect your config file or model training.\n')
    
    init_default_scope(cfg.get('default_scope', 'mmdet'))
    
    # Build model
    model = MODELS.build(cfg.model)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model = revert_sync_batchnorm(model)
    model.eval()
    
    # Get input shape
    if len(args.shape) == 1:
        h = w = args.shape[0]
    else:
        h, w = args.shape[:2]
    
    # Get number of classes
    num_classes = args.num_classes
    if num_classes is None:
        # Try to infer from config
        if hasattr(cfg.model, 'bbox_head') and hasattr(cfg.model.bbox_head, 'num_classes'):
            num_classes = cfg.model.bbox_head.num_classes
        else:
            num_classes = 80  # Default COCO
    
    print('=' * 60)
    print('GroundingDINO/GroundingCLIP FLOPs Analysis')
    print('=' * 60)
    print(f'Config: {args.config}')
    print(f'Input shape: ({h}, {w})')
    print(f'Number of classes: {num_classes}')
    print('=' * 60)
    
    total_flops = 0
    total_params = 0
    
    # 1. Vision Backbone
    backbone_flops, backbone_params = count_backbone_flops(model, (h, w), device)
    if backbone_flops is not None:
        print(f'\n[Vision Backbone]')
        print(f'  FLOPs:  {format_flops(backbone_flops)}')
        print(f'  Params: {format_params(backbone_params)}')
        total_flops += backbone_flops
        total_params += backbone_params
    else:
        print(f'\n[Vision Backbone]')
        print(f'  FLOPs:  (fvcore not installed, cannot compute)')
        if backbone_params:
            print(f'  Params: {format_params(backbone_params)}')
            total_params += backbone_params
    
    # 2. Text Encoder
    text_flops, text_params = count_text_encoder_flops(model, args.text, num_classes, device)
    if text_flops is not None:
        print(f'\n[Text Encoder]')
        print(f'  FLOPs:  {format_flops(text_flops)} (estimated, {num_classes} classes)')
        print(f'  Params: {format_params(text_params)}')
        total_flops += text_flops
        total_params += text_params
    
    # 3. Neck
    neck_flops, neck_params = count_neck_flops(model, (h, w), device)
    if neck_params > 0:
        print(f'\n[Neck (ChannelMapper)]')
        print(f'  FLOPs:  {format_flops(neck_flops)} (estimated)')
        print(f'  Params: {format_params(neck_params)}')
        total_flops += neck_flops
        total_params += neck_params
    
    # 4. Transformer Encoder/Decoder
    enc_flops, dec_flops, enc_params, dec_params = count_transformer_flops(model, (h, w))
    print(f'\n[Transformer Encoder]')
    print(f'  FLOPs:  {format_flops(enc_flops)} (estimated)')
    print(f'  Params: {format_params(enc_params)}')
    total_flops += enc_flops
    total_params += enc_params
    
    print(f'\n[Transformer Decoder]')
    print(f'  FLOPs:  {format_flops(dec_flops)} (estimated)')
    print(f'  Params: {format_params(dec_params)}')
    total_flops += dec_flops
    total_params += dec_params
    
    # 5. Bbox Head
    if hasattr(model, 'bbox_head'):
        head_params = sum(p.numel() for p in model.bbox_head.parameters())
        print(f'\n[Detection Head]')
        print(f'  Params: {format_params(head_params)}')
        total_params += head_params
    
    # Total
    print('\n' + '=' * 60)
    print(f'TOTAL FLOPs:      {format_flops(total_flops)}')
    print(f'TOTAL Parameters: {format_params(total_params)}')
    print('=' * 60)
    
    print('\n⚠️  Note: Some FLOPs are estimated based on model architecture.')
    print('   Backbone FLOPs are accurate if fvcore is installed.')
    print('   Text encoder and transformer FLOPs are theoretical estimates.')
    
    if FlopCountAnalysis is None:
        print('\n💡 Tip: Install fvcore for accurate backbone FLOPs:')
        print('   pip install fvcore')


if __name__ == '__main__':
    main()
