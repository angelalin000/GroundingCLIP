#!/usr/bin/env python
"""
Test script for evaluating GroundingCLIP with distractor classes.

This script filters out predictions for distractor classes (index >= num_target_classes)
before evaluation, allowing us to measure how much the model's performance on target
classes drops when irrelevant distractor classes are added to the vocabulary.

Usage:
    python tools/test_with_distractors.py \
        configs/groundingCLIP/swin-t_clip-large_eval_stanfordcar_196_with_coco_distractors.py \
        work_dirs/swin-t_clip-large_scratch_50e_stanfordcar_196/epoch_50.pth \
        --num-target-classes 196 \
        --work-dir work_dirs/eval_stanfordcar_coco_distractors
"""

import argparse
import os
import os.path as osp

import torch
from mmengine.config import Config, DictAction
from mmengine.runner import Runner
from mmengine.registry import MODELS
from mmdet.utils import setup_cache_size_limit_of_dynamo


def parse_args():
    parser = argparse.ArgumentParser(
        description='Test a detector with distractor class filtering')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--num-target-classes', type=int, default=196,
                        help='Number of target classes (predictions >= this index are filtered)')
    parser.add_argument('--work-dir', help='the directory to save logs and results')
    parser.add_argument(
        '--out',
        type=str,
        help='output result file (must be a .pkl file) in pickle format')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def create_filtered_model_wrapper(model, num_target_classes):
    """
    Create a wrapper that filters predictions to only include target classes.
    """
    original_predict = model.predict
    
    def filtered_predict(batch_inputs, batch_data_samples, rescale=True):
        # Get original predictions
        results = original_predict(batch_inputs, batch_data_samples, rescale=rescale)
        
        # Filter predictions to keep only target classes
        for data_sample in results:
            pred_instances = data_sample.pred_instances
            
            # Get indices where labels are within target classes
            labels = pred_instances.labels
            valid_mask = labels < num_target_classes
            
            # Filter all instance attributes
            if valid_mask.sum() > 0:
                data_sample.pred_instances = pred_instances[valid_mask]
            else:
                # Keep empty predictions if all filtered out
                data_sample.pred_instances = pred_instances[:0]
        
        return results
    
    model.predict = filtered_predict
    return model


def main():
    args = parse_args()

    # Reduce the number of repeated compilations during inference
    setup_cache_size_limit_of_dynamo()

    # Load config
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # Set work directory
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    cfg.load_from = args.checkpoint

    # Build the runner but modify the model after
    runner = Runner.from_cfg(cfg)
    
    # Wrap model to filter distractor predictions
    print(f"\n{'='*60}")
    print(f"Distractor Filtering Enabled")
    print(f"  - Total classes in vocabulary: {cfg.model.bbox_head.num_classes}")
    print(f"  - Target classes (evaluated): {args.num_target_classes}")
    print(f"  - Distractor classes (filtered): {cfg.model.bbox_head.num_classes - args.num_target_classes}")
    print(f"{'='*60}\n")
    
    runner.model = create_filtered_model_wrapper(runner.model, args.num_target_classes)

    # Run test
    runner.test()


if __name__ == '__main__':
    main()
