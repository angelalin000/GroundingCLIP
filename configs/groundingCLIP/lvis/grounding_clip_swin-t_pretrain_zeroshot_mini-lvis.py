# GroundingCLIP Zero-shot Evaluation on Mini-LVIS Dataset
# ===========================================================================
# This configuration evaluates GroundingCLIP on LVIS v1 minival set.
# Uses chunked inference to handle all LVIS categories.
#
# Based on:
# - GroundingCLIP pretrained on Objects365
# - Zero-shot transfer to LVIS (no LVIS training)
# ===========================================================================

#_base_ = '../swin-t_clip-base_scratch_1x_cocoFreezeCLIP.py'
_base_ = '../swin-t_clip-base_scratch_30e_obj365FreezeCLIP4xH200COCOVal.py'
#_base_ = '../swin-t_clip-large_scratch_30e_obj365.py'

# model = dict(test_cfg=dict(
#     max_per_img=300,
#     chunked_size=40,
# ))

dataset_type = 'LVISV1Dataset'
data_root = 'data/coco/'

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        type=dataset_type,
        ann_file='annotations/lvis_v1_minival_inserted_image_name.json',
        data_prefix=dict(img='')))
test_dataloader = val_dataloader

# numpy < 1.24.0
val_evaluator = dict(
    _delete_=True,
    type='LVISFixedAPMetric',
    ann_file=data_root +
    'annotations/lvis_v1_minival_inserted_image_name.json')
test_evaluator = val_evaluator

# Visualization: GT (left) vs Prediction (right) side-by-side
# vis_backends = [dict(type='LocalVisBackend')]
# visualizer = dict(
#     type='DetLocalVisualizer',
#     vis_backends=vis_backends,
#     name='visualizer')

# default_hooks = dict(
#     visualization=dict(
#         type='DetVisualizationHook',
#         draw=True,
#         interval=1,
#         score_thr=0.3,  # 低閾值，zero-shot 場景分數偏低
#         test_out_dir='vis_results'))  # 存到 work_dir/timestamp/vis_results/
