#!/bin/bash
# run_generate_imagenet.sh
# SynQ Data Generation Script (Refactored w/ Hard Rescaling)

MODEL='resnet18'
BATCH_SIZE=256
NUM_DATA=5120

# [Hyperparameters optimized for Hard Rescaling]
LR=0.5             # Hard Rescaling requires aggressive updates
LR_MIN=1e-4
LR_FACTOR=0.5
ITERS=2000         # Faster convergence expected

# [Coarse-to-Fine settings]
RATIO=0.3          # Coarse Phase Ratio (0~30%)
COARSE_TV=0.2      # Strong smoothing for initial blob formation
FINE_TV=0.005      # Weak smoothing for detail (Fine phase)
LAMBDA_SHAPE=0.5   # Shape bias weight
SOFT_LABEL_K=50    # Broad class guidance for Coarse phase

# [Misc]
PATCH_SIZE=8
BNS_WEIGHT=1.0
SAVE_PATH='../img_resnet18_imagenet_4'
MONITOR_DIR='../monitor_vis'

# Ensure output directories exist
mkdir -p ${SAVE_PATH}
mkdir -p ${MONITOR_DIR}

python -u ./data_generate/generate_data.py \
    --model ${MODEL} \
    --batch_size ${BATCH_SIZE} \
    --num_data ${NUM_DATA} \
    --lr ${LR} \
    --lr_min ${LR_MIN} \
    --lambda_shape ${LAMBDA_SHAPE} \
    --patch_size ${PATCH_SIZE} \
    --bns_weight_scale ${BNS_WEIGHT} \
    --save_path_head ${SAVE_PATH} \
    --lr_factor ${LR_FACTOR} \
    --num_iters ${ITERS} \
    --coarse_ratio ${RATIO} \
    --lambda_tv_coarse ${COARSE_TV} \
    --lambda_tv_fine ${FINE_TV} \
    --soft_label_k ${SOFT_LABEL_K} \
    --save_interval 100 \
    --save_dir ${MONITOR_DIR} \
    --print_freq 10
