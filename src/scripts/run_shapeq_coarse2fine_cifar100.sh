MODEL="resnet20_cifar100"
DATASET="cifar100"
NUM_CLASSES=100
IMG_SIZE=32
BATCH=256
LR=0.05
L_ONEHOT=0.5
L_TV=0.5
L_L2=0.7
L_EDGE=0.1
L_ERASE=0.05
L_SHAPE=0.3
E_CAM=3.2
E_EDGE=6.0
R_ERASE=0.3

python -u shapeq_coarse2fine_advanced4.py \
    --model_name ${MODEL} \
    --dataset ${DATASET} \
    --num_classes ${NUM_CLASSES} \
    --img_size ${IMG_SIZE} \
    --batch_size ${BATCH} \
    --lr ${LR} \
    --output_dir ./outputs/shapeq_coarse2fine_cifar100/${MODEL}_0404_9 \
    --lambda_onehot ${L_ONEHOT} \
    --lambda_tv ${L_TV} \
    --lambda_l2 ${L_L2} \
    --lambda_edge ${L_EDGE} \
    --lambda_shape ${L_SHAPE} \
    --cam_target_entropy ${E_CAM} \
    --edge_target_entropy ${E_EDGE} \
    --total_images 256 \
    --lambda_adv_erase ${L_ERASE} \
    --cam_erase_ratio ${R_ERASE} \
    --jitter_padding 2 \
    --use_cam_erasing \
    --use_shape_shuffle \
    --patch_size 8 \
    --resolutions 8 16 32 \
    --stage_transition_noise 0.02 \
    --iters_per_stage 3000 \
    # --tanh_scale 1.5 \