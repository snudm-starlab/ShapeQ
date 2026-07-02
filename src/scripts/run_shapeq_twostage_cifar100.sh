MODEL="resnet20_cifar100"
DATASET="cifar100"
NUM_CLASSES=100
IMG_SIZE=32
BATCH=256
LR=0.04
L_ONEHOT=0.1
L_BN=1.0
L_TV=0.3
L_L2=0.1
L_EDGE=0.1
L_ERASE=0.05
L_SHAPE=0.3
E_CAM=3.2
E_EDGE=6.0
R_ERASE=0.3

python -u shapeq_coarse2fine_twostage.py \
    --model_name ${MODEL} \
    --dataset ${DATASET} \
    --num_classes ${NUM_CLASSES} \
    --img_size ${IMG_SIZE} \
    --batch_size ${BATCH} \
    --lr ${LR} \
    --output_dir ./outputs/shapeq_coarse2fine_twostage_cifar100/${MODEL}_0422 \
    --lambda_onehot ${L_ONEHOT} \
    --lambda_bn ${L_BN} \
    --lambda_tv ${L_TV} \
    --lambda_l2 ${L_L2} \
    --lambda_edge ${L_EDGE} \
    --lambda_shape ${L_SHAPE} \
    --cam_target_entropy ${E_CAM} \
    --edge_target_entropy ${E_EDGE} \
    --total_images 5120 \
    --lambda_adv_erase ${L_ERASE} \
    --cam_erase_ratio ${R_ERASE} \
    --jitter_padding 2 \
    --use_cam_erasing \
    --use_shape_shuffle \
    --coarse_iters 2500 \
    --fine_iters 2000 \
    --coarse_resolution 24 \