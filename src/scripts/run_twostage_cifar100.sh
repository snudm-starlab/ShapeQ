MODEL="resnet20_cifar100"
DATASET="cifar100"
BATCH=256
LR=0.05
L_ONEHOT=0.5
L_TV=0.5
L_L2=0.05
L_EDGE=0.1
L_ERASE=0.05
L_SHAPE=0.3
E_CAM=3.2
E_EDGE=6.0
R_ERASE=0.3

python -u generate_synthetic_images_twostage.py \
    --model_name ${MODEL} \
    --dataset ${DATASET} \
    --batch_size ${BATCH} \
    --lr ${LR} \
    --output_dir ./outputs/shapeq_twostage_cifar100/${MODEL}_0414 \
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
    --use_cam_erasing \
    --use_shape_shuffle \
    --coarse_resolution 16 \
    --coarse_iters 2000 \
    --fine_iters 2500 \
    --stage_transition_noise 0.02 \
