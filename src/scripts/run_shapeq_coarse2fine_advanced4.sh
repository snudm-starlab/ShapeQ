MODEL="resnet50"
DATASET="imagenet"
BATCH=64
LR=0.01
L_ONEHOT=0.5
L_TV=0.3
L_L2=0.5
L_EDGE=0.5
L_ERASE=0.1
E_CAM=3.0
E_EDGE=8.7
R_ERASE=0.5

TARGET=7

python -u shapeq_coarse2fine_advanced4.py \
    --model_name ${MODEL} \
    --dataset ${DATASET} \
    --batch_size ${BATCH} \
    --lr ${LR} \
    --output_dir ./outputs/shapeq_coarse2fine_advanced4/${MODEL}_0404_no_erasing \
    --lambda_onehot ${L_ONEHOT} \
    --lambda_tv ${L_TV} \
    --lambda_l2 ${L_L2} \
    --lambda_edge ${L_EDGE} \
    --cam_target_entropy ${E_CAM} \
    --edge_target_entropy ${E_EDGE} \
    --total_images 64 \
    --lambda_adv_erase ${L_ERASE} \
    --cam_erase_ratio ${R_ERASE} \
    --use_shape_shuffle \
    --target_class ${TARGET} \
    # --use_cam_erasing \
