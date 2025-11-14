#!/usr/bin/env bash
# train_end2end_isic.sh — run end-to-end training (pix2pix + classifier)
# Usage: ./train_end2end_isic.sh

# Path to python and script (adjust if needed)
PYTHON=python
SCRIPT=running_files/train_end2end_isic.py

$PYTHON $SCRIPT \
    --model pix2pix \
    --is_train True \
    --cuda True \
    --gpu_ids 0 \
    --cuda_index 0 \
    --dataroot /home/ubuntu/Documents/Nikita/skin_malignancy_dataset \
    --amp \
    --loss_lambda 1.0 \
    --n_epochs 10000 \
    --unet_epoch 20 \
    --lr 1e-6 \
    --arch_lr 1e-6 \
    --lr_d_dcgan 0 \
    --display_freq 10 \
    --classes 1 \
    --output_nc 3 \
    --input_nc 1 \
    --batch_size 2 \
    --seg_model unet \
    --unet_learning_rate 1e-5 \
    --load_G /home/ubuntu/Documents/Nikita/GenSeg/pix2pix_ckpts/best_net_G.pth \
    --load_D /home/ubuntu/Documents/Nikita/GenSeg/pix2pix_ckpts/best_net_D.pth
    # --densenet_pretrained \
