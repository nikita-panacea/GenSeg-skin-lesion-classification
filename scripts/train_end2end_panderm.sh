#!/usr/bin/env bash

PYTHON=python
SCRIPT=running_files/train_end2end_panderm.py

$PYTHON $SCRIPT \
    --model pix2pix \
    --is_train True \
    --cuda True \
    --gpu_ids 0 \
    --cuda_index 0 \
    --dataroot /home/ubuntu/Documents/Nikita/ISIC_2019_dataset/Train_set \
    --amp \
    --loss_lambda 0.2 \
    --n_epochs 10000 \
    --unet_epoch 20 \
    --lr 1e-6 \
    --arch_lr 1e-6 \
    --lr_d_dcgan 0 \
    --display_freq 100 \
    --classes 1 \
    --output_nc 3 \
    --input_nc 1 \
    --batch_size 16 \
    --seg_model unet \
    --unet_learning_rate 1e-5 \
    --load_G /home/ubuntu/Documents/Nikita/GenSeg/pix2pix_ckpts/best_net_G.pth \
    --load_D /home/ubuntu/Documents/Nikita/GenSeg/pix2pix_ckpts/best_net_D.pth \
    --panderm_ckpt /home/ubuntu/Documents/Nikita/PanDerm/panderm_ll_data6_checkpoint-499.pth \
   