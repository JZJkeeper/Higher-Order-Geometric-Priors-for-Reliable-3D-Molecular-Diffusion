#!/bin/bash
#SBATCH --partition=a100
#SBATCH --job-name=train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1


module load conda/3-2020.07 cudnn/12 gcc/11.4.0 
source activate torch

# qm9
/python main_qm9.py --n_epochs 3000 --exp_name edm_qm9_96_5 --n_stability_samples 300\
 --diffusion_noise_schedule polynomial_2 --diffusion_noise_precision 1e-5 --diffusion_steps 1000\
 --diffusion_loss_type l2 --batch_size 32 --nf 96 --n_layers 5 --lr 1e-4 --normalize_factors [1,4,10]\
 --resume /share/home/zhujie/zhujie/project/material/EDM/edm_bondgraph/outputs/edm_qm9_96_5 --start_epoch 1400\
 --test_epochs 25 --ema_decay 0.9999



# drugs-BG
/python main_geom_drugs.py --n_epochs 42 --exp_name edm_geom_drugs_bondgraph --n_stability_samples 100 --diffusion_noise_schedule polynomial_2\
 --diffusion_steps 1000 --diffusion_noise_precision 1e-5 --diffusion_loss_type l2 --batch_size 8 --nf 64 --n_layers 4 --lr 1e-4\
 --normalize_factors [1,4,10] --test_epochs 1 --ema_decay 0.9999 --normalization_factor 1 --model egnn_dynamics --visualize_every_batch 10000\
 --start_epoch 44\


