#!/bin/bash
#SBATCH --partition=a100
#SBATCH --job-name=eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1


module load conda/3-2020.07 cudnn/12 gcc/11.4.0 
source activate mlff


/python eval_analyze.py --model_path outputs/edm_qm9_96_5\
 --n_samples 10000



