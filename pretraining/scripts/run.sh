#!/bin/bash
#SBATCH --job-name=pretrain
#SBATCH --account=kempner_pehlevan_lab
#SBATCH --output=/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/logs/%A_%x.out
#SBATCH --error=/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/logs/%A_%x.err
#SBATCH --nodes=1             
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00
#SBATCH --mem=250GB		
#SBATCH --partition=kempner_h100

module load cuda
module load cudnn
module load gcc/12.2.0-fasrc01

config_file=${1:-"pretraining/configs/RL-150M.yaml"}
full_config_file=$(realpath ${config_file})
echo "Running with config file: ${full_config_file}"

cd /n/home01/mkulkarni/projects/M1
source ~/.bashrc
conda activate kms

torchrun --nproc_per_node=2 --standalone OLMo/scripts/train.py ${full_config_file}
