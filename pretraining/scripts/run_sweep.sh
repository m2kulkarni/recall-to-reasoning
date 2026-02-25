#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --account=kempner_pehlevan_lab
#SBATCH --output=/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/logs/%A_%a_%x.out
#SBATCH --error=/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/logs/%A_%a_%x.err
#SBATCH --nodes=1             
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --time=72:00:00
#SBATCH --mem=250GB		
#SBATCH --partition=kempner_h100
#SBATCH --spread-job
#SBATCH --array=0

# Parse arguments
base_config=${1}
sweep_config=${2}
base_config_path=$(realpath $base_config)
sweep_config_path=$(realpath $sweep_config)

# Check if files exist
if [ ! -f "$base_config" ]; then
    echo "Error: Base config file '$base_config' not found"
    exit 1
fi

if [ ! -f "$sweep_config" ]; then
    echo "Error: Sweep config file '$sweep_config' not found"
    exit 1
fi

module load cuda
module load cudnn
module load gcc/12.2.0-fasrc01

cd /n/home01/mkulkarni/projects/M1
source ~/.bashrc
conda activate kms

USER=$(whoami)

export CHECKPOINTS_PATH="/n/netscratch/pehlevan_lab/Everyone/${USER}/proj-inference-scaling/checkpoints"

python pretraining/scripts/sweep.py --base_config="$base_config_path" --sweep_config="$sweep_config_path" 
