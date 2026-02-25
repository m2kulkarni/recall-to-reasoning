#!/bin/bash
#SBATCH --job-name=tokenize
#SBATCH --partition=seas_compute
#SBATCH --account=pehlevan_lab
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=23:00:00
#SBATCH --output=/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/logs/%A_%x_%a.out
#SBATCH --error=/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/logs/%A_%x_%a.err

cd /n/home01/mkulkarni/projects/M1
source ~/.bashrc
conda activate kms

# Debug info
echo "SLURM_CPUS_PER_TASK: $SLURM_CPUS_PER_TASK"
echo "SLURM_ARRAY_TASK_COUNT: $SLURM_ARRAY_TASK_COUNT"  
echo "SLURM_ARRAY_TASK_ID: $SLURM_ARRAY_TASK_ID"
echo "Working directory: $(pwd)"

# Run the OpenThoughts tokenization
echo "Running MMQA and OMI2"
python pretraining/data/metamath_to_tokens.py
python pretraining/data/openmath2_to_tokens.py

# python pretraining/data/openthoughts_to_tokens.py
# python pretraining/data/openr1_to_tokens.py