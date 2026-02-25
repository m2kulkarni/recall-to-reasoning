#!/bin/bash
#SBATCH --job-name=scaling_infer
#SBATCH --partition=kempner
#SBATCH --account=kempner_pehlevan_lab
#SBATCH --gpus=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --output=/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/logs/%A_%a_%x.out
#SBATCH --error=/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/logs/%A_%a_%x.err
#SBATCH --array=0-2

module load cuda
module load cudnn
module load gcc/12.2.0-fasrc01

cd /n/home01/mkulkarni/projects/M1
source ~/.bashrc
conda activate kms

SCALING_TYPE=${1:-"sequential"}
EXTRA_ARGS="${@:2}"

SIZE="500M"       # "" = all
MODEL=""      # "" = all
PERCENT=""      # "" = all
RUNS_FILE="pretraining/inference/seq.jsonl"

LINE=$(jq -r \
  --arg SIZE "$SIZE" \
  --arg MODEL "$MODEL" \
  --arg PERCENT "$PERCENT" '
  select(
    (($SIZE=="")    or .size==$SIZE) and
    (($MODEL=="")   or .model==$MODEL) and
    (($PERCENT=="") or .percent == ($PERCENT|tonumber))
  )
  | [.run_id, .run_name, .save_dir] | @tsv
' "$RUNS_FILE" | sed -n "$((SLURM_ARRAY_TASK_ID+1))p")

IFS=$'\t' read -r RUN_ID RUN_NAME CKPT <<< "$LINE"

echo "Starting $SCALING_TYPE scaling inference..."
echo "Run ID: $RUN_ID"
echo "Run Name: $RUN_NAME"  
echo "Checkpoint: $CKPT"
echo "Extra Args: $EXTRA_ARGS"

python pretraining/inference/sequential_scaling.py \
    --run_id "$RUN_ID" \
    --run_name "$RUN_NAME" \
    --checkpoint_path "$CKPT" \
    --project "olmo-debug" \
    --entity "m2kulkarni-research" \
    --wandb \
    --temperature 0.8 \
    --dataset "gsm8k"
    $EXTRA_ARGS

# python pretraining/inference/sequential_scaling.py \
#     --run_id "$RUN_ID" \
#     --run_name "$RUN_NAME" \
#     --checkpoint_path "$CKPT" \
#     --project "olmo-debug" \
#     --entity "m2kulkarni-research" \
#     --wandb \
#     --temperature 0.8 \
#     --dataset "math"
#     $EXTRA_ARGS
#
# echo "Scaling inference completed!"
