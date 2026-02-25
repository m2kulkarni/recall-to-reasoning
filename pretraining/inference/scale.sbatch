#!/bin/bash
#SBATCH --job-name=scaling_infer
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_pehlevan_lab
#SBATCH --gpus=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=48:00:00
#SBATCH --output=/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/logs/%A_%a_%x.out
#SBATCH --error=/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/logs/%A_%a_%x.err
#SBATCH --array=0-2

module load cuda
module load cudnn
module load gcc/12.2.0-fasrc01

cd /n/home01/mkulkarni/projects/M1
source ~/.bashrc
conda activate kms

SCALING_TYPE=${1:-"parallel"}
EXTRA_ARGS="${@:2}"

SIZE="150M"       # "" = all
MODEL=""      # "" = all
PERCENT="25"      # "" = all
RUNS_FILE="pretraining/inference/runs.jsonl"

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

if [ "$SCALING_TYPE" = "parallel" ]; then
    echo "Running parallel scaling..."
    python pretraining/inference/parallel_scaling.py \
        --run_id "$RUN_ID" \
        --run_name "$RUN_NAME" \
        --checkpoint_path "$CKPT" \
        --project "olmo-debug" \
        --entity "m2kulkarni-research" \
        --temperature 0.8 \
        $EXTRA_ARGS
fi


echo "Scaling inference completed!"

# case $SLURM_ARRAY_TASK_ID in
#     0)
#         python pretraining/inference/sequential_scaling.py --checkpoint_path "/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/checkpoints/OLMo-150M-as_mmqa_omi2-as_reasoning_openthoughts_openr1/step4196-unsharded" --dataset gsm8k
#         ;;
#     1)
#         python pretraining/inference/sequential_scaling.py --checkpoint_path "/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/checkpoints/OLMo-150M-as_mmqa_omi2-as_reasoning_openthoughts_openr1/step4196-unsharded" --dataset math
#         ;;
#     2)
#         python pretraining/inference/sequential_scaling.py --checkpoint_path "/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/checkpoints/OLMo-300M-as_mmqa_omi2-as_reasoning_openthoughts_openr1-GDN83/step4196-unsharded/" --dataset gsm8k
#         ;;
#     3)
#         python pretraining/inference/sequential_scaling.py --checkpoint_path "/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/checkpoints/OLMo-300M-as_mmqa_omi2-as_reasoning_openthoughts_openr1-GDN83/step4196-unsharded/" --dataset math
#         ;;
#     4)
#         python pretraining/inference/sequential_scaling.py --checkpoint_path "/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/checkpoints/OLMo-500M-as_mmqa_omi2-as_reasoning_openthoughts_openr1-GDN83/step4196-unsharded/" --dataset gsm8k
#         ;;
#     5)
#         python pretraining/inference/sequential_scaling.py --checkpoint_path "/n/netscratch/pehlevan_lab/Everyone/mkulkarni/proj-inference-scaling/checkpoints/OLMo-500M-as_mmqa_omi2-as_reasoning_openthoughts_openr1-GDN83/step4196-unsharded/" --dataset math
#         ;;
# esac
