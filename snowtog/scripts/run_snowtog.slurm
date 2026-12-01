#!/usr/bin/env bash
# Edit the lines below for your cluster (account, GPU partition, qos).
#SBATCH --account=your-account
#SBATCH --partition=your-gpu-partition
#SBATCH --qos=your-qos
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --job-name=snowtog
#SBATCH --output=output/snowtog_%j.out
#SBATCH --error=output/snowtog_%j.err


# Submit from the snowtog folder:  bash run_snowtog.slurm  (or sbatch run_snowtog.slurm)
set -eo pipefail   # stop at the first failed step

# Run via bash: create output/ (Slurm won't create the log folder) and submit this script.
if [ -z "$SLURM_JOB_ID" ]; then
    mkdir -p output
    exec sbatch "$0" "$@"
fi

ENV_NAME=snowtog
IMAGES=photos
LABELS=labels.csv
EPOCHS=50
BATCH_SIZE=64
LR=1e-4

# Each run: "<split-by> <test-group> <output name>". Train on one winter/camera, test on the other.
RUNS=(
    "winter 2022-2023 w1"
    "winter 2021-2022 w2"
    # "camera cam1234 c1"
)

# Load conda however your cluster exposes it (module load miniconda3, source ~/miniconda3/etc/profile.d/conda.sh, ...)
# module load miniconda3
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export HF_HUB_OFFLINE=1   # weights come from pretrained/, never the internet

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "Using Python: $(which python)"
nvidia-smi || echo "No GPU visible (training will use CPU)"
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

if [ ! -f pretrained/mobilenetv3_small_100.lamb_in1k.safetensors ]; then
    echo "Missing pretrained weights: run 'python download_pretrained.py' on a login node first" >&2
    exit 1
fi

WORKERS=${SLURM_CPUS_PER_TASK:-4}
for run in "${RUNS[@]}"; do
    read -r SPLIT_BY TEST_GROUP NAME <<< "$run"
    echo "===== $NAME: --split-by $SPLIT_BY --test-group $TEST_GROUP ($(date)) ====="
    python train.py --labels "$LABELS" --images "$IMAGES" --split-by "$SPLIT_BY" \
        --test-group "$TEST_GROUP" --out "output/model_$NAME" \
        --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --lr "$LR" --num-workers "$WORKERS"
    python evaluate.py --labels "$LABELS" --images "$IMAGES" \
        --model-dir "output/model_$NAME" --out "output/eval_$NAME.csv"
done

echo "Finished $(date)"
