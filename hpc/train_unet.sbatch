#!/bin/bash
# Train the 3D U-Net (unet_3d.py) on one GPU of a Slurm cluster.
#
#   sbatch hpc/train_unet.sbatch                      # from the repository folder
#   OUT=/scratch/$USER/unet3d ITERS=6000 sbatch hpc/train_unet.sbatch
#   ARGS="--batch 4 --base 12" sbatch hpc/train_unet.sbatch   # other training options
#
# The job resumes by itself: Slurm warns it 5 minutes before the time limit
# (--signal), the training saves a checkpoint and stops, and the job puts
# itself back in the queue; the same command then continues from the
# checkpoint. Edit the #SBATCH lines and the environment setup for your
# cluster (account or partition, GPU type, module names or container).
#SBATCH --job-name=unet3d
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=unet3d_%j.out
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
set -uo pipefail

OUT=${OUT:-$PWD/models/run_$SLURM_JOB_ID}
ITERS=${ITERS:-6000}
ARGS=${ARGS:---batch 8 --patch 48 96 96 --base 16 --synthetic 64 --val 8 --amp}

# Environment: one of
#   module load python cuda && source .venv/bin/activate      (a venv made with: pip install -r requirements.txt torch)
#   apptainer exec --nv cell-seg.sif ...                       (the Docker image, converted with apptainer build)
PYTHON=${PYTHON:-python}

nvidia-smi --query-gpu=name,memory.total --format=csv || true
# shellcheck disable=SC2086
$PYTHON unet_3d.py train -o "$OUT" --iterations "$ITERS" --workers "$SLURM_CPUS_PER_TASK" $ARGS &
pid=$!

# On the warning: let the training save and stop, then requeue this job.
trap 'echo "time limit near: checkpointing"; kill -USR1 $pid; wait $pid; scontrol requeue "$SLURM_JOB_ID"; exit 0' USR1
wait $pid
exit $?
