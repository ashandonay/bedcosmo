#!/bin/bash
#SBATCH -C gpu
#SBATCH -A desi
#SBATCH --job-name=nmc
#SBATCH --ntasks-per-node=1     # 1 primary Slurm task per node
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=1       # Nested MC EIG runs in one process on one GPU
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
# Note: --time, --qos, and --nodes are set by submit.sh via sbatch CLI flags

BED_PROJECT_ROOT="${BED_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-}}"
JOB_LOGGING_HELPER="$BED_PROJECT_ROOT/scripts/job_logging.sh"
if [ ! -f "$JOB_LOGGING_HELPER" ]; then
    echo "Error: shared job logging helper not found: $JOB_LOGGING_HELPER"
    exit 1
fi
source "$JOB_LOGGING_HELPER"

# Capture all stdout/stderr in a single log file inside the MLflow run (BED_JOB_LOG_DIR
# is set by submit.sh), and record start/end in the universal jobs log.
mkdir -p "$BED_JOB_LOG_DIR"
JOB_LOG="${BED_JOB_LOG_DIR}/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
exec > >(tee -a "$JOB_LOG") 2>&1
jobs_log_track "$SLURM_JOB_ID"

# vnmc runs afterany the job that trains its flow (BED_TRAIN_LOG, set by submit.sh); only go on if
# that completed.
if [ -n "${BED_TRAIN_LOG:-}" ] && ! grep -q "completed\.$" "$BED_TRAIN_LOG"; then
    echo "The training did not complete ($BED_TRAIN_LOG). Skipping the estimate."
    JOB_SKIPPED="the flow's training did not complete"
    exit 0
fi

echo "=========================================="
echo "SLURM Job Started"
echo "=========================================="
echo "Job ID:       $SLURM_JOB_ID"
echo "Job Name:     $SLURM_JOB_NAME"
echo "Start Time:   $(date '+%Y-%m-%d %H:%M:%S')"
echo ""
print_bed_cli_overrides
echo "=========================================="
echo ""

module load conda
conda activate bedcosmo

# Prefer torch's bundled cuBLAS over system libraries to avoid CUBLAS_STATUS_INVALID_VALUE
# errors from CUDA version mismatches after NERSC system updates
CUBLAS_LIB="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cublas/lib"
if [ -d "$CUBLAS_LIB" ]; then
    export LD_LIBRARY_PATH="$CUBLAS_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Reduce JAX/XLA upfront GPU reservation to lower OOM risk.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Arguments are submit.sh's resolved argv (train_args.yaml block, CLI overrides, --attach-run-id).
srun python -m bedcosmo.nmc "$@"
