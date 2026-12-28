#!/bin/bash

# Unified submit script: auto-detects SLURM availability and dispatches accordingly.
# Usage: ./submit.sh <job_type> [cosmo_exp] [id] [arguments...]

set -e  # Exit on error

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export BED_PROJECT_ROOT="$PROJECT_ROOT"

# Ensure SCRATCH is set (used for MLflow storage, logs, etc.)
if [ -z "${SCRATCH:-}" ]; then
    export SCRATCH="$HOME/scratch"
    echo "SCRATCH was unset; set to: $SCRATCH"
fi
source "$PROJECT_ROOT/scripts/job_logging.sh"

# Check if job type is provided
if [ $# -eq 0 ]; then
    echo "Error: Job type is required"
    echo ""
    echo "Usage: ./submit.sh <job_type> [cosmo_exp] [model_or_id] [arguments...]"
    echo ""
    echo "Available job types:"
    echo "  train                - Training job"
    echo "  eval                 - Evaluation job"
    echo "  resume               - Resume training job"
    echo "  restart              - Restart training job"
    echo "  grid                 - Grid-based EIG calculation (CPU or GPU node)"
    echo "  nmc                  - Nested Monte Carlo EIG over the design pool, without training a flow"
    echo "                         (Gaussian likelihoods; reads train_args.yaml like train; one GPU)"
    echo "                         Options: --n-outer (2000), --n-inner (1000000), --chunk-size (10000), --exclude-nominal"
    echo "                         or --budget T (pilot on 10%, then the MSE-optimal n_outer x n_inner = T)"
    echo "                         Optional: --nf-eig-data; add --nf-checkpoint PATH.pt (+ run id) for NF posteriors, else EIG-only + grid posterior"
    echo "  vnmc                 - Variational NMC, for posteriors too narrow for nmc: trains a flow like train, then"
    echo "                         runs nmc with the inner draws taken from it (a second job, on one GPU)."
    echo "                         --proposal-run <id> takes that training run's flow and skips the training."
    echo "                         Options: train's, and --n-outer (2000), --n-inner (256), --chunk-size,"
    echo "                         --exclude-nominal, --proposal-step for the estimate; --eval-time for its SLURM limit"
    echo ""
    echo "Grid options:"
    echo "  --node-type <cpu|gpu> - SLURM node type for grid jobs (default: cpu). This selects the node;"
    echo "                         --device alone does not (use --node-type gpu for GPU nodes)."
    echo ""
    echo "Available cosmo_models:"
    echo "  base, base_omegak, base_w, base_w_wa, base_omegak_w_wa"
    echo ""
    echo "The script will load default parameters from <cosmo_exp>/train_args.yaml"
    echo "for the specified cosmo_model. Command-line arguments will override YAML defaults."
    echo ""
    echo "Execution mode options:"
    echo "  --local              - Force local execution (torchrun) even if SLURM is available"
    echo "  --slurm              - Force SLURM submission even if sbatch is not detected"
    echo "  (default: auto-detect based on sbatch availability)"
    echo ""
    echo "SLURM options:"
    echo "  --time <HH:MM[:SS]> - SLURM time limit (default: 00:30)"
    echo "  --queue <qos>       - SLURM QOS/queue (default: regular)"
    echo "  --nodes <N>         - Number of nodes (default: 1)"
    echo "  --exclude <nodes>   - Exclude specific SLURM nodes"
    echo ""
    echo "Local options:"
    echo "  --gpus <N>          - GPUs / torchrun processes (default: auto-detect)"
    echo "  --omp-threads <N>   - Set OMP_NUM_THREADS"
    echo ""
    echo "Common options:"
    echo "  --gpus <N>          - SLURM: overrides gpus-per-node; Local: sets nproc_per_node"
    echo "  --debug             - Use debug queue + 'debug' MLflow experiment (for train/restart)"
    echo "  --no-eval           - Disable auto-eval (on by default, off for --debug)"
    echo "  --eval-<arg> <val>  - Pass args to auto-eval (e.g. --eval-n-evals 5). An eval job takes them with"
    echo "                        or without the prefix. --eval-step is evaluate.py's own name: never drop its prefix."
    echo "  --eval-time <HH:MM> - SLURM time limit for the job after training: auto-eval, or vnmc's estimate"
    echo "                        (default: 00:30)"
    echo "  --prior <name>      - Select a NumVisits empirical prior (default: desi8)"
    echo "  --prior-<field> <v> - Override a prior_args.yaml field (e.g. --prior-template-source eazy6,"
    echo "                        --prior-reduced-templates t7,t10, --prior-density-type flow)."
    echo "                        Reserved: --prior-args-path, --prior-flow-path (top-level train flags)."
    echo "  --design-<field> <v> - Override a design_args.yaml field; value parsed as YAML"
    echo "                        (e.g. --design-sum-lower 1000, --design-lower [50,80,170,170,140,140])."
    echo "                        Must already be a field of the YAML."
    echo "  --design-input-path <path> - Select a design pool .npz archive or its directory"
    echo "  --design-args-path <path> - Select a design YAML for a pool, grid, or nominal design"
    echo "  --marginal          - (eval only) Run ONLY the marginal EIG loop (+ per-subset plots),"
    echo "                        skipping the full joint EIG pipeline. Needs --marginal-eig-subsets"
    echo "                        (or marginal_eig_subsets in eval_args.yaml). Other --marginal-* args apply."
    echo "  --grid              - (eval only) Dispatch a sibling CPU grid job in parallel with NF eval"
    echo "                        Unprefixed --<arg> are forwarded to BOTH eval and grid jobs."
    echo "  --grid-eig-data <p> - (eval only, without --grid) Overlay an existing grid eig_data JSON"
    echo "                        on the NF eval. Pass-through to evaluate.py."
    echo "  --grid-<arg> <val>  - Override args for the grid job only (wins over unprefixed --<arg>)"
    echo "  --grid-time <HH:MM> - SLURM time limit for sibling grid job (default: same as --time)"
    echo "  --note \"<text>\"     - Reminder written with this job's entry in \$SCRATCH/bedcosmo/<cosmo_exp>/jobs.log"
    echo "  --optimize-design   - (train, nmc) Optimize the design over design_args' region. train: the designs"
    echo "                        train along with the flow; nmc: they climb the likelihood's own bound."
    echo "                        Tune with --optimize-* (see README; the two jobs' defaults differ)."
    echo "  --log-usage, --profile, --restart-optimizer"
    echo ""
    echo "Logs: each job's full log goes to its MLflow run's artifacts/logs/ (standalone grid:"
    echo "  <grid output dir>/logs/). \$SCRATCH/bedcosmo/<cosmo_exp>/jobs.log records every job's"
    echo "  queue, start and end (COMPLETED/FAILED/STOPPED/SKIPPED) with the path to its full log."
    echo ""
    echo "Examples:"
    echo "  ./submit.sh train num_tracers base"
    echo "  ./submit.sh train num_tracers base --time 04:00 --queue regular"
    echo "  ./submit.sh train num_tracers base --local --gpus 2"
    echo "  ./submit.sh eval num_tracers abc123"
    echo "  ./submit.sh resume num_tracers abc123 5000 --time 01:00 --queue regular"
    echo "  ./submit.sh restart num_tracers abc123 10000"
    echo "  ./submit.sh grid num_visits bb --param-pts 1000 --feature-pts 500"
    echo "  ./submit.sh grid num_visits --cosmo-model bb --param-pts 1000 --feature-pts 500"
    echo "  ./submit.sh grid num_visits --node-type gpu --cosmo-model bb --param-pts 1000 --feature-pts 500"
    echo "  ./submit.sh grid num_visits --param-pts 500 --nf-eig-data /path/to/eig_data_nf.json"
    echo "  ./submit.sh grid num_visits --param-pts 500 --nf-eig-data /path/to/eig_data_nf.json --nf-checkpoint /path/to/checkpoint_rank_0_50000.pt"
    echo "    (new checkpoints embed nf_init_config; old .pt files also need --nf-overlay-run-id)"
    echo "  ./submit.sh eval num_visits <run_id> --grid --grid-param-pts 2000 --grid-feature-pts 800"
    echo "  ./submit.sh eval num_visits <run_id> --marginal --marginal-eig-subsets '[[\"log_c_scale\",\"z\"]]'"
    echo "  ./submit.sh train num_tracers base_w_wa --initial-lr 0.0001 --log-usage"
    echo "  ./submit.sh train num_visits empirical --note \"bins16, compare to 38be41a6\""
    echo "  ./submit.sh vnmc num_visits empirical --time 06:00 --eval-time 01:30"
    echo "  ./submit.sh vnmc num_visits empirical --proposal-run <run_id> --n-inner 4096"
    exit 1
fi

JOB_TYPE=$1
shift  # Remove job type from arguments

# The invocation as typed, for the universal jobs log (--note is recorded on its own line).
SUBMIT_CMD="./submit.sh $JOB_TYPE"
NOTE=""
_submit_args=("$@")
for ((i=0; i<${#_submit_args[@]}; i++)); do
    if [ "${_submit_args[$i]}" = "--note" ]; then
        i=$((i+1))
        continue
    fi
    SUBMIT_CMD+=" $(printf '%q' "${_submit_args[$i]}")"
done

# ──────────────────────────────────────────────────────────────────────
# Mode detection (auto, --local, or --slurm)
# ──────────────────────────────────────────────────────────────────────
FORCE_LOCAL=false
FORCE_SLURM=false

# ──────────────────────────────────────────────────────────────────────
# Initialize variables
# ──────────────────────────────────────────────────────────────────────
DEFAULT_COSMO_EXP="num_tracers"
COSMO_EXP=""
COSMO_MODEL=""
RUN_ID=""
RESUME_ID=""
RESTART_ID=""
RESUME_STEP=""
RESTART_STEP=""
RESTART_CHECKPOINT=""
LOG_USAGE=false
PROFILE=false
DEBUG=false
RESTART_OPTIMIZER=false
AUTO_EVAL=true
AUTO_EVAL_SET_BY_USER=false
EVAL_TIME="00:30"
EVAL_EXTRA_ARGS=()  # Args prefixed with --eval- to pass to the eval, auto-eval or nmc job
VNMC=false  # Follow the training job with an nmc job that takes its inner draws from the flow
GRID_NODE_TYPE="cpu"  # For grid jobs: cpu or gpu SLURM node
GRID=false  # Eval --grid flag: also dispatch a sibling grid job
GRID_TIME=""  # SLURM time for sibling grid job (defaults to SLURM_TIME if unset)
GRID_EXTRA_ARGS=()  # Args prefixed with --grid- to pass to the sibling grid job

# New unified options
SLURM_TIME="00:30"
SLURM_QUEUE="regular"
SLURM_NODES="1"

# Local-specific options
GPUS=""
GPUS_SET_BY_USER=false
QUEUE_SET_BY_USER=false
OMP_THREADS=""

declare -A CLI_ARGS  # Associative array for YAML override detection (last value wins)
CLI_ARGS_LIST=()     # Indexed array preserving all CLI args (supports repeated keys)
POSITIONAL_ARGS=()
SBATCH_ARGS=()

# ──────────────────────────────────────────────────────────────────────
# Parse named arguments
# ──────────────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    # vnmc has one command line for two jobs: nmc's own flags must not reach the training.
    if [ "$JOB_TYPE" = "vnmc" ] && [[ "$1" =~ ^--(n-outer|n-inner|chunk-size|exclude-nominal|proposal-step)$ ]]; then
        set -- "--eval-${1#--}" "${@:2}"
    fi
    case $1 in
        --local)
            FORCE_LOCAL=true
            shift 1
            ;;
        --slurm)
            FORCE_SLURM=true
            shift 1
            ;;
        --time)
            SLURM_TIME="$2"
            shift 2
            ;;
        --queue)
            SLURM_QUEUE="$2"
            QUEUE_SET_BY_USER=true
            shift 2
            ;;
        --nodes)
            SLURM_NODES="$2"
            shift 2
            ;;
        --cosmo-exp)
            COSMO_EXP="$2"
            shift 2
            ;;
        --cosmo-model)
            COSMO_MODEL="$2"
            shift 2
            ;;
        --run-id)
            RUN_ID="$2"
            shift 2
            ;;
        --resume-id)
            RESUME_ID="$2"
            shift 2
            ;;
        --restart-id)
            RESTART_ID="$2"
            shift 2
            ;;
        --resume-step)
            RESUME_STEP="$2"
            shift 2
            ;;
        --restart-step)
            RESTART_STEP="$2"
            shift 2
            ;;
        --restart-checkpoint)
            RESTART_CHECKPOINT="$2"
            shift 2
            ;;
        --gpus)
            GPUS="$2"
            GPUS_SET_BY_USER=true
            shift 2
            ;;
        --omp-threads)
            OMP_THREADS="$2"
            shift 2
            ;;
        --log-usage)
            LOG_USAGE=true
            shift 1
            ;;
        --profile)
            PROFILE=true
            shift 1
            ;;
        --debug)
            DEBUG=true
            shift 1
            ;;
        --restart-optimizer)
            RESTART_OPTIMIZER=true
            shift 1
            ;;
        --note)
            NOTE="$2"
            shift 2
            ;;
        --auto-eval)
            AUTO_EVAL=true
            AUTO_EVAL_SET_BY_USER=true
            shift 1
            ;;
        --no-eval)
            AUTO_EVAL=false
            shift 1
            ;;
        --eval-time)
            EVAL_TIME="$2"
            shift 2
            ;;
        --node-type)
            GRID_NODE_TYPE="$2"
            shift 2
            ;;
        --grid)
            GRID=true
            shift 1
            ;;
        --grid-time)
            GRID_TIME="$2"
            shift 2
            ;;
        --grid-eig-data)
            # Pass-through to the eval job (overlay an existing grid eig_data file).
            CLI_ARGS["grid-eig-data"]="$2"
            CLI_ARGS_LIST+=("--grid-eig-data" "$2")
            shift 2
            ;;
        --grid-*)
            grid_key="${1#--grid-}"
            if [[ $# -gt 1 ]] && [[ ! $2 =~ ^-- ]]; then
                GRID_EXTRA_ARGS+=("--$grid_key" "$2")
                shift 2
            else
                GRID_EXTRA_ARGS+=("--$grid_key")
                shift 1
            fi
            ;;
        --exclude)
            SBATCH_ARGS+=("--exclude=$2")
            shift 2
            ;;
        --train-time)
            SLURM_TIME="$2"
            shift 2
            ;;
        --train-queue)
            SLURM_QUEUE="$2"
            QUEUE_SET_BY_USER=true
            shift 2
            ;;
        --train-nodes)
            SLURM_NODES="$2"
            shift 2
            ;;
        --train-*)
            # Train-specific args: strip train- prefix and treat as CLI arg
            train_key="${1#--train-}"
            if [[ $# -gt 1 ]] && [[ ! $2 =~ ^-- ]]; then
                CLI_ARGS["$train_key"]="$2"
                CLI_ARGS_LIST+=("--$train_key" "$2")
                shift 2
            else
                CLI_ARGS["$train_key"]="true"
                CLI_ARGS_LIST+=("--$train_key")
                shift 1
            fi
            ;;
        --eval-*)
            # Eval-specific args: strip eval- prefix and collect for this eval job, or for auto-eval
            eval_key="${1#--eval-}"
            if [ "$eval_key" = "step" ]; then
                eval_key="eval-step"  # evaluate.py's own name for it
            fi
            if [ "$JOB_TYPE" = "eval" ]; then
                CLI_ARGS["$eval_key"]="true"  # leave out eval_args.yaml's value
            fi
            if [[ $# -gt 1 ]] && [[ ! $2 =~ ^-- ]]; then
                EVAL_EXTRA_ARGS+=("--$eval_key" "$2")
                shift 2
            else
                EVAL_EXTRA_ARGS+=("--$eval_key")
                shift 1
            fi
            ;;
        --*)
            # Store CLI argument (will override YAML defaults, assumed to be for train)
            key="${1#--}"
            # Check if next arg is a value or another flag
            if [[ $# -gt 1 ]] && [[ ! $2 =~ ^-- ]]; then
                CLI_ARGS["$key"]="$2"
                CLI_ARGS_LIST+=("--$key" "$2")
                shift 2
            else
                # Boolean flag
                CLI_ARGS["$key"]="true"
                CLI_ARGS_LIST+=("--$key")
                shift 1
            fi
            ;;
        *)
            POSITIONAL_ARGS+=("$1")
            shift 1
            ;;
    esac
done

# ──────────────────────────────────────────────────────────────────────
# Resolve execution mode
# ──────────────────────────────────────────────────────────────────────
if [ "$FORCE_LOCAL" = true ] && [ "$FORCE_SLURM" = true ]; then
    echo "Error: --local and --slurm are mutually exclusive"
    exit 1
fi

if [ "$FORCE_LOCAL" = true ]; then
    EXECUTION_MODE="local"
elif [ "$FORCE_SLURM" = true ]; then
    EXECUTION_MODE="slurm"
elif command -v sbatch &> /dev/null; then
    EXECUTION_MODE="slurm"
else
    EXECUTION_MODE="local"
fi

# Normalize --time: append :00 if only HH:MM given
if [[ "$SLURM_TIME" =~ ^[0-9]+:[0-9]+$ ]]; then
    SLURM_TIME="${SLURM_TIME}:00"
fi
if [[ "$EVAL_TIME" =~ ^[0-9]+:[0-9]+$ ]]; then
    EVAL_TIME="${EVAL_TIME}:00"
fi
if [[ "$GRID_TIME" =~ ^[0-9]+:[0-9]+$ ]]; then
    GRID_TIME="${GRID_TIME}:00"
fi

# --debug implies SLURM debug queue (unless --queue was explicitly set)
if [ "$DEBUG" = true ] && [ "$QUEUE_SET_BY_USER" = false ]; then
    SLURM_QUEUE="debug"
fi

# --debug disables auto-eval (unless --auto-eval was explicitly passed)
if [ "$DEBUG" = true ] && [ "$AUTO_EVAL_SET_BY_USER" = false ]; then
    AUTO_EVAL=false
fi

echo "Execution mode: $EXECUTION_MODE"

# ──────────────────────────────────────────────────────────────────────
# Positional argument fallback logic
# ──────────────────────────────────────────────────────────────────────
if [ -z "$COSMO_EXP" ] && [ ${#POSITIONAL_ARGS[@]} -gt 0 ]; then
    COSMO_EXP="${POSITIONAL_ARGS[0]}"
    POSITIONAL_ARGS=("${POSITIONAL_ARGS[@]:1}")
fi

case $JOB_TYPE in
    eval)
        if [ -z "$RUN_ID" ] && [ ${#POSITIONAL_ARGS[@]} -gt 0 ]; then
            RUN_ID="${POSITIONAL_ARGS[0]}"
            POSITIONAL_ARGS=("${POSITIONAL_ARGS[@]:1}")
        fi
        ;;
    resume)
        if [ -z "$RESUME_ID" ] && [ ${#POSITIONAL_ARGS[@]} -gt 0 ]; then
            RESUME_ID="${POSITIONAL_ARGS[0]}"
            POSITIONAL_ARGS=("${POSITIONAL_ARGS[@]:1}")
        fi
        if [ -z "$RESUME_STEP" ] && [ ${#POSITIONAL_ARGS[@]} -gt 0 ]; then
            RESUME_STEP="${POSITIONAL_ARGS[0]}"
            POSITIONAL_ARGS=("${POSITIONAL_ARGS[@]:1}")
        fi
        ;;
    restart)
        if [ -z "$RESTART_ID" ] && [ ${#POSITIONAL_ARGS[@]} -gt 0 ]; then
            RESTART_ID="${POSITIONAL_ARGS[0]}"
            POSITIONAL_ARGS=("${POSITIONAL_ARGS[@]:1}")
        fi
        if [ -z "$RESTART_STEP" ] && [ -z "$RESTART_CHECKPOINT" ] && [ ${#POSITIONAL_ARGS[@]} -gt 0 ]; then
            candidate="${POSITIONAL_ARGS[0]}"
            if [[ "$candidate" == *.pt ]] || [[ "$candidate" == *checkpoint* ]] || [[ "$candidate" == */* ]]; then
                RESTART_CHECKPOINT="$candidate"
            else
                RESTART_STEP="$candidate"
            fi
            POSITIONAL_ARGS=("${POSITIONAL_ARGS[@]:1}")
        fi
        ;;
    *)
        # No additional positional handling required
        ;;
esac

# Allow positional cosmo_model for job types that require it (including grid)
if [ -z "$COSMO_MODEL" ] && [ "$JOB_TYPE" != "eval" ] && [ "$JOB_TYPE" != "resume" ] && [ "$JOB_TYPE" != "restart" ] && [ ${#POSITIONAL_ARGS[@]} -gt 0 ]; then
    COSMO_MODEL="${POSITIONAL_ARGS[0]}"
    POSITIONAL_ARGS=("${POSITIONAL_ARGS[@]:1}")
fi

if [ -z "$COSMO_EXP" ]; then
    COSMO_EXP="$DEFAULT_COSMO_EXP"
fi

if [ ${#POSITIONAL_ARGS[@]} -gt 0 ]; then
    echo "Error: Unexpected positional arguments: ${POSITIONAL_ARGS[*]}"
    echo "Usage: ./submit.sh $JOB_TYPE [cosmo_exp] [id] [additional args...]"
    exit 1
fi

# ──────────────────────────────────────────────────────────────────────
# Validate required arguments
# ──────────────────────────────────────────────────────────────────────
if [ -z "$COSMO_EXP" ]; then
    echo "Error: cosmo_exp is required"
    echo "Usage: ./submit.sh $JOB_TYPE [cosmo_exp] [cosmo_model] [additional args...]"
    exit 1
fi

# cosmo_model is NOT required for eval/resume/restart; grid needs it only for num_visits
if [ -z "$COSMO_MODEL" ] && [ "$JOB_TYPE" != "eval" ] && [ "$JOB_TYPE" != "resume" ] && [ "$JOB_TYPE" != "restart" ] && [ "$JOB_TYPE" != "grid" ]; then
    echo "Error: --cosmo-model is required for $JOB_TYPE jobs"
    echo "Usage: ./submit.sh $JOB_TYPE [cosmo_exp] [cosmo_model] [additional args...]"
    echo "Available models: base, base_omegak, base_w, base_w_wa, base_omegak_w_wa"
    echo ""
    echo "Note: cosmo_model can be provided positionally after cosmo_exp."
    echo "Note: --cosmo-model is not needed for 'eval', 'resume', or 'restart' jobs (inferred from MLflow run)"
    exit 1
fi

if [ "$JOB_TYPE" = "grid" ] && [ "$COSMO_EXP" = "num_visits" ] && [ -z "$COSMO_MODEL" ]; then
    echo "Error: --cosmo-model is required for num_visits grid jobs"
    echo "Usage: ./submit.sh grid num_visits [cosmo_model] [additional args...]"
    echo "Available models: bb, bb_temp, empirical"
    echo ""
    echo "Note: cosmo_model can be provided positionally after cosmo_exp or via --cosmo-model."
    exit 1
fi

# ──────────────────────────────────────────────────────────────────────
# vnmc: a train job, then an nmc job that takes its inner draws from the trained flow. With
# --proposal-run the flow exists already, so only the nmc job is left.
# ──────────────────────────────────────────────────────────────────────
JOB_NAME="$JOB_TYPE"  # What the logs call the job
if [ "$JOB_TYPE" = "vnmc" ]; then
    if [[ -v CLI_ARGS["optimize-design"] ]] || [[ -v CLI_ARGS["budget"] ]]; then
        echo "Error: vnmc scores the design pool at --n-outer x --n-inner; it takes no --optimize-design or --budget"
        exit 1
    fi
    if [[ -v CLI_ARGS["proposal-run"] ]]; then
        JOB_TYPE="nmc"
    else
        JOB_TYPE="train"
        JOB_NAME="train"
        VNMC=true
        AUTO_EVAL=false
    fi
elif [[ -v CLI_ARGS["proposal-run"] ]]; then
    echo "Error: --proposal-run is a vnmc flag: ./submit.sh vnmc $COSMO_EXP $COSMO_MODEL --proposal-run ${CLI_ARGS["proposal-run"]}"
    exit 1
fi

# ──────────────────────────────────────────────────────────────────────
# Activate conda environment (needed for MLflow and YAML parsing)
# ──────────────────────────────────────────────────────────────────────
if [ "$EXECUTION_MODE" = "slurm" ]; then
    module load conda 2>/dev/null || true
fi

if [ "$CONDA_DEFAULT_ENV" = "bedcosmo" ]; then
    echo "Using existing conda environment: bedcosmo"
else
    # Source conda.sh to enable conda activate
    if [ -n "$CONDA_PREFIX" ] && [[ "$CONDA_PREFIX" == *"/envs/"* ]]; then
        CONDA_BASE="${CONDA_PREFIX%/envs/*}"
    else
        CONDA_BASE=$(conda info --base 2>/dev/null)
    fi
    if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    else
        eval "$(conda shell.bash hook 2>/dev/null)" || {
            echo "Error: conda not found. Please activate the bedcosmo env first: conda activate bedcosmo"
            exit 1
        }
    fi
    conda activate bedcosmo
    echo "Activated conda environment: bedcosmo"
fi

# Prefer conda env libraries (e.g. libstdc++) to avoid CXXABI / version conflicts with system libs
if [ -n "${CONDA_PREFIX:-}" ] && [ -d "$CONDA_PREFIX/lib" ]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# ──────────────────────────────────────────────────────────────────────
# Infer cosmo_model from MLflow when not provided (eval / resume / restart)
# ──────────────────────────────────────────────────────────────────────
if [ -z "$COSMO_MODEL" ]; then
    INFER_RUN_ID=""
    case "$JOB_TYPE" in
        eval)    INFER_RUN_ID="$RUN_ID" ;;
        resume)  INFER_RUN_ID="$RESUME_ID" ;;
        restart) INFER_RUN_ID="$RESTART_ID" ;;
    esac

    if [ -n "$INFER_RUN_ID" ]; then
        echo "Inferring cosmo_model from MLflow run ${INFER_RUN_ID}..."
        TEMP_STDERR=$(mktemp)
        set +e
        COSMO_MODEL=$(timeout 30 python3 -c "
import mlflow
import os
import sys
import warnings
from mlflow.tracking import MlflowClient

warnings.filterwarnings('ignore', category=FutureWarning)

mlflow.set_tracking_uri('file:' + os.environ['SCRATCH'] + '/bedcosmo/${COSMO_EXP}/mlruns')
client = MlflowClient()
try:
    run = client.get_run('${INFER_RUN_ID}')
    cosmo_model = run.data.params.get('cosmo_model', 'base')
    print(cosmo_model, flush=True)
except Exception as e:
    print(f'ERROR: {e}', file=sys.stderr)
    sys.exit(1)
" 2>"$TEMP_STDERR")
        PYTHON_EXIT_CODE=$?
        STDERR_CONTENT=$(cat "$TEMP_STDERR" 2>/dev/null)
        rm -f "$TEMP_STDERR"
        set -e

        if [ -n "$STDERR_CONTENT" ]; then
            echo "Warning from MLflow (non-fatal):" >&2
            echo "$STDERR_CONTENT" >&2
        fi

        if [ $PYTHON_EXIT_CODE -ne 0 ]; then
            if [ $PYTHON_EXIT_CODE -eq 124 ]; then
                echo "Error: Timeout while getting cosmo_model from run ${INFER_RUN_ID} (command took >30 seconds)"
            else
                echo "Error: Failed to get cosmo_model from run ${INFER_RUN_ID} (exit code: $PYTHON_EXIT_CODE)"
            fi
            if [ -n "$COSMO_MODEL" ]; then
                echo "Partial output: $COSMO_MODEL"
            fi
            if [ "$JOB_TYPE" = "eval" ]; then
                exit 1
            else
                echo "Warning: auto-eval may not load eval_args.yaml without cosmo_model"
                COSMO_MODEL=""
            fi
        else
            COSMO_MODEL=$(echo "$COSMO_MODEL" | tail -n 1 | xargs)

            if [ -z "$COSMO_MODEL" ]; then
                if [ "$JOB_TYPE" = "eval" ]; then
                    echo "Error: Could not extract cosmo_model from MLflow run ${INFER_RUN_ID}"
                    exit 1
                else
                    echo "Warning: Could not extract cosmo_model from MLflow run ${INFER_RUN_ID}; auto-eval may not load eval_args.yaml"
                fi
            else
                echo "Inferred cosmo_model: $COSMO_MODEL"
                echo ""
            fi
        fi
    fi
fi

# ──────────────────────────────────────────────────────────────────────
# MLflow run directory of an existing run (eval / resume). train and restart get theirs
# when the run is pre-created below. The job's full log goes into <run>/artifacts/logs/.
# ──────────────────────────────────────────────────────────────────────
JOB_RUN_ID=""
JOB_RUN_DIR=""
case "$JOB_TYPE" in
    eval)   JOB_RUN_ID="$RUN_ID" ;;
    resume) JOB_RUN_ID="$RESUME_ID" ;;
esac
if [ -n "$JOB_RUN_ID" ]; then
    JOB_RUN_DIR=$(mlflow_run_dir "$COSMO_EXP" "$JOB_RUN_ID")
fi

# ──────────────────────────────────────────────────────────────────────
# For eval --grid, derive the linked output paths in the run's artifacts.
# ──────────────────────────────────────────────────────────────────────
GRID_NF_PATH=""
GRID_GRID_PATH=""
if [ "$JOB_TYPE" = "eval" ] && [ "$GRID" = true ]; then
    if [[ -v CLI_ARGS["grid-eig-data"] ]] || [[ -v CLI_ARGS["nf-eig-data"] ]]; then
        echo "Error: --grid implies auto-generated sibling output paths; cannot combine with --grid-eig-data/--nf-eig-data"
        echo "       Drop --grid to overlay an existing grid eig_data file with a fresh NF eval."
        exit 1
    fi
    GRID_T=$(date +"%Y%m%d_%H%M%S")
    GRID_ARTIFACTS_DIR="$JOB_RUN_DIR/artifacts"
    mkdir -p "$GRID_ARTIFACTS_DIR"
    GRID_NF_PATH="$GRID_ARTIFACTS_DIR/eig_data_nf_${GRID_T}.json"
    GRID_GRID_PATH="$GRID_ARTIFACTS_DIR/eig_data_grid_${GRID_T}.json"
    echo "Eval --grid: linking sibling jobs via"
    echo "  NF output:   $GRID_NF_PATH"
    echo "  Grid output: $GRID_GRID_PATH"
    echo ""
fi

# ──────────────────────────────────────────────────────────────────────
# Load YAML config
# ──────────────────────────────────────────────────────────────────────
if [ "$JOB_TYPE" = "resume" ] || [ "$JOB_TYPE" = "restart" ]; then
    echo "$JOB_TYPE job: Skipping YAML config (parameters from MLflow or command-line)"
    YAML_ARGS=()
    CONFIG_FILE=""
elif [ "$JOB_TYPE" = "grid" ]; then
    echo "grid job: Skipping YAML config (all parameters via command-line)"
    YAML_ARGS=()
    CONFIG_FILE=""
elif [ "$JOB_TYPE" = "eval" ]; then
    CONFIG_FILE="$PROJECT_ROOT/experiments/${COSMO_EXP}/eval_args.yaml"
else
    CONFIG_FILE="$PROJECT_ROOT/experiments/${COSMO_EXP}/train_args.yaml"
fi

if [ -n "$CONFIG_FILE" ] && [ ! -f "$CONFIG_FILE" ]; then
    echo "Warning: Config file not found: $CONFIG_FILE"
    echo "Proceeding without default configuration..."
    YAML_ARGS=()
elif [ -n "$CONFIG_FILE" ]; then
    echo "Loading config from: $CONFIG_FILE"
    if [ -n "$COSMO_MODEL" ]; then
        echo "Using model: $COSMO_MODEL"
    else
        echo "Warning: COSMO_MODEL is empty, this may cause issues"
    fi

    YAML_ARGS=()
    YAML_ARG_COUNT=0

    TEMP_YAML_STDERR=$(mktemp)
    YAML_OUTPUT=$(python3 -c "
import yaml
import sys
import json
import warnings

warnings.filterwarnings('ignore')

try:
    with open('$CONFIG_FILE', 'r') as f:
        config = yaml.safe_load(f)

    if '$COSMO_MODEL' not in config:
        print(f'ERROR: Model $COSMO_MODEL not found in config file', file=sys.stderr)
        print(f'Available models: {list(config.keys())}', file=sys.stderr)
        sys.exit(1)

    model_config = config['$COSMO_MODEL']

    print(json.dumps(model_config))
except Exception as e:
    print(f'ERROR: Failed to parse YAML: {e}', file=sys.stderr)
    sys.exit(1)
" 2>"$TEMP_YAML_STDERR")
    YAML_EXIT_CODE=$?
    YAML_STDERR=$(cat "$TEMP_YAML_STDERR" 2>/dev/null)
    rm -f "$TEMP_YAML_STDERR"

    if [ $YAML_EXIT_CODE -ne 0 ]; then
        echo "Error: Failed to load YAML config for model '$COSMO_MODEL'"
        if [ -n "$YAML_STDERR" ]; then
            echo "$YAML_STDERR"
        fi
        if [ -n "$YAML_OUTPUT" ]; then
            echo "Output: $YAML_OUTPUT"
        fi
        exit 1
    fi

    while IFS="=" read -r key value; do
        # Convert underscores to hyphens for CLI flags (POSIX convention)
        key="${key//_/-}"

        # Skip if this key was provided via CLI (CLI overrides YAML)
        if [[ -v CLI_ARGS["$key"] ]]; then
            continue
        fi

        # An explicit design YAML takes precedence over the bundled pool default.
        if [[ "$key" == "design-input-path" && -v CLI_ARGS["design-args-path"] ]]; then
            continue
        fi
        if [[ "$key" == "prior" ]] && [[ -v CLI_ARGS["prior-args-path"] || -v CLI_ARGS["prior-flow-path"] ]]; then
            continue
        fi

        # Skip null/None values
        # Exception: for eval jobs, include fixed_design even if null
        if [ "$value" = "null" ] || [ "$value" = "None" ] || [ -z "$value" ]; then
            if [ "$JOB_TYPE" = "eval" ] && [ "$key" = "fixed_design" ]; then
                YAML_ARGS+=("--$key" "null")
                YAML_ARG_COUNT=$((YAML_ARG_COUNT + 1))
            fi
            continue
        fi

        if [ "$value" = "true" ]; then
            YAML_ARGS+=("--$key")
            YAML_ARG_COUNT=$((YAML_ARG_COUNT + 1))
        elif [ "$value" = "false" ]; then
            continue
        elif [[ "$value" == \[*\] ]]; then
            YAML_ARGS+=("--$key" "$value")
            YAML_ARG_COUNT=$((YAML_ARG_COUNT + 1))
        else
            YAML_ARGS+=("--$key" "$value")
            YAML_ARG_COUNT=$((YAML_ARG_COUNT + 1))
        fi
    done < <(echo "$YAML_OUTPUT" | python3 -c "
import json
import sys

data = json.load(sys.stdin)
for key, value in data.items():
    if value is None:
        print(f'{key}=null')
    elif isinstance(value, list):
        formatted = json.dumps(value)
        print(f'{key}={formatted}')
    elif isinstance(value, dict):
        if key == 'central_params':
            for pname, pval in value.items():
                print(f'central_param_{pname}={pval}')
        else:
            print(f'{key}={json.dumps(value)}')
    elif isinstance(value, bool):
        print(f'{key}={str(value).lower()}')
    else:
        print(f'{key}={value}')
")

    echo "Config loaded successfully ($YAML_ARG_COUNT arguments from YAML)"
fi

# ──────────────────────────────────────────────────────────────────────
# Add CLI arguments (these override YAML; uses indexed list to preserve repeated args)
# ──────────────────────────────────────────────────────────────────────
YAML_ARGS+=("${CLI_ARGS_LIST[@]}")

# When --debug is set, filter out mlflow_exp from YAML_ARGS (we'll add --mlflow-exp debug later)
# For eval jobs, filter out cosmo_model from YAML_ARGS (evaluate.py doesn't accept it)
if [ "$DEBUG" = true ] || [ "$JOB_TYPE" = "eval" ]; then
    FILTERED_ARGS=()
    skip_next=false
    for ((i=0; i<${#YAML_ARGS[@]}; i++)); do
        if [ "$skip_next" = true ]; then
            skip_next=false
            continue
        fi
        if [ "$DEBUG" = true ] && [ "${YAML_ARGS[$i]}" = "--mlflow-exp" ]; then
            skip_next=true
            continue
        fi
        if [ "$JOB_TYPE" = "eval" ] && [ "${YAML_ARGS[$i]}" = "--cosmo-model" ]; then
            skip_next=true
            continue
        fi
        FILTERED_ARGS+=("${YAML_ARGS[$i]}")
    done
    YAML_ARGS=("${FILTERED_ARGS[@]}")
fi

# ──────────────────────────────────────────────────────────────────────
# Validate and build arguments based on job type
# ──────────────────────────────────────────────────────────────────────
# vnmc's nmc job gets the training's arguments too, so both have the same likelihood, prior and designs.
NMC_ARGS=("--cosmo-exp" "$COSMO_EXP" "${YAML_ARGS[@]}" "${EVAL_EXTRA_ARGS[@]}")
if [ "$DEBUG" = true ]; then
    NMC_ARGS+=("--mlflow-exp" "debug")
fi

case $JOB_TYPE in
    train)
        SLURM_SCRIPT_FILE="train.sh"
        PYTHON_MODULE="bedcosmo.train"
        FINAL_ARGS=("--cosmo-exp" "$COSMO_EXP" "${YAML_ARGS[@]}")

        if [ "$DEBUG" = true ]; then
            FINAL_ARGS+=("--mlflow-exp" "debug")
        fi
        if [ "$LOG_USAGE" = true ]; then
            FINAL_ARGS+=("--log-usage")
        fi
        if [ "$PROFILE" = true ]; then
            FINAL_ARGS+=("--profile")
        fi
        ;;

    eval)
        SLURM_SCRIPT_FILE="eval.sh"
        PYTHON_MODULE="bedcosmo.evaluate"
        if [ -z "$RUN_ID" ]; then
            echo "Error: run_id is required for eval"
            echo "Usage: ./submit.sh eval [cosmo_exp] [run_id] [additional args...]"
            exit 1
        fi
        FINAL_ARGS=("--cosmo-exp" "$COSMO_EXP" "--run-id" "$RUN_ID" "${YAML_ARGS[@]}" "${EVAL_EXTRA_ARGS[@]}")
        if [ "$GRID" = true ]; then
            FINAL_ARGS+=("--nf-eig-data" "$GRID_NF_PATH" "--grid-eig-data" "$GRID_GRID_PATH")
        fi
        echo ""
        echo "Eval job configuration:"
        echo "  Cosmo experiment: $COSMO_EXP"
        echo "  Run ID: $RUN_ID"
        if [ -n "$COSMO_MODEL" ]; then
            echo "  Cosmo model: $COSMO_MODEL"
        fi
        if [ ${#YAML_ARGS[@]} -gt 0 ]; then
            echo "  Eval params from YAML: ${#YAML_ARGS[@]} arguments"
        else
            echo "  Eval params from YAML: none (using defaults or command-line only)"
        fi
        if [ "$GRID" = true ]; then
            echo "  Sibling grid job: enabled (CPU)"
            if [ ${#GRID_EXTRA_ARGS[@]} -gt 0 ]; then
                echo "  Grid extra args: ${GRID_EXTRA_ARGS[*]}"
            fi
        fi
        ;;

    resume)
        SLURM_SCRIPT_FILE="train.sh"
        PYTHON_MODULE="bedcosmo.train"
        if [ -z "$RESUME_ID" ]; then
            echo "Error: resume_id is required for resume"
            echo "Usage: ./submit.sh resume [cosmo_exp] [resume_id] [resume_step] [additional args...]"
            exit 1
        fi
        if [ -z "$RESUME_STEP" ]; then
            echo "Error: resume_step is required for resume"
            echo "Usage: ./submit.sh resume [cosmo_exp] [resume_id] [resume_step] [additional args...]"
            exit 1
        fi

        FINAL_ARGS=("--cosmo-exp" "$COSMO_EXP" "--resume-id" "$RESUME_ID" "--resume-step" "$RESUME_STEP" "${YAML_ARGS[@]}")

        if [ "$LOG_USAGE" = true ]; then
            FINAL_ARGS+=("--log-usage")
        fi
        if [ "$PROFILE" = true ]; then
            FINAL_ARGS+=("--profile")
        fi
        ;;

    restart)
        SLURM_SCRIPT_FILE="train.sh"
        PYTHON_MODULE="bedcosmo.train"
        if [ -z "$RESTART_ID" ]; then
            echo "Error: restart_id is required for restart"
            echo "Usage: ./submit.sh restart [cosmo_exp] [restart_id] [restart_step|restart_checkpoint] [additional args...]"
            exit 1
        fi
        if [ -z "$RESTART_STEP" ] && [ -z "$RESTART_CHECKPOINT" ]; then
            echo "Error: Either --restart-step or --restart-checkpoint is required for restart"
            echo "Usage: ./submit.sh restart [cosmo_exp] [restart_id] [restart_step|restart_checkpoint] [additional args...]"
            exit 1
        fi

        FINAL_ARGS=("--cosmo-exp" "$COSMO_EXP" "--restart-id" "$RESTART_ID")

        if [ -n "$RESTART_STEP" ]; then
            FINAL_ARGS+=("--restart-step" "$RESTART_STEP")
        fi
        if [ -n "$RESTART_CHECKPOINT" ]; then
            FINAL_ARGS+=("--restart-checkpoint" "$RESTART_CHECKPOINT")
        fi
        if [ "$RESTART_OPTIMIZER" = true ]; then
            FINAL_ARGS+=("--restart-optimizer")
        fi
        FINAL_ARGS+=("${YAML_ARGS[@]}")

        if [ "$DEBUG" = true ]; then
            FINAL_ARGS+=("--mlflow-exp" "debug")
        fi
        if [ "$LOG_USAGE" = true ]; then
            FINAL_ARGS+=("--log-usage")
        fi
        if [ "$PROFILE" = true ]; then
            FINAL_ARGS+=("--profile")
        fi
        ;;

    nmc)
        SLURM_SCRIPT_FILE="nmc.sh"
        PYTHON_MODULE="bedcosmo.nmc"
        FINAL_ARGS=("${NMC_ARGS[@]}")
        ;;

    grid)
        SLURM_SCRIPT_FILE="grid.sh"
        PYTHON_MODULE="bedcosmo.grid_calc"

        # Validate node-type selection
        if [ "$GRID_NODE_TYPE" != "cpu" ] && [ "$GRID_NODE_TYPE" != "gpu" ]; then
            echo "Error: --node-type must be 'cpu' or 'gpu' (got '$GRID_NODE_TYPE')"
            exit 1
        fi

        # Auto-set --device to match node type unless user explicitly passed it.
        # Use "cuda" (not "gpu") for GPU — torch needs "cuda"/"cpu", and grid_calc's
        # _normalize_bed_jax_device() maps "cuda" -> JAX "gpu" internally.
        if [[ ! -v CLI_ARGS["device"] ]]; then
            if [ "$GRID_NODE_TYPE" = "gpu" ]; then
                YAML_ARGS+=("--device" "cuda")
            else
                YAML_ARGS+=("--device" "cpu")
            fi
        fi

        # --device alone does not allocate a GPU node; grid.sh forces JAX_PLATFORMS=cpu on CPU nodes.
        if [ "$EXECUTION_MODE" = "slurm" ] && [ "$GRID_NODE_TYPE" = "cpu" ] && [[ -v CLI_ARGS["device"] ]]; then
            dev_lc=$(printf '%s' "${CLI_ARGS["device"]}" | tr '[:upper:]' '[:lower:]')
            if [[ "$dev_lc" == gpu || "$dev_lc" == cuda* ]]; then
                echo ""
                echo "Warning: --device ${CLI_ARGS["device"]} asks for GPU-backed compute, but --node-type is cpu (the default)."
                echo "         SLURM will use a CPU node; scripts/slurm/grid.sh sets JAX_PLATFORMS=cpu there."
                echo "         For GPU grid runs, pass --node-type gpu (optionally with --gpus N)."
                echo ""
            fi
        fi

        # --cosmo-model is parsed by submit.sh (not CLI_ARGS_LIST); forward it to grid_calc.
        if [ -n "$COSMO_MODEL" ]; then
            YAML_ARGS+=("--cosmo-model" "$COSMO_MODEL")
        fi

        # For SLURM: pass --cosmo-exp so grid.sh can parse it (same pattern as other scripts)
        # For local: FINAL_ARGS are passed directly to python -m, which expects positional cosmo_exp
        if [ "$EXECUTION_MODE" = "slurm" ]; then
            FINAL_ARGS=("--cosmo-exp" "$COSMO_EXP" "--node-type" "$GRID_NODE_TYPE" "${YAML_ARGS[@]}")
        else
            FINAL_ARGS=("$COSMO_EXP" "${YAML_ARGS[@]}")
        fi

        ;;

    *)
        echo "Error: Unknown job type: $JOB_TYPE"
        echo ""
        echo "Available job types: train, eval, resume, restart, grid, nmc, vnmc"
        exit 1
        ;;
esac

# Log/job name: use job type so logs are labeled train, eval, resume, restart, grid, nmc, vnmc.
# In --debug mode, train/resume/restart get relabeled to "debug"; the others keep their own names.
LOG_NAME="$JOB_NAME"
if [ "$DEBUG" = true ] && [ "$JOB_TYPE" != "grid" ] && [ "$JOB_TYPE" != "eval" ] && [ "$JOB_TYPE" != "nmc" ]; then
    LOG_NAME="debug"
fi

# ──────────────────────────────────────────────────────────────────────
# Print job summary
# ──────────────────────────────────────────────────────────────────────
echo "=========================================="
echo "Submitting $JOB_NAME job ($EXECUTION_MODE mode)"
if [ "$EXECUTION_MODE" = "slurm" ]; then
    echo "Script: $SLURM_SCRIPT_FILE"
    echo "Time:   $SLURM_TIME"
    echo "Queue:  $SLURM_QUEUE"
    echo "Nodes:  $SLURM_NODES"
fi
echo "Cosmo experiment: $COSMO_EXP"
echo "Cosmo model: $COSMO_MODEL"
if [ "$EXECUTION_MODE" = "local" ]; then
    echo "GPUs: ${GPUS:-auto}"
    echo "OMP threads: ${OMP_THREADS:-not set}"
fi
if [ -n "$RUN_ID" ]; then
    echo "Run ID: $RUN_ID"
fi
if [ -n "$RESUME_ID" ]; then
    echo "Resume ID: $RESUME_ID"
fi
if [ -n "$RESTART_ID" ]; then
    echo "Restart ID: $RESTART_ID"
fi
if [ -n "$RESUME_STEP" ]; then
    echo "Resume step: $RESUME_STEP"
fi
if [ -n "$RESTART_STEP" ]; then
    echo "Restart step: $RESTART_STEP"
fi
echo ""

# Count actual number of arguments
arg_count=0
i=0
while [ $i -lt ${#FINAL_ARGS[@]} ]; do
    arg="${FINAL_ARGS[$i]}"
    if [[ "$arg" == --* ]]; then
        arg_count=$((arg_count + 1))
        if [ $((i+1)) -lt ${#FINAL_ARGS[@]} ]; then
            next="${FINAL_ARGS[$((i+1))]}"
            if [[ "$next" != --* ]]; then
                i=$((i+2))
            else
                i=$((i+1))
            fi
        else
            i=$((i+1))
        fi
    else
        i=$((i+1))
    fi
done

echo "Final arguments ($arg_count args):"
i=0
while [ $i -lt ${#FINAL_ARGS[@]} ]; do
    arg="${FINAL_ARGS[$i]}"
    if [[ "$arg" == --* ]] && [ $((i+1)) -lt ${#FINAL_ARGS[@]} ]; then
        next="${FINAL_ARGS[$((i+1))]}"
        if [[ "$next" != --* ]]; then
            printf '  %s %s\n' "$arg" "$next"
            i=$((i+2))
        else
            printf '  %s\n' "$arg"
            i=$((i+1))
        fi
    else
        printf '  %s\n' "$arg"
        i=$((i+1))
    fi
done
echo "=========================================="
echo ""

# ──────────────────────────────────────────────────────────────────────
# Build CLI overrides string for logging in SLURM job scripts
# ──────────────────────────────────────────────────────────────────────
CLI_OVERRIDES_STR=""
if [ "$JOB_TYPE" = "grid" ] && [ -n "$COSMO_MODEL" ]; then
    CLI_OVERRIDES_STR+="--cosmo-model $COSMO_MODEL "
fi
for arg in "${CLI_ARGS_LIST[@]}"; do
    CLI_OVERRIDES_STR+="$arg "
done
if [ "$JOB_TYPE" = "eval" ] || [ "$JOB_TYPE" = "nmc" ]; then
    for arg in "${EVAL_EXTRA_ARGS[@]}"; do
        CLI_OVERRIDES_STR+="$arg "
    done
fi
if [ "$LOG_USAGE" = true ]; then
    CLI_OVERRIDES_STR+="--log-usage "
fi
if [ "$PROFILE" = true ]; then
    CLI_OVERRIDES_STR+="--profile "
fi
if [ "$DEBUG" = true ]; then
    CLI_OVERRIDES_STR+="--debug "
fi
if [ "$RESTART_OPTIMIZER" = true ]; then
    CLI_OVERRIDES_STR+="--restart-optimizer "
fi
CLI_OVERRIDES_STR="${CLI_OVERRIDES_STR% }"
export BED_CLI_OVERRIDES="$CLI_OVERRIDES_STR"

# ──────────────────────────────────────────────────────────────────────
# Pre-create the MLflow run at submission time (train / restart / nmc). For train and nmc, also
# snapshot the referenced config (prior_args/design_args/emulator .pt files) into its
# artifacts, so editing those files while the job is queued cannot change what the job
# uses; restart copies config from its source run at job start. The training job
# attaches to this run via --attach-run-id (see bedcosmo.train).
# ──────────────────────────────────────────────────────────────────────
# Usage: precreate_run ARGS... (sets NEW_RUN_ID and NEW_RUN_DIR)
precreate_run() {
    echo "=========================================="
    echo "Pre-creating MLflow run and snapshotting config..."
    echo "=========================================="
    local output exit_code=0
    output=$(python3 "$PROJECT_ROOT/scripts/create_run.py" "$@") || exit_code=$?
    NEW_RUN_ID=$(printf '%s\n' "$output" | tail -n 1)
    NEW_RUN_DIR=$(printf '%s\n' "$output" | sed -n 's/^RUN_PATH=//p' | head -n 1)
    if [ $exit_code -ne 0 ] || [ -z "$NEW_RUN_ID" ]; then
        echo "Error: Failed to pre-create MLflow run (exit code: $exit_code). Aborting submission."
        exit 1
    fi
    echo "Pre-created run: $NEW_RUN_ID"
    echo "MLflow run path: $NEW_RUN_DIR"
    echo ""
}

if [ "$JOB_TYPE" = "train" ] || [ "$JOB_TYPE" = "restart" ] || [ "$JOB_TYPE" = "nmc" ]; then
    precreate_run "${FINAL_ARGS[@]}"
    JOB_RUN_ID="$NEW_RUN_ID"
    JOB_RUN_DIR="$NEW_RUN_DIR"
    FINAL_ARGS+=("--attach-run-id" "$JOB_RUN_ID")
fi

# vnmc's nmc job runs after the training but gets its run and config snapshot now, like the training.
if [ "$VNMC" = true ]; then
    NMC_ARGS+=("--proposal-run" "$JOB_RUN_ID")
    precreate_run "${NMC_ARGS[@]}"
    NMC_ARGS+=("--attach-run-id" "$NEW_RUN_ID")
    VNMC_LOG_DIR="$NEW_RUN_DIR/artifacts/logs"
    VNMC_SUMMARY="vnmc"
    if [ "$DEBUG" = true ]; then
        VNMC_SUMMARY+=" [debug]"
    fi
    VNMC_SUMMARY+=" $COSMO_MODEL run=${NEW_RUN_ID:0:8}"
    VNMC_DETAIL="estimate with the flow of training run ${JOB_RUN_ID:0:8}"
    mkdir -p "$VNMC_LOG_DIR"
fi

# ──────────────────────────────────────────────────────────────────────
# Job log location and universal jobs log entry. Every job's full log goes into its
# MLflow run's artifacts/logs/; a standalone grid job has no run, so submit.sh creates
# its output dir now and the log goes into <out_dir>/logs/.
# ──────────────────────────────────────────────────────────────────────
export BED_JOBS_LOG="$SCRATCH/bedcosmo/$COSMO_EXP/jobs.log"
# The jobs log is per experiment, so summaries name only the model. A run is identified
# by the first 8 chars of its id; the log path has the full id.
RUN_TARGET="${COSMO_MODEL:+$COSMO_MODEL }run=${JOB_RUN_ID:0:8}"
JOB_SUMMARY="$JOB_NAME"
if [ "$DEBUG" = true ]; then
    JOB_SUMMARY+=" [debug]"
fi
if [ "$JOB_TYPE" = "grid" ]; then
    GRID_OUT_BASE="$SCRATCH/bedcosmo/$COSMO_EXP/grid_calc"
    mkdir -p "$GRID_OUT_BASE"
    GRID_OUT_T=$(date +"%Y%m%d_%H%M%S")
    GRID_OUT_DIR="$GRID_OUT_BASE/$GRID_OUT_T"
    # Atomic mkdir: parallel submissions in the same second each get a unique dir.
    suffix=1
    until mkdir "$GRID_OUT_DIR" 2>/dev/null; do
        GRID_OUT_DIR="$GRID_OUT_BASE/${GRID_OUT_T}_${suffix}"
        suffix=$((suffix + 1))
    done
    FINAL_ARGS+=("--out-dir" "$GRID_OUT_DIR")
    JOB_LOG_DIR="$GRID_OUT_DIR/logs"
    JOB_SUMMARY+=" ${COSMO_MODEL:+$COSMO_MODEL }out=grid_calc/$(basename "$GRID_OUT_DIR")"
else
    JOB_LOG_DIR="$JOB_RUN_DIR/artifacts/logs"
    JOB_SUMMARY+=" $RUN_TARGET"
fi
mkdir -p "$JOB_LOG_DIR"

# Detail lines for this job's first jobs-log entry (QUEUED on SLURM, STARTED locally).
SUBMIT_DETAILS=()
if [ -n "$NOTE" ]; then
    SUBMIT_DETAILS+=("note: $NOTE")
fi
SUBMIT_DETAILS+=("cmd:  $SUBMIT_CMD")

# ======================================================================
# EXECUTION
# ======================================================================

# For resume jobs, run metrics truncation before launching (both modes)
if [ "$JOB_TYPE" = "resume" ]; then
    TRUNCATE_SCRIPT="$PROJECT_ROOT/scripts/truncate_metrics.py"
    if [[ -f "$TRUNCATE_SCRIPT" ]]; then
        echo "=========================================="
        echo "Pre-step: Truncating metrics to resume step..."
        echo "=========================================="
        set +e
        python3 "$TRUNCATE_SCRIPT" --run-id "$RESUME_ID" --resume-step "$RESUME_STEP" --cosmo-exp "$COSMO_EXP"
        TRUNCATE_EXIT=$?
        set -e

        if [[ $TRUNCATE_EXIT -eq 0 ]]; then
            echo "Metrics truncation completed successfully!"
        else
            echo "Error: Metrics truncation failed (exit code: $TRUNCATE_EXIT). Aborting resume."
            exit 1
        fi
        echo ""
    else
        echo "Warning: Truncate script not found at $TRUNCATE_SCRIPT"
        echo "Proceeding without metrics truncation..."
    fi
fi

if [ "$EXECUTION_MODE" = "slurm" ]; then
    # ──────────────────────────────────────────────────────────────────
    # SLURM path: submit via sbatch
    # ──────────────────────────────────────────────────────────────────
    SLURM_SCRIPT_DIR="$PROJECT_ROOT/scripts/slurm"

    if [ ! -f "$SLURM_SCRIPT_DIR/$SLURM_SCRIPT_FILE" ]; then
        echo "Error: Script file not found: $SLURM_SCRIPT_DIR/$SLURM_SCRIPT_FILE"
        exit 1
    fi

    # Build sbatch flags (these override #SBATCH directives in the script)
    SBATCH_ARGS+=("--job-name=$LOG_NAME" "--time=$SLURM_TIME" "--qos=$SLURM_QUEUE" "--nodes=$SLURM_NODES")
    if [ "$GPUS_SET_BY_USER" = true ]; then
        SBATCH_ARGS+=("--gpus-per-node=$GPUS")
    fi
    # For grid jobs, always set the node-type constraint (grid.sh has no #SBATCH -C).
    # For gpu mode, also request GPU(s) — default to 1 if user didn't set --gpus.
    if [ "$JOB_TYPE" = "grid" ]; then
        SBATCH_ARGS+=("--constraint=$GRID_NODE_TYPE")
        if [ "$GRID_NODE_TYPE" = "gpu" ] && [ "$GPUS_SET_BY_USER" = false ]; then
            SBATCH_ARGS+=("--gpus-per-node=1")
        fi
    fi
    if [ "$DEBUG" = true ]; then
        SBATCH_ARGS+=("--mail-type=NONE")
    fi

    export BED_JOB_SUMMARY="$JOB_SUMMARY" BED_JOB_LOG_DIR="$JOB_LOG_DIR"
    TEMP_SBATCH_OUTPUT=$(mktemp)
    set +e
    sbatch "${SBATCH_ARGS[@]}" "$SLURM_SCRIPT_DIR/$SLURM_SCRIPT_FILE" "${FINAL_ARGS[@]}" > "$TEMP_SBATCH_OUTPUT" 2>&1
    SBATCH_EXIT_CODE=$?
    set -e
    SBATCH_OUTPUT=$(cat "$TEMP_SBATCH_OUTPUT")
    rm -f "$TEMP_SBATCH_OUTPUT"

    if [ $SBATCH_EXIT_CODE -ne 0 ]; then
        echo ""
        echo "=========================================="
        echo "ERROR: Failed to submit job to SLURM"
        echo "=========================================="
        echo ""
        echo "Exit code: $SBATCH_EXIT_CODE"
        echo ""
        echo "SLURM error message:"
        echo "----------------------------------------"
        echo "$SBATCH_OUTPUT"
        echo "----------------------------------------"
        echo ""
        echo "Please check:"
        echo "  1. SLURM is available and accessible"
        echo "  2. All required arguments are valid"
        echo "  3. The script file exists: $SLURM_SCRIPT_DIR/$SLURM_SCRIPT_FILE"
        echo "  4. Your QOS/account limits (time, nodes, etc.)"
        if [ "$JOB_TYPE" = "eval" ]; then
            echo "  5. The MLflow run ID exists: $RUN_ID"
            echo "  6. The cosmo_exp directory exists: $PROJECT_ROOT/$COSMO_EXP"
        fi
        echo ""
        exit 1
    fi

    echo ""
    echo "Job submitted successfully!"
    echo "$SBATCH_OUTPUT"
    echo ""
    echo "Check status with: squeue -u $USER"
    MAIN_JOB_ID=$(echo "$SBATCH_OUTPUT" | grep -oP '\d+$')
    jobs_log_append QUEUED "$JOB_SUMMARY job=$MAIN_JOB_ID" "${SUBMIT_DETAILS[@]}" \
        "log:  $JOB_LOG_DIR/${LOG_NAME}_${MAIN_JOB_ID}.log"
    echo "Log file: $JOB_LOG_DIR/${LOG_NAME}_${MAIN_JOB_ID}.log"
    echo "Jobs log: $BED_JOBS_LOG"

    # ──────────────────────────────────────────────────────────────
    # Sibling grid job (eval --grid): dispatch a CPU grid job that
    # writes to the same MLflow artifacts dir; runs in parallel with eval.
    # ──────────────────────────────────────────────────────────────
    if [ "$JOB_TYPE" = "eval" ] && [ "$GRID" = true ]; then
        echo ""
        echo "==========================================="
        echo "Submitting sibling grid job (CPU)"
        echo "==========================================="

        GRID_SLURM_TIME="${GRID_TIME:-$SLURM_TIME}"
        GRID_SBATCH_ARGS=("--job-name=grid" "--time=$GRID_SLURM_TIME" "--qos=$SLURM_QUEUE" "--nodes=1" "--constraint=cpu")
        # Forward unprefixed --* args (CLI_ARGS_LIST) so they reach grid_calc too;
        # GRID_EXTRA_ARGS comes last so --grid-* overrides any same-named unprefixed arg.
        # --device cpu is appended after CLI_ARGS_LIST so the sibling stays CPU even if
        # the user passed --device cuda for the eval job.
        GRID_COSMO_MODEL_ARGS=()
        if [ -n "$COSMO_MODEL" ]; then
            GRID_COSMO_MODEL_ARGS=("--cosmo-model" "$COSMO_MODEL")
        fi
        GRID_FINAL_ARGS=("--cosmo-exp" "$COSMO_EXP" "--node-type" "cpu" "--run-id" "$RUN_ID" \
            "--nf-eig-data" "$GRID_NF_PATH" "--grid-eig-data" "$GRID_GRID_PATH" \
            "${GRID_COSMO_MODEL_ARGS[@]}" "${CLI_ARGS_LIST[@]}" "--device" "cpu" \
            "${GRID_EXTRA_ARGS[@]}")

        GRID_CLI_OVERRIDES_STR=""
        if [ -n "$COSMO_MODEL" ]; then
            GRID_CLI_OVERRIDES_STR+="--cosmo-model $COSMO_MODEL "
        fi
        for arg in "${CLI_ARGS_LIST[@]}" "${GRID_EXTRA_ARGS[@]}"; do
            GRID_CLI_OVERRIDES_STR+="$arg "
        done
        GRID_CLI_OVERRIDES_STR="${GRID_CLI_OVERRIDES_STR% }"
        export BED_CLI_OVERRIDES="$GRID_CLI_OVERRIDES_STR"
        GRID_JOB_SUMMARY="grid $RUN_TARGET"
        export BED_JOB_SUMMARY="$GRID_JOB_SUMMARY"

        TEMP_GRID_OUTPUT=$(mktemp)
        set +e
        sbatch "${GRID_SBATCH_ARGS[@]}" "$SLURM_SCRIPT_DIR/grid.sh" "${GRID_FINAL_ARGS[@]}" > "$TEMP_GRID_OUTPUT" 2>&1
        GRID_EXIT_CODE=$?
        set -e
        GRID_OUTPUT=$(cat "$TEMP_GRID_OUTPUT")
        rm -f "$TEMP_GRID_OUTPUT"

        if [ $GRID_EXIT_CODE -ne 0 ]; then
            echo "Warning: Failed to submit sibling grid job (exit code: $GRID_EXIT_CODE)"
            echo "$GRID_OUTPUT"
        else
            echo "$GRID_OUTPUT"
            echo ""
            echo "Grid job runs in parallel with eval; whichever finishes second renders overlay plots."
            GRID_JOB_ID=$(echo "$GRID_OUTPUT" | grep -oP '\d+$')
            jobs_log_append QUEUED "$GRID_JOB_SUMMARY job=$GRID_JOB_ID" \
                "sibling grid of eval job $MAIN_JOB_ID" "log:  $JOB_LOG_DIR/grid_${GRID_JOB_ID}.log"
        fi
    fi

    # ──────────────────────────────────────────────────────────────
    # vnmc: submit the dependent nmc job. nmc.sh skips it if the training did not complete.
    # ──────────────────────────────────────────────────────────────
    if [ "$VNMC" = true ]; then
        export BED_TRAIN_LOG="$JOB_LOG_DIR/${LOG_NAME}_${MAIN_JOB_ID}.log"
        export BED_JOB_SUMMARY="$VNMC_SUMMARY" BED_JOB_LOG_DIR="$VNMC_LOG_DIR"
        export BED_CLI_OVERRIDES="${CLI_ARGS_LIST[*]} ${EVAL_EXTRA_ARGS[*]}"
        if ! VNMC_OUTPUT=$(sbatch "--dependency=afterany:$MAIN_JOB_ID" "--job-name=vnmc" "--time=$EVAL_TIME" \
            "--qos=$SLURM_QUEUE" "--nodes=1" "$SLURM_SCRIPT_DIR/nmc.sh" "${NMC_ARGS[@]}" 2>&1); then
            echo "Error: Failed to submit the vnmc job: $VNMC_OUTPUT"
            echo "The training job is submitted. When it is done, run:"
            echo "  ./submit.sh vnmc $COSMO_EXP $COSMO_MODEL --proposal-run $JOB_RUN_ID"
            exit 1
        fi
        VNMC_JOB_ID=$(echo "$VNMC_OUTPUT" | grep -oP '\d+$')
        VNMC_LOG_FILE="$VNMC_LOG_DIR/vnmc_${VNMC_JOB_ID}.log"
        jobs_log_append QUEUED "$VNMC_SUMMARY job=$VNMC_JOB_ID" "$VNMC_DETAIL" "log:  $VNMC_LOG_FILE"
        echo ""
        echo "vnmc job $VNMC_JOB_ID will run after train job $MAIN_JOB_ID completes."
        echo "Log file: $VNMC_LOG_FILE"
    fi

    # ──────────────────────────────────────────────────────────────
    # Auto-eval: submit dependent eval job after training completes
    # ──────────────────────────────────────────────────────────────
    if [ "$AUTO_EVAL" = true ] && [[ "$JOB_TYPE" == "train" || "$JOB_TYPE" == "restart" || "$JOB_TYPE" == "resume" ]]; then
        TRAIN_JOB_ID="$MAIN_JOB_ID"
        if [ -z "$TRAIN_JOB_ID" ]; then
            echo "Warning: Could not parse train job ID from sbatch output. Skipping auto-eval."
        else
            echo ""
            echo "==========================================="
            echo "Submitting dependent eval job (auto_eval)"
            echo "==========================================="
            echo "  Dependency: afterok:$TRAIN_JOB_ID"
            if [ -n "$COSMO_MODEL" ]; then
                echo "  Eval config model: $COSMO_MODEL (from eval_args.yaml)"
            else
                echo "  Warning: cosmo_model unknown; eval_args.yaml will not be loaded"
            fi
            if [ ${#EVAL_EXTRA_ARGS[@]} -gt 0 ]; then
                echo "  Eval args: ${EVAL_EXTRA_ARGS[*]}"
            fi

            EVAL_SCRIPT="$PROJECT_ROOT/scripts/slurm/eval.sh"
            EVAL_SBATCH_ARGS=("--dependency=afterany:$TRAIN_JOB_ID" "--job-name=eval" "--time=$EVAL_TIME" "--qos=$SLURM_QUEUE" "--nodes=1")
            EVAL_FINAL_ARGS=("--cosmo-exp" "$COSMO_EXP" "--run-id" "$JOB_RUN_ID" "--train-job-id" "$TRAIN_JOB_ID" "${EVAL_EXTRA_ARGS[@]}")

            # Build eval CLI overrides string for logging in eval job script
            EVAL_CLI_OVERRIDES_STR=""
            for arg in "${EVAL_EXTRA_ARGS[@]}"; do
                EVAL_CLI_OVERRIDES_STR+="$arg "
            done
            EVAL_CLI_OVERRIDES_STR="${EVAL_CLI_OVERRIDES_STR% }"
            export BED_CLI_OVERRIDES="$EVAL_CLI_OVERRIDES_STR"
            EVAL_JOB_SUMMARY="eval $RUN_TARGET"
            export BED_JOB_SUMMARY="$EVAL_JOB_SUMMARY"

            # Load eval_args.yaml for the cosmo_model if available
            EVAL_CONFIG_FILE="$PROJECT_ROOT/experiments/${COSMO_EXP}/eval_args.yaml"
            if [ -n "$COSMO_MODEL" ] && [ -f "$EVAL_CONFIG_FILE" ]; then
                EVAL_YAML_OUTPUT=$(python3 -c "
import yaml, json, sys, warnings
warnings.filterwarnings('ignore')
try:
    with open('$EVAL_CONFIG_FILE', 'r') as f:
        config = yaml.safe_load(f)
    if '$COSMO_MODEL' in config:
        model_config = config['$COSMO_MODEL']
        # Remove cosmo_model (inferred from run) and keys we're overriding
        for k in ['cosmo_model']:
            model_config.pop(k, None)
        print(json.dumps(model_config))
    else:
        print('{}')
except Exception as e:
    print('{}', file=sys.stdout)
    print(f'Warning: {e}', file=sys.stderr)
" 2>/dev/null)

                while IFS="=" read -r key value; do
                    # Convert underscores to hyphens for CLI flags (POSIX convention)
                    key="${key//_/-}"

                    # Skip keys that were explicitly provided via --eval-* args
                    skip_key=false
                    for ((ei=0; ei<${#EVAL_EXTRA_ARGS[@]}; ei++)); do
                        if [[ "${EVAL_EXTRA_ARGS[$ei]}" == "--$key" ]]; then
                            skip_key=true
                            break
                        fi
                    done
                    if [ "$skip_key" = true ]; then
                        continue
                    fi
                    if [ "$value" = "null" ] || [ "$value" = "None" ] || [ -z "$value" ]; then
                        continue
                    fi
                    if [ "$value" = "true" ]; then
                        EVAL_FINAL_ARGS+=("--$key")
                    elif [ "$value" = "false" ]; then
                        continue
                    else
                        EVAL_FINAL_ARGS+=("--$key" "$value")
                    fi
                done < <(echo "$EVAL_YAML_OUTPUT" | python3 -c "
import json, sys
data = json.load(sys.stdin)
for key, value in data.items():
    if value is None:
        print(f'{key}=null')
    elif isinstance(value, list):
        formatted = json.dumps(value)
        print(f'{key}={formatted}')
    elif isinstance(value, dict):
        if key == 'central_params':
            for pname, pval in value.items():
                print(f'central_param_{pname}={pval}')
        else:
            print(f'{key}={json.dumps(value)}')
    elif isinstance(value, bool):
        print(f'{key}={str(value).lower()}')
    else:
        print(f'{key}={value}')
" 2>/dev/null)
            fi

            TEMP_EVAL_OUTPUT=$(mktemp)
            set +e
            sbatch "${EVAL_SBATCH_ARGS[@]}" "$EVAL_SCRIPT" "${EVAL_FINAL_ARGS[@]}" > "$TEMP_EVAL_OUTPUT" 2>&1
            EVAL_EXIT_CODE=$?
            set -e
            EVAL_OUTPUT=$(cat "$TEMP_EVAL_OUTPUT")
            rm -f "$TEMP_EVAL_OUTPUT"

            if [ $EVAL_EXIT_CODE -ne 0 ]; then
                echo "Warning: Failed to submit auto-eval job (exit code: $EVAL_EXIT_CODE)"
                echo "$EVAL_OUTPUT"
            else
                echo "$EVAL_OUTPUT"
                echo ""
                echo "Eval job will run after train job $TRAIN_JOB_ID completes successfully."
                EVAL_JOB_ID=$(echo "$EVAL_OUTPUT" | grep -oP '\d+$')
                jobs_log_append QUEUED "$EVAL_JOB_SUMMARY job=$EVAL_JOB_ID" \
                    "auto-eval after $JOB_TYPE job $TRAIN_JOB_ID" "log:  $JOB_LOG_DIR/eval_${EVAL_JOB_ID}.log"
            fi
        fi
    fi

else
    # ──────────────────────────────────────────────────────────────────
    # Local path: run directly via torchrun
    # ──────────────────────────────────────────────────────────────────

    # Detect available GPUs and set or cap GPUS (skip for CPU-only grid jobs)
    if [ "$JOB_TYPE" = "grid" ]; then
        echo "Grid job: CPU-only, skipping GPU detection"
    else
        AVAILABLE_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null) || AVAILABLE_GPUS=0
        [ -z "$AVAILABLE_GPUS" ] && AVAILABLE_GPUS=0
        if [ "$GPUS_SET_BY_USER" = false ]; then
            if [ "$JOB_TYPE" = "eval" ] || [ "$JOB_TYPE" = "nmc" ]; then
                GPUS=1
                echo "$JOB_TYPE job: using 1 GPU (override with --gpus if needed)"
            elif [ "$AVAILABLE_GPUS" -le 0 ]; then
                GPUS=1
                echo "No GPUs detected; using 1 process (CPU). Training may fail if code requires CUDA."
            else
                GPUS=$AVAILABLE_GPUS
                echo "No --gpus set; using $GPUS GPU(s) (detected $AVAILABLE_GPUS available)"
            fi
        else
            if [ "$AVAILABLE_GPUS" -le 0 ]; then
                GPUS=1
                echo "Warning: no GPUs available; capping to 1 process. Training may fail if code requires CUDA."
            elif [ "$GPUS" -gt "$AVAILABLE_GPUS" ]; then
                echo "Warning: --gpus $GPUS exceeds available ($AVAILABLE_GPUS); capping to $AVAILABLE_GPUS"
                GPUS=$AVAILABLE_GPUS
            fi
        fi
    fi

    # Set OMP_NUM_THREADS if specified
    if [ -n "$OMP_THREADS" ]; then
        export OMP_NUM_THREADS=$OMP_THREADS
    fi

    # Change to project root
    cd "$PROJECT_ROOT"

    # Each local job runs in a subshell that records its STARTED/end entries in the
    # jobs log (LOCAL_JOB_DETAILS go on the STARTED entry; there is no QUEUED entry).
    # Usage: run_local_job LOG_FILE SUMMARY CMD...
    run_local_job() {
        local log_file=$1
        BED_JOB_SUMMARY=$2
        shift 2
        (
            jobs_log_track "local-$BASHPID" "${LOCAL_JOB_DETAILS[@]}"
            "$@" >> "$log_file" 2>&1
        )
    }

    TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
    LOG_FILE="$JOB_LOG_DIR/${LOG_NAME}_${TIMESTAMP}.log"

    echo "Logging output to: $LOG_FILE"
    echo "Jobs log: $BED_JOBS_LOG"
    echo ""

    {
        echo "=========================================="
        echo "Local Job Started"
        echo "=========================================="
        echo "Job Type:      $JOB_TYPE"
        echo "Cosmo Exp:     $COSMO_EXP"
        echo "Cosmo Model:   $COSMO_MODEL"
        echo "Torchrun workers: ${GPUS:-1}"
        echo "Start Time:    $(date '+%Y-%m-%d %H:%M:%S')"
        echo ""
        if [ "$JOB_TYPE" = "grid" ]; then
            print_bed_cli_overrides "none"
        else
            print_bed_cli_overrides
        fi
        echo "=========================================="
        echo ""
    } | tee "$LOG_FILE"

    if [ "$JOB_TYPE" = "grid" ] || [ "$JOB_TYPE" = "nmc" ]; then
        # grid_calc and nmc: single-process python (no torchrun); use --node-type gpu for GPU SLURM nodes
        JOB_CMD=(python -m "$PYTHON_MODULE" "${FINAL_ARGS[@]}")
    else
        JOB_CMD=(torchrun --nproc_per_node=$GPUS -m "$PYTHON_MODULE" "${FINAL_ARGS[@]}")
    fi

    GRID_PID=""
    if [ "$JOB_TYPE" = "eval" ] && [ "$GRID" = true ]; then
        GRID_LOG_FILE="$JOB_LOG_DIR/grid_${TIMESTAMP}.log"
        # Forward unprefixed --* args (CLI_ARGS_LIST) so they reach grid_calc too;
        # GRID_EXTRA_ARGS comes last so --grid-* overrides any same-named unprefixed arg.
        GRID_COSMO_MODEL_ARGS=()
        if [ -n "$COSMO_MODEL" ]; then
            GRID_COSMO_MODEL_ARGS=("--cosmo-model" "$COSMO_MODEL")
        fi
        GRID_FINAL_ARGS=("$COSMO_EXP" "--run-id" "$RUN_ID" \
            "--nf-eig-data" "$GRID_NF_PATH" "--grid-eig-data" "$GRID_GRID_PATH" \
            "${GRID_COSMO_MODEL_ARGS[@]}" "${CLI_ARGS_LIST[@]}" "--device" "cpu" "${GRID_EXTRA_ARGS[@]}")
        echo "Executing sibling grid job: python -m bedcosmo.grid_calc [${#GRID_FINAL_ARGS[@]} arguments]"
        echo "Grid log: $GRID_LOG_FILE"
        LOCAL_JOB_DETAILS=("sibling grid of local eval" "log:  $GRID_LOG_FILE")
        run_local_job "$GRID_LOG_FILE" "grid $RUN_TARGET" \
            python -m bedcosmo.grid_calc "${GRID_FINAL_ARGS[@]}" &
        GRID_PID=$!
    fi

    echo "Executing: ${JOB_CMD[*]:0:3} ... [${#FINAL_ARGS[@]} arguments]"
    echo ""
    LOCAL_JOB_DETAILS=("${SUBMIT_DETAILS[@]}" "log:  $LOG_FILE")
    set +e
    run_local_job "$LOG_FILE" "$JOB_SUMMARY" "${JOB_CMD[@]}"
    TRAIN_EXIT_CODE=$?
    set -e

    if [ -n "$GRID_PID" ]; then
        set +e
        wait "$GRID_PID"
        GRID_EXIT_CODE=$?
        set -e
        echo "Sibling grid job exited with code $GRID_EXIT_CODE"
    fi

    # ──────────────────────────────────────────────────────────────
    # vnmc: run the nmc job after training completes (local mode)
    # ──────────────────────────────────────────────────────────────
    if [ "$VNMC" = true ]; then
        if [ $TRAIN_EXIT_CODE -ne 0 ]; then
            echo "Training failed (exit code: $TRAIN_EXIT_CODE). Skipping the vnmc estimate."
            exit $TRAIN_EXIT_CODE
        fi
        VNMC_LOG_FILE="$VNMC_LOG_DIR/vnmc_${TIMESTAMP}.log"
        echo "Training complete. Running the vnmc estimate; log: $VNMC_LOG_FILE"
        LOCAL_JOB_DETAILS=("$VNMC_DETAIL" "log:  $VNMC_LOG_FILE")
        run_local_job "$VNMC_LOG_FILE" "$VNMC_SUMMARY" python -m bedcosmo.nmc "${NMC_ARGS[@]}"
    fi

    # ──────────────────────────────────────────────────────────────
    # Auto-eval: run eval after training completes (local mode)
    # ──────────────────────────────────────────────────────────────
    if [ "$AUTO_EVAL" = true ] && [[ "$JOB_TYPE" == "train" || "$JOB_TYPE" == "restart" || "$JOB_TYPE" == "resume" ]] && [ $TRAIN_EXIT_CODE -eq 0 ]; then
        echo ""
        echo "==========================================="
        echo "Training complete. Running auto-eval..."
        echo "==========================================="

        EVAL_LOG_FILE="$JOB_LOG_DIR/eval_${TIMESTAMP}.log"
        EVAL_ARGS=("--cosmo-exp" "$COSMO_EXP" "--run-id" "$JOB_RUN_ID" "${EVAL_EXTRA_ARGS[@]}")

        # Load eval_args.yaml for the cosmo_model if available
        EVAL_CONFIG_FILE="$PROJECT_ROOT/experiments/${COSMO_EXP}/eval_args.yaml"
        if [ -n "$COSMO_MODEL" ] && [ -f "$EVAL_CONFIG_FILE" ]; then
            EVAL_YAML_OUTPUT=$(python3 -c "
import yaml, json, sys, warnings
warnings.filterwarnings('ignore')
try:
    with open('$EVAL_CONFIG_FILE', 'r') as f:
        config = yaml.safe_load(f)
    if '$COSMO_MODEL' in config:
        model_config = config['$COSMO_MODEL']
        for k in ['cosmo_model']:
            model_config.pop(k, None)
        print(json.dumps(model_config))
    else:
        print('{}')
except Exception as e:
    print('{}', file=sys.stdout)
" 2>/dev/null)

            while IFS="=" read -r key value; do
                # Convert underscores to hyphens for CLI flags (POSIX convention)
                key="${key//_/-}"

                # Skip keys that were explicitly provided via --eval-* args
                skip_key=false
                for ((ei=0; ei<${#EVAL_EXTRA_ARGS[@]}; ei++)); do
                    if [[ "${EVAL_EXTRA_ARGS[$ei]}" == "--$key" ]]; then
                        skip_key=true
                        break
                    fi
                done
                if [ "$skip_key" = true ]; then
                    continue
                fi
                if [ "$value" = "null" ] || [ "$value" = "None" ] || [ -z "$value" ]; then
                    continue
                fi
                if [ "$value" = "true" ]; then
                    EVAL_ARGS+=("--$key")
                elif [ "$value" = "false" ]; then
                    continue
                else
                    EVAL_ARGS+=("--$key" "$value")
                fi
            done < <(echo "$EVAL_YAML_OUTPUT" | python3 -c "
import json, sys
data = json.load(sys.stdin)
for key, value in data.items():
    if value is None:
        print(f'{key}=null')
    elif isinstance(value, list):
        formatted = json.dumps(value)
        print(f'{key}={formatted}')
    elif isinstance(value, dict):
        if key == 'central_params':
            for pname, pval in value.items():
                print(f'central_param_{pname}={pval}')
        else:
            print(f'{key}={json.dumps(value)}')
    elif isinstance(value, bool):
        print(f'{key}={str(value).lower()}')
    else:
        print(f'{key}={value}')
" 2>/dev/null)
        fi

        echo "Eval arguments: ${EVAL_ARGS[*]}"
        echo "Logging eval output to: $EVAL_LOG_FILE"
        echo ""
        LOCAL_JOB_DETAILS=("auto-eval after local $JOB_TYPE" "log:  $EVAL_LOG_FILE")
        set +e
        run_local_job "$EVAL_LOG_FILE" "eval $RUN_TARGET" \
            torchrun --nproc_per_node=1 -m bedcosmo.evaluate "${EVAL_ARGS[@]}"
        set -e
    elif [ "$AUTO_EVAL" = true ] && [ $TRAIN_EXIT_CODE -ne 0 ]; then
        echo "Training failed (exit code: $TRAIN_EXIT_CODE). Skipping auto-eval."
    fi
fi
