#!/bin/bash
# File: submit_parallel_windows.sh
# CONFIG-DRIVEN VERSION — IMT-AWARE (fixed 2025-04)
#
# Changes vs previous version:
#   1. Accepts --imt flag (pga | sa0p2 | sa1p0) so PGA, SA(0.2), SA(1.0)
#      submissions never share a TRACKING_DIR or output directory.
#   2. Passes IMT through to run_on_cluster.sh via --imt flag.
#   3. Python config extraction uses IMT-safe labels (no parentheses),
#      preventing bash eval failures caused by SA(0.2) in path strings.

set -e

# =============================================================================
# COMMAND LINE ARGUMENT PARSING
# =============================================================================

show_usage() {
    cat << EOF
Usage: $0 [REGION] [MODE] [OPTIONS]

Arguments:
  REGION          Region name (e.g., full_california, los_angeles)
  MODE            Window mode (sequential or random)

Options:
  --imt IMT       Intensity measure type: pga | sa0p2 | sa1p0  (default: pga)
  --parallel N    Number of parallel jobs (default: 50)
  --cores N       Cores per job (default: 64)
  --memory SIZE   Memory per job (default: 96GB)
  --time TIME     Wall time per job (default: 5-00:00:00)
  --queue QUEUE   Queue/partition (default: long)
  --help          Show this help

Examples:
  $0 full_california sequential --imt pga
  $0 full_california random     --imt sa0p2
  $0 full_california sequential --imt sa1p0 --parallel 30
EOF
}

# =============================================================================
# DEFAULTS
# =============================================================================
DEFAULT_REGION="full_california"
DEFAULT_MODE="sequential"
DEFAULT_IMT="pga"
DEFAULT_MAX_PARALLEL=100
DEFAULT_CORES_PER_JOB=16
DEFAULT_MEMORY_PER_JOB="64GB"
DEFAULT_TIME_PER_JOB="12:00:00"
DEFAULT_QUEUE="short"

RSQSIM_WORK_BASE="/scratch"
RSQSIM_HOME_BASE="rsqsim_mc"

# =============================================================================
# PARSE ARGUMENTS
# =============================================================================

REGION="$DEFAULT_REGION"
MODE="$DEFAULT_MODE"
IMT="$DEFAULT_IMT"
MAX_PARALLEL="$DEFAULT_MAX_PARALLEL"
CORES_PER_JOB="$DEFAULT_CORES_PER_JOB"
MEMORY_PER_JOB="$DEFAULT_MEMORY_PER_JOB"
TIME_PER_JOB="$DEFAULT_TIME_PER_JOB"
QUEUE="$DEFAULT_QUEUE"

if [ $# -ge 1 ]; then
    [ "$1" = "--help" ] || [ "$1" = "-h" ] && { show_usage; exit 0; }
    REGION="$1"; shift
fi
if [ $# -ge 1 ] && [[ "$1" != --* ]]; then
    MODE="$1"; shift
fi

while [ $# -gt 0 ]; do
    case "$1" in
        --imt)      IMT="$2";           shift 2 ;;
        --parallel) MAX_PARALLEL="$2";  shift 2 ;;
        --cores)    CORES_PER_JOB="$2"; shift 2 ;;
        --memory)   MEMORY_PER_JOB="$2";shift 2 ;;
        --time)     TIME_PER_JOB="$2";  shift 2 ;;
        --queue)    QUEUE="$2";         shift 2 ;;
        --help|-h)  show_usage; exit 0 ;;
        *) echo "❌ Unknown option: $1"; show_usage; exit 1 ;;
    esac
done

# =============================================================================
# VALIDATE
# =============================================================================

if [ "$MODE" != "sequential" ] && [ "$MODE" != "random" ]; then
    echo "❌ MODE must be 'sequential' or 'random', got: $MODE"; exit 1
fi

VALID_IMTS="pga sa0p2 sa1p0"
if [[ ! " $VALID_IMTS " =~ " $IMT " ]]; then
    echo "❌ --imt must be one of: $VALID_IMTS  (got: $IMT)"
    echo "   pga    → PGA"
    echo "   sa0p2  → SA(0.2)"
    echo "   sa1p0  → SA(1.0)"
    exit 1
fi

# Map short label to full IMT string for Python
case "$IMT" in
    pga)   IMT_FULL="PGA"     ;;
    sa0p2) IMT_FULL="SA(0.2)" ;;
    sa1p0) IMT_FULL="SA(1.0)" ;;
esac

# =============================================================================
# AUTO-DETECT PROJECT ROOT
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

if [ ! -f "$PROJECT_ROOT/scripts/run_mc.py" ]; then
    PROJECT_ROOT="${HOME}/$RSQSIM_HOME_BASE"
    if [ ! -f "$PROJECT_ROOT/scripts/run_mc.py" ]; then
        echo "❌ Could not find project root with run_mc.py"; exit 1
    fi
fi
echo "📁 Project root: $PROJECT_ROOT"

# =============================================================================
# CONFIG-DRIVEN: Extract paths (pass IMT label so paths are parenthesis-free)
# =============================================================================

echo ""
echo "📋 Extracting paths from configs.${REGION}_config (IMT=${IMT_FULL})..."

CONFIG_EXTRACT=$(python -c "
import sys, os
sys.path.insert(0, '${PROJECT_ROOT}')
os.environ.setdefault('RSQSIM_WORK_DIR', '${RSQSIM_WORK_BASE}/${USER}/rsqsim_data')

try:
    from configs.${REGION}_config import generate_paths
    import inspect
    sig = inspect.signature(generate_paths)
    # Call with imt if the updated config supports it, else fall back
    if 'imt' in sig.parameters:
        paths = generate_paths('${MODE}', imt='${IMT_FULL}')
    else:
        paths = generate_paths('${MODE}')

    for key, value in paths.items():
        shell_key = 'CONFIG_' + key.upper()
        # Safety: strip any remaining parens from values (belt-and-suspenders)
        safe_value = str(value).replace('(','').replace(')','')
        print(f'{shell_key}={safe_value}')

    print('CONFIG_LOADED=true')
except Exception as e:
    print('CONFIG_LOADED=false', flush=True)
    print(f'ERROR: {e}', file=sys.stderr)
    sys.exit(1)
" 2>&1)

if [ $? -ne 0 ]; then
    echo "❌ Failed to extract paths from config:"
    echo "$CONFIG_EXTRACT"
    exit 1
fi

# Parse extracted paths — use a while-read loop instead of eval to avoid
# parenthesis-triggered bash parse errors
while IFS='=' read -r key value; do
    [[ "$key" =~ ^CONFIG_ ]] && export "$key=$value"
done <<< "$CONFIG_EXTRACT"

if [ "$CONFIG_LOADED" != "true" ]; then
    echo "❌ Config paths could not be loaded"; exit 1
fi

WINDOWS_DIR="$CONFIG_WINDOWS_DIR"
OUTPUT_DIR="$CONFIG_OUTPUT_DIR"
LOG_DIR="$CONFIG_LOG_DIR"

echo "✅ Config paths loaded:"
echo "   Windows: $WINDOWS_DIR"
echo "   Output:  $OUTPUT_DIR  (IMT-specific)"
echo "   Logs:    $LOG_DIR"
echo ""

echo "🚀 Parallel Window Processing Setup"
echo "Region:        $REGION"
echo "Mode:          $MODE"
echo "IMT:           $IMT_FULL  (label: $IMT)"
echo "Max parallel:  $MAX_PARALLEL"
echo "Cores/job:     $CORES_PER_JOB"
echo "Memory/job:    $MEMORY_PER_JOB"
echo "Time/job:      $TIME_PER_JOB"
echo "Queue:         $QUEUE"
echo ""

# =============================================================================
# VALIDATION AND SETUP
# =============================================================================

if [ ! -d "$WINDOWS_DIR" ]; then
    echo "❌ Windows directory not found: $WINDOWS_DIR"; exit 1
fi

WINDOW_FILES=($(find "$WINDOWS_DIR" -name "*.csv" | grep -v checkpoint | sort))
TOTAL_WINDOWS=${#WINDOW_FILES[@]}

if [ $TOTAL_WINDOWS -eq 0 ]; then
    echo "❌ No CSV files found in $WINDOWS_DIR"; exit 1
fi

echo "✅ Found $TOTAL_WINDOWS window files"

# TRACKING_DIR is now keyed on REGION / MODE / IMT so successive IMT runs
# never overwrite each other's job_ids.txt / job_info.txt
TRACKING_DIR="/scratch/$USER/rsqsim_jobs/$REGION/$MODE/$IMT"
mkdir -p "$TRACKING_DIR"

# Symlink into home for easy JupyterLab access
JOBS_LINK="$HOME/$RSQSIM_HOME_BASE/rsqsim_jobs"
if [ ! -L "$JOBS_LINK" ]; then
    ln -sf "/scratch/$USER/rsqsim_jobs" "$JOBS_LINK"
    echo "✅ Symlink: $JOBS_LINK -> /scratch/$USER/rsqsim_jobs"
fi

# Create output directories
echo "Creating output directories..."
for dir_var in CONFIG_OUTPUT_DIR CONFIG_LOG_DIR CONFIG_VIZ_DIR CONFIG_MAPS_DIR \
               CONFIG_PLOTS_DIR CONFIG_GIS_DIR CONFIG_REGIONAL_SUMMARY_DIR; do
    dir_val="${!dir_var}"
    if [ -n "$dir_val" ]; then
        mkdir -p "$dir_val" 2>/dev/null \
            && echo "  ✅ $dir_val" \
            || echo "  ⚠️  Could not create: $dir_val"
    fi
done
echo ""

# =============================================================================
# SUBMIT JOBS
# =============================================================================

JOB_IDS=()
echo "📤 Submitting $TOTAL_WINDOWS jobs..."

for ((i=0; i<TOTAL_WINDOWS; i++)); do
    WINDOW_FILE="${WINDOW_FILES[$i]}"
    WINDOW_NAME=$(basename "$WINDOW_FILE")
    WINDOW_NUM=$(echo "$WINDOW_NAME" | grep -o 'window_[0-9]*' | grep -o '[0-9]*' || echo "$((i+1))")

    # Include IMT label in job name for easy identification in squeue
    JOB_NAME="${REGION}_${MODE}_${IMT}_w${WINDOW_NUM}"

    echo "  [$((i+1))/$TOTAL_WINDOWS] $WINDOW_NAME → $JOB_NAME"

    JOB_OUTPUT=$(sbatch \
        --job-name="$JOB_NAME" \
        --account="ebelseismo" \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task="$CORES_PER_JOB" \
        --mem="$MEMORY_PER_JOB" \
        --time="$TIME_PER_JOB" \
        --partition="$QUEUE" \
        --output="$TRACKING_DIR/${JOB_NAME}_%j.out" \
        --error="$TRACKING_DIR/${JOB_NAME}_%j.err" \
        --mail-type=END,FAIL \
        --mail-user="${RSQSIM_MAIL_USER:-your_email@example.edu}" \
        --export=ALL,RSQSIM_SUBMITTED_BY_PARALLEL=1 \
        scripts/run_on_cluster.sh "$REGION" "$MODE" \
        --imt "$IMT" \
        --cores "$CORES_PER_JOB" \
        --memory "$MEMORY_PER_JOB" \
        --time "$TIME_PER_JOB" \
        --queue "$QUEUE" \
        --pattern "$WINDOW_NAME")

    JOB_ID=$(echo "$JOB_OUTPUT" | grep -o '[0-9]*')
    JOB_IDS+=("$JOB_ID")
    echo "    Job ID: $JOB_ID"

    # Throttle submissions
    if (( (i + 1) % MAX_PARALLEL == 0 )) && (( i + 1 < TOTAL_WINDOWS )); then
        echo ""
        echo "⏳ Submitted $MAX_PARALLEL jobs. Waiting 30s before next batch..."
        sleep 30
    fi
done

# =============================================================================
# SAVE TRACKING INFO
# =============================================================================

echo "${JOB_IDS[@]}" > "$TRACKING_DIR/job_ids.txt"

cat > "$TRACKING_DIR/job_info.txt" << EOF
REGION=$REGION
MODE=$MODE
IMT=$IMT
IMT_FULL=$IMT_FULL
TOTAL_WINDOWS=$TOTAL_WINDOWS
SUBMITTED_TIME="$(date)"
WINDOWS_DIR=$WINDOWS_DIR
OUTPUT_DIR=$OUTPUT_DIR
LOG_DIR=$LOG_DIR
TRACKING_DIR=$TRACKING_DIR
CORES_PER_JOB=$CORES_PER_JOB
MEMORY_PER_JOB=$MEMORY_PER_JOB
TIME_PER_JOB=$TIME_PER_JOB
QUEUE=$QUEUE
EOF

echo ""
echo "✅ All $TOTAL_WINDOWS jobs submitted!"
echo "📊 Job IDs saved to: $TRACKING_DIR/job_ids.txt"
echo "📂 Tracking dir:     $TRACKING_DIR"
echo "📂 Output dir:       $OUTPUT_DIR"
echo ""
echo "Monitor:"
echo "  squeue -u $USER"
echo "  watch -n 60 squeue -u $USER"
echo ""
echo "To resubmit failed windows later:"
echo "  ./scripts/resubmit_failed.sh $REGION $MODE --imt $IMT"