#!/bin/bash
# File: scripts/resubmit_failed.sh
#
# Identifies windows that failed or never produced output and resubmits
# only those jobs.  Works with the IMT-aware tracking directory structure
# introduced in the 2025-04 fix.
#
# Usage:
#   ./scripts/resubmit_failed.sh REGION MODE [--imt IMT] [OPTIONS]
#
# Examples:
#   ./scripts/resubmit_failed.sh full_california sequential --imt pga
#   ./scripts/resubmit_failed.sh full_california random     --imt sa0p2
#   ./scripts/resubmit_failed.sh full_california sequential --imt sa1p0 --dry-run
#   ./scripts/resubmit_failed.sh los_angeles sequential --imt pga --dry-run
#   ./scripts/resubmit_failed.sh san_francisco sequential --imt pga --dry-run

set -e

# =============================================================================
# DEFAULTS
# =============================================================================
DEFAULT_IMT="pga"
DEFAULT_CORES=32
DEFAULT_MEMORY="64GB"
DEFAULT_TIME="12:00:00"
DEFAULT_QUEUE="medium"
RSQSIM_HOME_BASE="rsqsim_mc"
RSQSIM_WORK_BASE="/scratch"

# =============================================================================
# USAGE
# =============================================================================
show_usage() {
    cat << 'EOF'
Usage: resubmit_failed.sh REGION MODE [OPTIONS]

Identifies windows whose output files are missing and resubmits only those jobs.

Arguments:
  REGION    e.g. full_california
  MODE      sequential | random

Options:
  --imt IMT       pga | sa0p2 | sa1p0  (default: pga)
  --cores N       Cores per job (default: 64)
  --memory SIZE   Memory per job (default: 96GB)
  --time TIME     Wall time (default: 5-00:00:00)
  --queue QUEUE   Partition (default: long)
  --dry-run       List failed windows without submitting
  --help

Detection logic
  A window is considered FAILED / MISSING if its expected output file
  hazard_results_<windowname>.txt does NOT exist in OUTPUT_DIR.
  This catches both outright failures and jobs that were never submitted.
EOF
}

# =============================================================================
# PARSE ARGS
# =============================================================================
if [ $# -lt 2 ]; then show_usage; exit 1; fi

REGION="$1"; shift
MODE="$1";   shift

IMT="$DEFAULT_IMT"
CORES="$DEFAULT_CORES"
MEMORY="$DEFAULT_MEMORY"
TIME_LIMIT="$DEFAULT_TIME"
QUEUE="$DEFAULT_QUEUE"
DRY_RUN=false

while [ $# -gt 0 ]; do
    case "$1" in
        --imt)     IMT="$2";        shift 2 ;;
        --cores)   CORES="$2";      shift 2 ;;
        --memory)  MEMORY="$2";     shift 2 ;;
        --time)    TIME_LIMIT="$2"; shift 2 ;;
        --queue)   QUEUE="$2";      shift 2 ;;
        --dry-run) DRY_RUN=true;    shift   ;;
        --help|-h) show_usage; exit 0       ;;
        *) echo "❌ Unknown option: $1"; show_usage; exit 1 ;;
    esac
done

# Map short IMT label → full string
case "$IMT" in
    pga)   IMT_FULL="PGA"     ;;
    sa0p2) IMT_FULL="SA(0.2)" ;;
    sa1p0) IMT_FULL="SA(1.0)" ;;
    *)
        echo "❌ --imt must be pga | sa0p2 | sa1p0  (got: $IMT)"
        exit 1 ;;
esac

# =============================================================================
# LOCATE PROJECT ROOT
# =============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
if [ ! -f "$PROJECT_ROOT/scripts/run_mc.py" ]; then
    PROJECT_ROOT="${HOME}/$RSQSIM_HOME_BASE"
fi

echo "📁 Project root: $PROJECT_ROOT"
echo "🔍 Checking for failed/missing windows..."
echo "   Region : $REGION"
echo "   Mode   : $MODE"
echo "   IMT    : $IMT_FULL  (label: $IMT)"
echo ""

# =============================================================================
# GET PATHS FROM CONFIG
# =============================================================================
CONFIG_EXTRACT=$(python -c "
import sys, os, inspect
sys.path.insert(0, '${PROJECT_ROOT}')
os.environ.setdefault('RSQSIM_WORK_DIR', '${RSQSIM_WORK_BASE}/${USER}/rsqsim_data')

try:
    from configs.${REGION}_config import generate_paths
    sig = inspect.signature(generate_paths)
    if 'imt' in sig.parameters:
        paths = generate_paths('${MODE}', imt='${IMT_FULL}')
    else:
        paths = generate_paths('${MODE}')

    for key, value in paths.items():
        safe = str(value).replace('(','').replace(')','')
        print(f'CONFIG_{key.upper()}={safe}')
    print('CONFIG_LOADED=true')
except Exception as e:
    print('CONFIG_LOADED=false')
    print(f'# {e}', file=sys.stderr)
    sys.exit(1)
" 2>&1)

while IFS='=' read -r key value; do
    [[ "$key" =~ ^CONFIG_ ]] && export "$key=$value"
done <<< "$CONFIG_EXTRACT"

if [ "$CONFIG_LOADED" != "true" ]; then
    echo "❌ Could not load config paths"; exit 1
fi

WINDOWS_DIR="$CONFIG_WINDOWS_DIR"
OUTPUT_DIR="$CONFIG_OUTPUT_DIR"
TRACKING_DIR="${RSQSIM_WORK_BASE}/${USER}/rsqsim_jobs/${REGION}/${MODE}/${IMT}"

echo "📂 Windows dir:  $WINDOWS_DIR"
echo "📂 Output dir:   $OUTPUT_DIR"
echo "📂 Tracking dir: $TRACKING_DIR"
echo ""

# =============================================================================
# FIND ALL WINDOW FILES
# =============================================================================
if [ ! -d "$WINDOWS_DIR" ]; then
    echo "❌ Windows directory not found: $WINDOWS_DIR"; exit 1
fi

mapfile -t ALL_WINDOWS < <(find "$WINDOWS_DIR" -name "*.csv" | grep -v checkpoint | sort)
TOTAL=${#ALL_WINDOWS[@]}

if [ "$TOTAL" -eq 0 ]; then
    echo "❌ No window CSV files found in $WINDOWS_DIR"; exit 1
fi

echo "Total window files: $TOTAL"

# =============================================================================
# IDENTIFY FAILED / MISSING WINDOWS
#
# A window is "done" when its hazard_results_<stem>.txt exists in OUTPUT_DIR.
# Adjust the pattern below if your output filename convention differs.
# =============================================================================
FAILED_WINDOWS=()

for WINDOW_FILE in "${ALL_WINDOWS[@]}"; do
    WINDOW_NAME=$(basename "$WINDOW_FILE")
    STEM="${WINDOW_NAME%.csv}"

    # Wildcard match — catches _PGA.txt, _SA0p2.txt, _SA1p0.txt etc.
    MATCH=$(find "$OUTPUT_DIR" -maxdepth 1 -name "hazard_results_${STEM}*.txt" 2>/dev/null | head -1)
    if [ -z "$MATCH" ]; then
        FAILED_WINDOWS+=("$WINDOW_FILE")
    fi
done

N_FAILED=${#FAILED_WINDOWS[@]}
N_OK=$(( TOTAL - N_FAILED ))

echo "✅ Completed windows: $N_OK / $TOTAL"
echo "❌ Failed / missing:  $N_FAILED / $TOTAL"
echo ""
# Show a sample of what was matched (useful for verifying detection)
echo "Sample matched output files:"
find "$OUTPUT_DIR" -maxdepth 1 -name "hazard_results_*.txt" 2>/dev/null | head -3
echo ""

if [ "$N_FAILED" -eq 0 ]; then
    echo "🎉 All windows completed — nothing to resubmit."
    exit 0
fi

echo "Failed windows:"
for f in "${FAILED_WINDOWS[@]}"; do
    echo "  $(basename "$f")"
done
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "Dry-run mode — no jobs submitted."
    exit 0
fi

# =============================================================================
# RESUBMIT FAILED WINDOWS
# =============================================================================
mkdir -p "$TRACKING_DIR"

NEW_JOB_IDS=()
echo "📤 Resubmitting $N_FAILED failed windows..."

for WINDOW_FILE in "${FAILED_WINDOWS[@]}"; do
    WINDOW_NAME=$(basename "$WINDOW_FILE")
    WINDOW_NUM=$(echo "$WINDOW_NAME" | grep -o 'window_[0-9]*' | grep -o '[0-9]*' || echo "xxx")
    JOB_NAME="${REGION}_${MODE}_${IMT}_w${WINDOW_NUM}_retry"

    echo "  Submitting: $WINDOW_NAME → $JOB_NAME"

    JOB_OUTPUT=$(sbatch \
        --job-name="$JOB_NAME" \
        --account="ebelseismo" \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task="$CORES" \
        --mem="$MEMORY" \
        --time="$TIME_LIMIT" \
        --partition="$QUEUE" \
        --output="$TRACKING_DIR/${JOB_NAME}_%j.out" \
        --error="$TRACKING_DIR/${JOB_NAME}_%j.err" \
        --mail-type=END,FAIL \
        --mail-user="${RSQSIM_MAIL_USER:-your_email@example.edu}" \
        --export=ALL,RSQSIM_SUBMITTED_BY_PARALLEL=1 \
        scripts/run_on_cluster.sh "$REGION" "$MODE" \
        --imt "$IMT" \
        --cores "$CORES" \
        --memory "$MEMORY" \
        --time "$TIME_LIMIT" \
        --queue "$QUEUE" \
        --pattern "$WINDOW_NAME")

    JOB_ID=$(echo "$JOB_OUTPUT" | grep -o '[0-9]*')
    NEW_JOB_IDS+=("$JOB_ID")
    echo "    Job ID: $JOB_ID"
done

# Save retry job IDs (append so we don't lose original IDs)
echo "${NEW_JOB_IDS[@]}" >> "$TRACKING_DIR/retry_job_ids.txt"
echo "$(date): Resubmitted $N_FAILED windows  IMT=$IMT_FULL" >> "$TRACKING_DIR/retry_log.txt"

echo ""
echo "✅ Resubmitted $N_FAILED jobs."
echo "   Retry job IDs: ${NEW_JOB_IDS[@]}"
echo "   Saved to: $TRACKING_DIR/retry_job_ids.txt"
echo ""
echo "Monitor:"
echo "  squeue -u $USER"
echo "  watch -n 60 'squeue -u $USER | grep ${REGION}_${MODE}_${IMT}'"