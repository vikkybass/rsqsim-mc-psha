#!/usr/bin/env bash
# Step 5. All hazard figures for both study areas and all three intensity measures.
# Logs go to $RSQSIM_WORK/figures/logs/.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK="${RSQSIM_WORK:-$SCRIPT_DIR/../../work}"
mkdir -p "$WORK/figures/logs"
for reg in los_angeles san_francisco; do for im in PGA SA0P2 SA1P0; do
  log="$WORK/figures/logs/plots_${reg}_${im}.log"
  echo "=== START $reg $im $(date)"
  bash "$SCRIPT_DIR/run_all_plots.sh" $reg $im > "$log" 2>&1
  echo "=== END $reg $im exit=$? tracebacks=$(grep -c Traceback "$log") $(date)"
done; done
echo "ALL DONE $(date)"
