#!/usr/bin/env bash
# Full plot suite on the 300-km run, base anaconda python first on PATH
export PATH="$HOME/anaconda3/bin:$PATH"
cd "$(dirname "$0")/.."   # run from anywhere; works inside Results/
for reg in los_angeles san_francisco; do for im in PGA SA0P2 SA1P0; do
  echo "=== START $reg $im $(date)"
  bash scripts/run_all_plots.sh $reg $im > _logs_2026-11_300km/plots_${reg}_${im}.log 2>&1
  echo "=== END $reg $im exit=$? tracebacks=$(grep -c Traceback _logs_2026-11_300km/plots_${reg}_${im}.log) $(date)"
done; done
echo "ALL DONE $(date)"
