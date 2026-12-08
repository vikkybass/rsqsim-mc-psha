#!/bin/bash
# File: scripts/submit_all_imts.sh
#
# Submit jobs for one region/mode across all three IMTs.
#
# Usage:
#   ./scripts/submit_all_imts.sh REGION MODE
#
# Examples:
#   ./scripts/submit_all_imts.sh full_california sequential
#   ./scripts/submit_all_imts.sh los_angeles sequential
# ./scripts/submit_all_imts.sh san_francisco sequential
#   ./scripts/submit_all_imts.sh full_california random

REGION="${1:-full_california}"
MODE="${2:-sequential}"

if [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    echo "Usage: $0 REGION MODE"
    echo ""
    echo "Examples:"
    echo "  $0 full_california sequential"
    echo "  $0 full_california random"
    exit 0
fi

echo "🚀 Submitting all IMTs for region=$REGION mode=$MODE"
echo ""

for IMT in pga sa0p2 sa1p0; do
    echo "📤 Submitting IMT: $IMT"
    ./scripts/submit_parallel_windows.sh "$REGION" "$MODE" --imt "$IMT"
    echo ""
    echo "⏳ Waiting 60s before next IMT submission..."
    sleep 60
done

echo "✅ All IMTs submitted for $REGION $MODE"
echo "Monitor: squeue -u \$USER"