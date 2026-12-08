#!/usr/bin/env bash
# =============================================================================
# run_all_plots.sh
# Runs all RSQSim PSHA plotting scripts for a given region and IM.
# Generates figures for BOTH sequential and random modes in one go.
#
# Usage:
#   bash run_all_plots.sh [REGION] [IM]
#
# Examples:
#   bash run_all_plots.sh                        # defaults: los_angeles SA0P2
#   bash run_all_plots.sh los_angeles SA0P2
#   bash run_all_plots.sh los_angeles PGA
#   bash run_all_plots.sh san_francisco SA0P2
#
# Scripts run (in order, for each mode):
#   1. plot_variance_maps.py    — variance + ratio spatial maps
#   2. plot_results_pub.py      — comparison scatter, hazard curves, summary
#   3. plot_hazard_maps.py      — 4-panel hazard map (scatter version)
#
# To swap scatter → grid for hazard maps, change plot_hazard_maps.py
# to plot_hazard_maps_grid.py in the HAZARD_MAP_SCRIPT variable below.
# =============================================================================

# ── Configuration ─────────────────────────────────────────────────────────────

REGION="${1:-los_angeles}"
IM="${2:-SA0P2}"

# Script names — change plot_hazard_maps.py to plot_hazard_maps_grid.py
# here if you want the contourf/pcolormesh version instead
VARIANCE_SCRIPT="scripts/plot_variance_maps.py"
RESULTS_SCRIPT="scripts/plot_results_pub.py"
HAZARD_SCRIPT="scripts/plot_hazard_maps_grid.py"

FAULT_CACHE="./faults.geojson"
MODES=("sequential" "random")

# ── Colour helpers ─────────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'
CYAN='\033[0;36m';  BOLD='\033[1m';      NC='\033[0m'

# ── Helpers ────────────────────────────────────────────────────────────────────

check_script() {
    if [ ! -f "$1" ]; then
        echo -e "${RED}❌ Script not found: $1${NC}"
        echo "   Make sure you are running this from the rsqsim_mc/Results directory."
        exit 1
    fi
}

run_step() {
    local label="$1"; shift
    echo -e "\n${CYAN}▶  ${label}${NC}"
    echo "   Command: $*"
    if "$@"; then
        echo -e "${GREEN}   ✓ Done${NC}"
        return 0
    else
        echo -e "${RED}   ✗ FAILED (exit code $?)${NC}"
        FAILURES+=("$label")
        return 1
    fi
}

# ── Startup banner ─────────────────────────────────────────────────────────────

echo -e "\n${BOLD}=================================================${NC}"
echo -e "${BOLD} RSQSim PSHA — Full Plot Suite${NC}"
echo -e "${BOLD}=================================================${NC}"
echo -e "  Region : ${YELLOW}${REGION}${NC}"
echo -e "  IM     : ${YELLOW}${IM}${NC}"
echo -e "  Modes  : ${YELLOW}${MODES[*]}${NC}"
echo -e "  Hazard map script: ${YELLOW}${HAZARD_SCRIPT}${NC}"
echo -e "${BOLD}=================================================${NC}"

# ── Validate scripts exist ─────────────────────────────────────────────────────
check_script "$VARIANCE_SCRIPT"
check_script "$RESULTS_SCRIPT"
check_script "$HAZARD_SCRIPT"

FAILURES=()

# ── Loop over both modes ───────────────────────────────────────────────────────

for MODE in "${MODES[@]}"; do

    echo -e "\n${BOLD}─────────────────────────────────────────────────${NC}"
    echo -e "${BOLD} Mode: ${YELLOW}${MODE}${NC}"
    echo -e "${BOLD}─────────────────────────────────────────────────${NC}"

    DATA_FILE="analysis_results/${REGION}/${MODE}/${IM}/arcgis_data_${MODE}_${IM}.csv"
    OUTPUT_DIR="figures/pubs/${MODE}_${REGION}/${IM}/"

    # raw_hazard_data folders use dot notation (SA0.2, SA1.0, pga)
    # while the IM argument uses P notation (SA0P2, SA1P0, PGA)
    case "${IM}" in
        PGA|pga)       IM_FOLDER="pga"   ;;
        SA0P2|SA0.2)   IM_FOLDER="SA0.2" ;;
        SA1P0|SA1.0)   IM_FOLDER="SA1.0" ;;
        *)             IM_FOLDER="${IM}"  ;;
    esac
    HAZARD_DIR="raw_hazard_data/${REGION}/${REGION}_${IM_FOLDER}/${MODE}"

    # Check data file exists before trying to plot
    if [ ! -f "$DATA_FILE" ]; then
        echo -e "${YELLOW}⚠  Data file not found, skipping ${MODE}:${NC}"
        echo "   Expected: ${DATA_FILE}"
        echo "   Run run_mean_variance_analysis.py first for this mode."
        FAILURES+=("${MODE} — data file missing: ${DATA_FILE}")
        continue
    fi

    echo -e "  Data    : ${DATA_FILE}"
    echo -e "  Output  : ${OUTPUT_DIR}"

    # 1. Variance + ratio maps
    run_step "${MODE} | variance maps" \
        python "$VARIANCE_SCRIPT" \
            --data  "$DATA_FILE" \
            --output "$OUTPUT_DIR" \
            --fault_cache "$FAULT_CACHE" \
            --im "$IM"

    # 1b. SA(0.2) vs SA(1.0) ratio comparison (skipped when either SA file is missing)
    SA02_FILE="analysis_results/${REGION}/${MODE}/SA0P2/arcgis_data_${MODE}_SA0P2.csv"
    SA10_FILE="analysis_results/${REGION}/${MODE}/SA1P0/arcgis_data_${MODE}_SA1P0.csv"
    SA_COMPARE_DIR="figures/pubs/${MODE}_${REGION}/SA_comparison/"

    if [ -f "$SA02_FILE" ] && [ -f "$SA10_FILE" ]; then
        run_step "${MODE} | SA(0.2s) vs SA(1.0s) ratio comparison" \
            python "$VARIANCE_SCRIPT" \
                --data            "$SA02_FILE" \
                --sa02            "$SA02_FILE" \
                --sa10            "$SA10_FILE" \
                --output          "$SA_COMPARE_DIR" \
                --fault_cache     "$FAULT_CACHE" \
                --im              "SA(0.2)" \
                --region          "$REGION" \
                --mode            "$MODE" \
                --comparison_only
    else
        echo -e "  ${YELLOW}⚠  SA comparison skipped — SA0P2 or SA1P0 data not found${NC}"
    fi

    # 2. Publication results (scatter, hazard curves, summary)
    run_step "${MODE} | publication figures" \
        python "$RESULTS_SCRIPT" \
            --data        "$DATA_FILE" \
            --output      "$OUTPUT_DIR" \
            --hazard_dir  "$HAZARD_DIR" \
            --fault_cache "$FAULT_CACHE" \
            --im          "$IM"

    # 3. Hazard maps
    run_step "${MODE} | hazard maps" \
        python "$HAZARD_SCRIPT" \
            --data        "$DATA_FILE" \
            --output      "$OUTPUT_DIR" \
            --fault_cache "$FAULT_CACHE" \
            --region      "$REGION" \
            --mode        "$MODE" \
            --im          "$IM"

done

# ── Step 4: Combined multi-IM figures (scatter + histogram + UHS) ─────────────
# Runs once per mode (after all three IM runs), outputs to the mode_region root.

for MODE in "${MODES[@]}"; do
    DATA_PGA="analysis_results/${REGION}/${MODE}/PGA/arcgis_data_${MODE}_PGA.csv"
    DATA_SA02="analysis_results/${REGION}/${MODE}/SA0P2/arcgis_data_${MODE}_SA0P2.csv"
    DATA_SA10="analysis_results/${REGION}/${MODE}/SA1P0/arcgis_data_${MODE}_SA1P0.csv"

    # skip if none of the data files exist
    if [ ! -f "$DATA_PGA" ] && [ ! -f "$DATA_SA02" ] && [ ! -f "$DATA_SA10" ]; then
        echo -e "${YELLOW}⚠  No data files found for ${MODE} — skipping combined IM figures.${NC}"
        continue
    fi

    COMBINED_OUT="figures/pubs/${MODE}_${REGION}/"
    run_step "${MODE} | combined IM figures" \
        python "$RESULTS_SCRIPT" \
            --combine_ims \
            --output      "$COMBINED_OUT" \
            --data_pga    "$DATA_PGA" \
            --data_sa02   "$DATA_SA02" \
            --data_sa10   "$DATA_SA10" \
            --hazard_pga  "raw_hazard_data/${REGION}/${REGION}_pga/${MODE}" \
            --hazard_sa02 "raw_hazard_data/${REGION}/${REGION}_SA0.2/${MODE}" \
            --hazard_sa10 "raw_hazard_data/${REGION}/${REGION}_SA1.0/${MODE}" \
            --region      "$REGION" \
            --mode        "$MODE" \
            --fault_cache "$FAULT_CACHE"
done

# ── Summary ────────────────────────────────────────────────────────────────────

echo -e "\n${BOLD}=================================================${NC}"
if [ ${#FAILURES[@]} -eq 0 ]; then
    echo -e "${GREEN}${BOLD} ✅ All plots completed successfully!${NC}"
    echo -e "  Figures saved under: figures/pubs/"
else
    echo -e "${RED}${BOLD} ⚠  Completed with ${#FAILURES[@]} failure(s):${NC}"
    for f in "${FAILURES[@]}"; do
        echo -e "${RED}    • ${f}${NC}"
    done
fi
echo -e "${BOLD}=================================================${NC}\n"