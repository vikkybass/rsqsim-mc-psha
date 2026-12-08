#!/bin/bash

# RSQSim Monte Carlo Ground Motion Simulation - CONFIG-DRIVEN PATHS
# All paths are extracted from the Python region config (single source of truth).
#
# Usage:
#   ./run_on_cluster.sh san_francisco sequential --pattern "pattern_file.csv"

set -e  # Exit on any error

# =============================================================================
# Configuration Section
# =============================================================================

# Job scheduler
SCHEDULER="slurm"

# Default resource requests
DEFAULT_NODES=1
DEFAULT_CORES_PER_NODE=48
DEFAULT_MEMORY="128GB"
DEFAULT_WALLTIME="2:00:00"
DEFAULT_QUEUE="medium"

# BC Cluster specific settings
PROJECT_ACCOUNT="ebelseismo"
CLUSTER_EMAIL="${RSQSIM_MAIL_USER:-your_email@example.edu}"  # set RSQSIM_MAIL_USER on the cluster

# Storage paths
RSQSIM_HOME_BASE="rsqsim_mc"
RSQSIM_WORK_BASE="/scratch"
RSQSIM_PROJECT_BASE="/projects/ebelseismo"

# =============================================================================
# Functions
# =============================================================================

print_usage() {
    cat << EOF
Usage: $0 REGION MODE [OPTIONS]

Arguments:
  REGION          Region name (e.g., los_angeles, san_francisco)
  MODE            Window mode (sequential or random)

Options:
  --config FILE   Configuration file path
  --nodes N       Number of nodes (default: $DEFAULT_NODES)
  --cores N       Cores per node (default: $DEFAULT_CORES_PER_NODE)
  --memory SIZE   Memory per node (default: $DEFAULT_MEMORY)
  --time TIME     Wall time limit (default: $DEFAULT_WALLTIME)
  --queue QUEUE   Queue/partition name (default: $DEFAULT_QUEUE)
  --account ACC   Project account (default: $PROJECT_ACCOUNT)
  --email EMAIL   Email for notifications (default: $CLUSTER_EMAIL)
  --dry-run       Show job script without submitting
  --create-dirs   Create folder structure before job submission
  --imt IMT       Intensity measure type: pga | sa0p2 | sa1p0 (default: pga)
  --pattern FILE  File pattern to match window files
  --help          Show this help message

Examples:
  $0 san_francisco sequential
  $0 san_francisco random --config configs/custom_config.py
  $0 full_california sequential --imt sa0p2 --pattern "window_0001.csv"
  $0 san_francisco sequential --create-dirs --dry-run
EOF
}

log_message() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

create_folder_structure() {
    local region=$1
    local mode=$2
    local imt_label=${3:-pga}

    log_message "Creating folder structure for $region/$mode (IMT=$imt_label)..."

    # Map short label to full IMT string
    local imt_full
    case "$imt_label" in
        pga)   imt_full="PGA"     ;;
        sa0p2) imt_full="SA(0.2)" ;;
        sa1p0) imt_full="SA(1.0)" ;;
        *)     imt_full="PGA"     ;;
    esac

    # Try to find the create_folders script
    local create_script=""
    local possible_locations=(
        "$PROJECT_ROOT/create_rsqsim_folders.py"
        "$PROJECT_ROOT/scripts/create_rsqsim_folders.py"
        "$(dirname "$0")/create_rsqsim_folders.py"
        "./create_rsqsim_folders.py"
    )

    for location in "${possible_locations[@]}"; do
        if [[ -f "$location" ]]; then
            create_script="$location"
            break
        fi
    done

    if [[ -z "$create_script" ]]; then
        log_message "⚠️  create_rsqsim_folders.py not found, creating directories manually..."
        log_message "Extracting paths from Python config for $region..."

        local config_paths
        config_paths=$(python -c "
import sys, os, inspect
sys.path.insert(0, '$PROJECT_ROOT')
os.environ.setdefault('RSQSIM_WORK_DIR', '$RSQSIM_WORK_BASE/$USER/rsqsim_data')

try:
    from configs.${region}_config import generate_paths
    sig = inspect.signature(generate_paths)
    if 'imt' in sig.parameters:
        paths = generate_paths('${mode}', imt='${imt_full}')
    else:
        paths = generate_paths('${mode}')
    for key, value in paths.items():
        safe = str(value).replace('(','').replace(')','')
        print(f'{key}={safe}')
except Exception as e:
    print(f'ERROR={e}', file=sys.stderr)
    sys.exit(1)
" 2>&1)

        if [ $? -ne 0 ]; then
            log_message "⚠️  Could not extract paths from config, using fallback structure"
            local base_output="$RSQSIM_WORK_BASE/$USER/rsqsim_data/output"
            local dirs_to_create=(
                "$base_output/$region"
                "$base_output/$region/$mode"
                "$base_output/$region/$mode/regional_summary"
                "$base_output/$region/$mode/visualizations"
                "$base_output/$region/$mode/visualizations/maps"
                "$base_output/$region/$mode/visualizations/plots"
                "$base_output/$region/$mode/visualizations/gis"
            )
            for dir in "${dirs_to_create[@]}"; do
                if mkdir -p "$dir" 2>/dev/null; then
                    echo "✅ Created: $dir"
                else
                    echo "⚠️  Could not create: $dir"
                fi
            done
        else
            echo "$config_paths" | while IFS='=' read -r key value; do
                if [[ -n "$value" && "$value" != "ERROR"* ]]; then
                    if mkdir -p "$value" 2>/dev/null; then
                        echo "✅ Created ($key): $value"
                    else
                        echo "⚠️  Could not create ($key): $value"
                    fi
                fi
            done
        fi
    else
        log_message "✅ Found create_folders script at: $create_script"
        python "$create_script" "$region" "$mode"
        if [[ $? -eq 0 ]]; then
            log_message "✅ Folder structure created successfully"
        else
            log_message "❌ Failed to create folder structure"
            exit 1
        fi
    fi
}

# =============================================================================
# CONFIG-DRIVEN: Extract all paths from the Python region config
# FIX: Now passes IMT so paths are IMT-specific and parenthesis-free
# =============================================================================
extract_config_paths() {
    local region=$1
    local mode=$2
    local project_root=$3
    local imt_label=${4:-pga}

    # Map short label to full IMT string
    local imt_full
    case "$imt_label" in
        pga)   imt_full="PGA"     ;;
        sa0p2) imt_full="SA(0.2)" ;;
        sa1p0) imt_full="SA(1.0)" ;;
        *)     imt_full="PGA"     ;;
    esac

    log_message "📋 Extracting paths from configs.${region}_config (mode=${mode}, IMT=${imt_full})..." >&2

    python -c "
import sys, os, inspect
sys.path.insert(0, '${project_root}')
os.environ.setdefault('RSQSIM_WORK_DIR', '${RSQSIM_WORK_BASE}/${USER}/rsqsim_data')

try:
    from configs.${region}_config import generate_paths
    sig = inspect.signature(generate_paths)
    if 'imt' in sig.parameters:
        paths = generate_paths('${mode}', imt='${imt_full}')
    else:
        paths = generate_paths('${mode}')

    for key, value in paths.items():
        shell_key = 'CONFIG_' + key.upper()
        # Strip parentheses so eval/heredoc never sees SA(0.2) in a path
        safe_value = str(value).replace('(','').replace(')','')
        print(f'{shell_key}=\"{safe_value}\"')

    print('CONFIG_EXTRACT_OK=\"true\"')
except Exception as e:
    print(f'CONFIG_EXTRACT_OK=\"false\"', file=sys.stdout)
    print(f'CONFIG_EXTRACT_ERROR=\"{e}\"', file=sys.stdout)
    sys.exit(0)
"
}

# =============================================================================
# Generate the SLURM job script body
# =============================================================================
generate_slurm_script() {
    local region=$1
    local mode=$2
    local config_file=$3
    local imt_label=${4:-pga}
    local job_name="${region}_${mode}_gm_sim"

    # Map short label to full IMT string (used inside the generated script)
    local imt_full
    case "$imt_label" in
        pga)   imt_full="PGA"     ;;
        sa0p2) imt_full="SA(0.2)" ;;
        sa1p0) imt_full="SA(1.0)" ;;
        *)     imt_full="PGA"     ;;
    esac

    # -------------------------------------------------------------------------
    # Extract config paths at generation time for #SBATCH directives
    # -------------------------------------------------------------------------
    local config_output_dir=""
    local config_log_dir=""
    local config_windows_dir=""

    local extracted
    extracted=$(extract_config_paths "$region" "$mode" "$PROJECT_ROOT" "$imt_label" 2>/dev/null)

    if echo "$extracted" | grep -q 'CONFIG_EXTRACT_OK="true"'; then
        config_output_dir=$(echo "$extracted" | grep '^CONFIG_OUTPUT_DIR=' | cut -d'"' -f2)
        config_log_dir=$(echo "$extracted"    | grep '^CONFIG_LOG_DIR='    | cut -d'"' -f2)
        config_windows_dir=$(echo "$extracted"| grep '^CONFIG_WINDOWS_DIR='| cut -d'"' -f2)
        log_message "✅ Config paths extracted:" >&2
        log_message "   Output:  $config_output_dir" >&2
        log_message "   Logs:    $config_log_dir"    >&2
        log_message "   Windows: $config_windows_dir" >&2
    else
        log_message "⚠️  Could not extract config paths, will use fallback" >&2
    fi

    local output_dir="${config_log_dir:-$PROJECT_ROOT/logs/$region/$mode}"
    mkdir -p "$output_dir"

    cat << EOF
#!/bin/bash
#SBATCH --job-name=$job_name
#SBATCH --account=$PROJECT_ACCOUNT
#SBATCH --partition=$QUEUE
#SBATCH --nodes=$NODES
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=$CORES_PER_NODE
#SBATCH --mem=$MEMORY
#SBATCH --time=$WALLTIME
#SBATCH --output=$output_dir/${job_name}_%j.out
#SBATCH --error=$output_dir/${job_name}_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=$CLUSTER_EMAIL

# Job information
echo "=== RSQSim Ground Motion Simulation Job - CONFIG-DRIVEN PATHS ==="
echo "Job started at: \$(date)"
echo "Job ID: \$SLURM_JOB_ID"
echo "Running on nodes: \$SLURM_NODELIST"
echo "Number of cores: \$SLURM_NTASKS"
echo "Region: $region"
echo "Mode: $mode"
echo "IMT: $imt_full"
echo "Pattern: ${PATTERN:-"default"}"
echo "Working directory: \$(pwd)"
echo

# =============================================================================
# Conda setup
# =============================================================================
echo "=== Setting up conda environment ==="
CONDA_FOUND=false

if [ -f "\$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    echo "✅ Found conda at: \$HOME/miniconda3"
    source "\$HOME/miniconda3/etc/profile.d/conda.sh"
    CONDA_FOUND=true
elif [ -f "\$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    echo "✅ Found conda at: \$HOME/anaconda3"
    source "\$HOME/anaconda3/etc/profile.d/conda.sh"
    CONDA_FOUND=true
elif [ -f "/opt/miniconda3/etc/profile.d/conda.sh" ]; then
    echo "✅ Found conda at: /opt/miniconda3"
    source "/opt/miniconda3/etc/profile.d/conda.sh"
    CONDA_FOUND=true
elif [ -f "/opt/anaconda3/etc/profile.d/conda.sh" ]; then
    echo "✅ Found conda at: /opt/anaconda3"
    source "/opt/anaconda3/etc/profile.d/conda.sh"
    CONDA_FOUND=true
elif command -v conda &> /dev/null; then
    echo "✅ Found conda in PATH"
    eval "\$(conda shell.bash hook)"
    CONDA_FOUND=true
fi

if [ "\$CONDA_FOUND" = false ]; then
    echo "❌ ERROR: Could not find conda installation"
    exit 1
fi

echo "Activating rsqsim-python-tools environment..."
conda activate rsqsim-python-tools

if [ \$? -eq 0 ]; then
    echo "✅ Successfully activated rsqsim-python-tools environment"
else
    echo "❌ ERROR: Failed to activate rsqsim-python-tools environment"
    conda env list
    exit 1
fi

echo "=== Environment Verification ==="
echo "Conda environment: \$CONDA_DEFAULT_ENV"
echo "Python executable: \$(which python)"
echo "Python version: \$(python --version)"

echo "Testing critical package imports..."
python -c "
import sys
print(f'Python path: {sys.executable}')
critical_packages = ['pandas', 'numpy', 'scipy', 'geopy', 'matplotlib']
all_good = True
for package in critical_packages:
    try:
        module = __import__(package)
        version = getattr(module, '__version__', 'unknown')
        print(f'✅ {package} {version}')
    except ImportError as e:
        print(f'❌ {package}: FAILED - {e}')
        all_good = False
if all_good:
    print('🎉 All critical packages are working!')
else:
    print('❌ Some packages are missing!')
    sys.exit(1)
"

if [ \$? -ne 0 ]; then
    echo "❌ Package import test failed"
    conda list | head -20
    exit 1
fi

echo "✅ Environment verification passed"
echo

unset SLURM_MEM_PER_CPU
unset SLURM_MEM_PER_GPU
unset SLURM_MEM_PER_NODE

# =============================================================================
# Storage configuration
# =============================================================================
export RSQSIM_PROJECT_ROOT="$PROJECT_ROOT"
export RSQSIM_HOME="\$HOME/$RSQSIM_HOME_BASE"
export RSQSIM_WORK_DIR="$RSQSIM_WORK_BASE/\$USER/rsqsim_data"
export RSQSIM_PROJECT_DIR="$RSQSIM_PROJECT_BASE/\$USER"
export TMPDIR="$RSQSIM_WORK_BASE/\$USER/tmp"

export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export PYTHONPATH="\$RSQSIM_PROJECT_ROOT:\$PYTHONPATH"

echo "=== Storage Configuration ==="
echo "  Home (code):    \$RSQSIM_HOME"
echo "  Work (scratch): \$RSQSIM_WORK_DIR"
echo "  Project (long): \$RSQSIM_PROJECT_DIR"
echo "  Temp:           \$TMPDIR"
echo

mkdir -p "\$RSQSIM_WORK_DIR"/{data,logs}
mkdir -p "\$RSQSIM_PROJECT_DIR"/{rsqsim_results,rsqsim_archive}
mkdir -p "\$TMPDIR"

# =============================================================================
# CONFIG-DRIVEN: Extract paths from Python config
# FIX: Uses while-read instead of eval to avoid parenthesis bash errors
# =============================================================================
echo "=== Extracting Paths from Python Config ==="
echo "Reading paths from configs.${region}_config (mode=${mode}, IMT=$imt_full)..."

CONFIG_OUTPUT=$(python -c "
import sys, os, inspect
sys.path.insert(0, '\$RSQSIM_PROJECT_ROOT')
os.environ.setdefault('RSQSIM_WORK_DIR', '\$RSQSIM_WORK_DIR')

try:
    from configs.${region}_config import generate_paths
    sig = inspect.signature(generate_paths)
    if 'imt' in sig.parameters:
        paths = generate_paths('${mode}', imt='$imt_full')
    else:
        paths = generate_paths('${mode}')

    for key, value in paths.items():
        shell_key = 'CONFIG_' + key.upper()
        safe_value = str(value).replace('(','').replace(')','')
        print(f'{shell_key}={safe_value}')

    print('CONFIG_LOADED=true')
except Exception as e:
    print('CONFIG_LOADED=false')
    print(f'# ERROR: {e}', file=sys.stderr)
")

# FIX: Use while-read instead of eval — safe against parentheses in paths
while IFS='=' read -r key value; do
    [[ "\$key" =~ ^CONFIG_ ]] && export "\$key=\$value"
done <<< "\$CONFIG_OUTPUT"

if [ "\$CONFIG_LOADED" = "true" ]; then
    echo "✅ Config paths loaded successfully:"
    echo "   Output dir:  \$CONFIG_OUTPUT_DIR"
    echo "   Log dir:     \$CONFIG_LOG_DIR"
    echo "   Windows dir: \$CONFIG_WINDOWS_DIR"
    echo "   Viz dir:     \$CONFIG_VIZ_DIR"
    echo "   Maps dir:    \$CONFIG_MAPS_DIR"
    echo "   Plots dir:   \$CONFIG_PLOTS_DIR"
    echo "   GIS dir:     \$CONFIG_GIS_DIR"
    echo "   Summary dir: \$CONFIG_REGIONAL_SUMMARY_DIR"
else
    echo "⚠️  Could not load config paths, falling back to defaults"
    CONFIG_OUTPUT_DIR="\$RSQSIM_WORK_DIR/output/$region/$mode"
    CONFIG_LOG_DIR="\$RSQSIM_WORK_DIR/logs/$region/$mode"
    CONFIG_WINDOWS_DIR="\$RSQSIM_WORK_DIR/data/Catalog_4983/windows/$region/$mode"
    CONFIG_VIZ_DIR="\$CONFIG_OUTPUT_DIR/visualizations"
    CONFIG_MAPS_DIR="\$CONFIG_VIZ_DIR/maps"
    CONFIG_PLOTS_DIR="\$CONFIG_VIZ_DIR/plots"
    CONFIG_GIS_DIR="\$CONFIG_VIZ_DIR/gis"
    CONFIG_REGIONAL_SUMMARY_DIR="\$CONFIG_OUTPUT_DIR/regional_summary"
fi

# =============================================================================
# Create output folder structure
# =============================================================================
echo "=== Creating Output Folder Structure ==="

CONFIG_DIRS=(
    "\$CONFIG_OUTPUT_DIR"
    "\$CONFIG_LOG_DIR"
    "\$CONFIG_REGIONAL_SUMMARY_DIR"
    "\$CONFIG_VIZ_DIR"
    "\$CONFIG_MAPS_DIR"
    "\$CONFIG_PLOTS_DIR"
    "\$CONFIG_GIS_DIR"
)

for dir in "\${CONFIG_DIRS[@]}"; do
    if mkdir -p "\$dir"; then
        echo "✅ Created: \$dir"
    else
        echo "❌ Failed to create: \$dir"
        exit 1
    fi
done

echo "✅ Complete folder structure created successfully"

# =============================================================================
# Symlinks
# =============================================================================
echo "=== Creating Symlinks to Home Directory ==="

if [ -d "\$RSQSIM_WORK_DIR/data" ] && [ ! -L "\$RSQSIM_HOME/data" ]; then
    ln -sf "\$RSQSIM_WORK_DIR/data" "\$RSQSIM_HOME/data"
fi

python -c "
import os
from pathlib import Path

work_dir = '\$RSQSIM_WORK_DIR'
home_dir = '\$RSQSIM_HOME'
config_paths = ['\$CONFIG_OUTPUT_DIR', '\$CONFIG_LOG_DIR']

for config_path in config_paths:
    if not config_path or not config_path.startswith(work_dir):
        continue
    rel = os.path.relpath(config_path, work_dir)
    top_dir = rel.split(os.sep)[0]
    scratch_target = os.path.join(work_dir, top_dir)
    home_link = os.path.join(home_dir, top_dir)
    if os.path.isdir(scratch_target):
        if os.path.islink(home_link):
            current_target = os.readlink(home_link)
            if current_target == scratch_target:
                print(f'ℹ️  Symlink already correct: {home_link} -> {scratch_target}')
            else:
                os.remove(home_link)
                os.symlink(scratch_target, home_link)
                print(f'🔄 Updated symlink: {home_link} -> {scratch_target}')
        elif os.path.exists(home_link):
            print(f'⚠️  Skipping {home_link}: real directory exists')
        else:
            os.makedirs(os.path.dirname(home_link), exist_ok=True)
            os.symlink(scratch_target, home_link)
            print(f'✅ Created symlink: {home_link} -> {scratch_target}')
    else:
        print(f'⚠️  Target does not exist yet: {scratch_target}')
"

echo "✅ Symlinks configured"

cd "\$RSQSIM_PROJECT_ROOT"

# =============================================================================
# Verify folder structure
# =============================================================================
echo "=== Verifying Folder Structure ==="
python -c "
import os
config_dirs = {
    'output_dir':          '\$CONFIG_OUTPUT_DIR',
    'log_dir':             '\$CONFIG_LOG_DIR',
    'viz_dir':             '\$CONFIG_VIZ_DIR',
    'maps_dir':            '\$CONFIG_MAPS_DIR',
    'plots_dir':           '\$CONFIG_PLOTS_DIR',
    'gis_dir':             '\$CONFIG_GIS_DIR',
    'regional_summary_dir':'\$CONFIG_REGIONAL_SUMMARY_DIR'
}
print('Checking config-driven directories:')
all_exist = True
for key, dir_path in config_dirs.items():
    if os.path.exists(dir_path):
        print(f'✅ {key}: {dir_path}')
    else:
        print(f'❌ {key}: {dir_path}')
        all_exist = False
if all_exist:
    print('🎉 All config directories exist!')
else:
    print('❌ Some directories are missing!')
    import sys
    sys.exit(1)
"

if [ \$? -ne 0 ]; then
    echo "❌ Folder structure verification failed"
    exit 1
fi

echo "✅ Folder structure verification passed"

# =============================================================================
# Pre-flight check
# =============================================================================
echo "=== Final Pre-flight Check ==="
echo "Current directory: \$(pwd)"
echo "Conda environment: \$CONDA_DEFAULT_ENV"
echo "Python executable: \$(which python)"

if [ ! -f "scripts/run_mc.py" ]; then
    echo "❌ Main script not found: scripts/run_mc.py"
    ls -la
    exit 1
fi

echo "✅ Pre-flight check complete"
echo

# =============================================================================
# Run the simulation
# FIX: Array-based execution — no eval, immune to parentheses in IMT strings
# FIX: SIMULATION_EXIT_CODE captured immediately after execution
# =============================================================================
echo "=== Starting Ground Motion Simulation ==="
echo "Region:  $region"
echo "Mode:    $mode"
echo "IMT:     $imt_full"
echo "Pattern: ${PATTERN:-"default"}"
echo "Output:  \$CONFIG_OUTPUT_DIR"
echo

echo "🚀 Executing simulation (array-based, no eval)"

SIMULATION_CMD=(python scripts/run_mc.py
    --region "$region"
    --mode   "$mode"
    --imt    "$imt_full"
    --log-level ERROR)

if [[ -n "$config_file" ]]; then
    SIMULATION_CMD+=(--config "$config_file")
fi
if [[ -n "$PATTERN" ]]; then
    SIMULATION_CMD+=(--pattern "$PATTERN")
    echo "🎯 Pattern: $PATTERN"
fi

echo "🔍 Command: \${SIMULATION_CMD[*]}"
echo

# FIX: Temporarily disable set -e so we can capture the exit code cleanly
set +e
"\${SIMULATION_CMD[@]}"
SIMULATION_EXIT_CODE=\$?
set -e

echo "✅ Simulation command finished (exit code: \$SIMULATION_EXIT_CODE)"

# =============================================================================
# Post-processing
# =============================================================================
echo
echo "=== Post-processing ==="
if [ \$SIMULATION_EXIT_CODE -eq 0 ]; then
    echo "✅ Simulation completed successfully"
    echo "Checking for output files in: \$CONFIG_OUTPUT_DIR"

    HAZARD_FILES=\$(find "\$CONFIG_OUTPUT_DIR" -name "hazard_results_*.txt" 2>/dev/null | wc -l)
    SUMMARY_FILES=\$(find "\$CONFIG_OUTPUT_DIR" -name "summary_*.csv" 2>/dev/null | wc -l)
    VIZ_FILES=\$(find "\$CONFIG_OUTPUT_DIR/visualizations" -type f 2>/dev/null | wc -l)

    echo "Output files found:"
    echo "  Hazard results: \$HAZARD_FILES"
    echo "  Summary CSVs:   \$SUMMARY_FILES"
    echo "  Viz files:      \$VIZ_FILES"

    if [ \$HAZARD_FILES -gt 0 ] || [ \$SUMMARY_FILES -gt 0 ]; then
        echo "✅ Output files were created successfully"

        mkdir -p "\$RSQSIM_PROJECT_DIR/rsqsim_results/$region/$mode"
        if command -v rsync &> /dev/null; then
            rsync -av "\$CONFIG_OUTPUT_DIR/" "\$RSQSIM_PROJECT_DIR/rsqsim_results/$region/$mode/" 2>/dev/null || {
                cp -r "\$CONFIG_OUTPUT_DIR"/* "\$RSQSIM_PROJECT_DIR/rsqsim_results/$region/$mode/" 2>/dev/null || true
            }
        else
            cp -r "\$CONFIG_OUTPUT_DIR"/* "\$RSQSIM_PROJECT_DIR/rsqsim_results/$region/$mode/" 2>/dev/null || true
        fi

        echo "Results backed up to: \$RSQSIM_PROJECT_DIR/rsqsim_results/$region/$mode/"
    else
        echo "⚠️  No output files found - simulation may have failed silently"
        SIMULATION_EXIT_CODE=1
    fi

    cat > "\$RSQSIM_PROJECT_DIR/rsqsim_results/${job_name}_SUCCESS.txt" << SUMMARY
RSQSim Ground Motion Simulation - SUCCESS
========================================
Job ID: \$SLURM_JOB_ID
Region: $region
Mode:   $mode
IMT:    $imt_full
Pattern: ${PATTERN:-"default"}
Completed: \$(date)
Conda Environment: \$CONDA_DEFAULT_ENV
Python Path: \$(which python)

Config-Driven Paths:
  Output:  \$CONFIG_OUTPUT_DIR
  Logs:    \$CONFIG_LOG_DIR
  Windows: \$CONFIG_WINDOWS_DIR

Output Files Created:
  Hazard Results:      \$HAZARD_FILES files
  Summary CSVs:        \$SUMMARY_FILES files
  Visualization Files: \$VIZ_FILES files

Output Locations:
  Primary: \$CONFIG_OUTPUT_DIR/
  Backup:  \$RSQSIM_PROJECT_DIR/rsqsim_results/$region/$mode/

Final Storage Usage:
  Work:    \$(du -sh \$RSQSIM_WORK_DIR 2>/dev/null | cut -f1 || echo "Unknown")
  Project: \$(du -sh \$RSQSIM_PROJECT_DIR 2>/dev/null | cut -f1 || echo "Unknown")
SUMMARY

else
    echo "❌ Simulation failed with exit code: \$SIMULATION_EXIT_CODE"

    if [ -d "\$CONFIG_OUTPUT_DIR" ]; then
        echo "Checking for partial results..."
        find "\$CONFIG_OUTPUT_DIR" -type f -ls 2>/dev/null | head -10
    fi

    cat > "\$RSQSIM_PROJECT_DIR/rsqsim_results/${job_name}_ERROR.txt" << ERROR_SUMMARY
RSQSim Ground Motion Simulation - ERROR
======================================
Job ID: \$SLURM_JOB_ID
Region: $region
Mode:   $mode
IMT:    $imt_full
Pattern: ${PATTERN:-"default"}
Failed: \$(date)
Exit Code: \$SIMULATION_EXIT_CODE
Conda Environment: \$CONDA_DEFAULT_ENV
Python Path: \$(which python)

Config-Driven Paths:
  Output:  \$CONFIG_OUTPUT_DIR
  Logs:    \$CONFIG_LOG_DIR
  Windows: \$CONFIG_WINDOWS_DIR

Check error log: $output_dir/${job_name}_\$SLURM_JOB_ID.err

Debugging info:
- Working directory: \$(pwd)
- Python version: \$(python --version 2>&1)
- Conda environment: \$(conda list | wc -l) packages installed
- Output directory exists: \$([ -d "\$CONFIG_OUTPUT_DIR" ] && echo "Yes" || echo "No")
ERROR_SUMMARY

fi

echo
echo "=== Final Summary ==="
echo "Exit code:  \$SIMULATION_EXIT_CODE"
echo "Conda env:  \$CONDA_DEFAULT_ENV"
echo "Output dir: \$CONFIG_OUTPUT_DIR"
echo "Log dir:    \$CONFIG_LOG_DIR"
echo "Completed:  \$(date)"

exit \$SIMULATION_EXIT_CODE
EOF
}

# =============================================================================
# Main Script Logic
# =============================================================================

if [[ $# -lt 2 ]]; then
    print_usage
    exit 1
fi

REGION=$1
MODE=$2
shift 2

# Set defaults
NODES=$DEFAULT_NODES
CORES_PER_NODE=$DEFAULT_CORES_PER_NODE
MEMORY=$DEFAULT_MEMORY
WALLTIME=$DEFAULT_WALLTIME
QUEUE=$DEFAULT_QUEUE
PROJECT_ACCOUNT=$PROJECT_ACCOUNT
CLUSTER_EMAIL=$CLUSTER_EMAIL
CONFIG_FILE=""
PATTERN=""
DRY_RUN=false
CREATE_DIRS=false
IMT_LABEL="pga"   # default IMT

# Parse options
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --nodes)
            NODES="$2"
            shift 2
            ;;
        --cores)
            CORES_PER_NODE="$2"
            shift 2
            ;;
        --memory)
            MEMORY="$2"
            shift 2
            ;;
        --time)
            WALLTIME="$2"
            shift 2
            ;;
        --queue)
            QUEUE="$2"
            shift 2
            ;;
        --account)
            PROJECT_ACCOUNT="$2"
            shift 2
            ;;
        --email)
            CLUSTER_EMAIL="$2"
            shift 2
            ;;
        --create-dirs)
            CREATE_DIRS=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --imt)
            IMT_LABEL="$2"
            shift 2
            ;;
        --pattern)
            PATTERN="$2"
            shift 2
            ;;
        --help)
            print_usage
            exit 0
            ;;
        *)
            echo "❌ Error: Unknown option: $1"
            print_usage
            exit 1
            ;;
    esac
done

# Validate inputs
if [[ "$MODE" != "sequential" && "$MODE" != "random" ]]; then
    echo "❌ Error: MODE must be either 'sequential' or 'random'"
    exit 1
fi

# Auto-detect project root
if [[ -z "$RSQSIM_PROJECT_ROOT" ]]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

    if [[ ! -f "$PROJECT_ROOT/scripts/run_mc.py" ]]; then
        PROJECT_ROOT="${HOME}/$RSQSIM_HOME_BASE"
        if [[ ! -f "$PROJECT_ROOT/scripts/run_mc.py" ]]; then
            echo "❌ Error: Could not find project root with run_mc.py"
            exit 1
        fi
    fi
else
    PROJECT_ROOT="$RSQSIM_PROJECT_ROOT"
fi

# Create folder structure if needed
if [[ "$CREATE_DIRS" == "true" ]] || [[ "$DRY_RUN" == "false" ]]; then
    log_message "Creating folder structure before job submission..."
    create_folder_structure "$REGION" "$MODE" "$IMT_LABEL"
fi

# =============================================================================
# CRITICAL: Detect execution mode
# submit_parallel_windows.sh sets RSQSIM_SUBMITTED_BY_PARALLEL=1 when it
# calls sbatch on this script, meaning we are already on a compute node
# and should execute directly rather than submitting another sbatch job.
# =============================================================================

if [[ "${RSQSIM_SUBMITTED_BY_PARALLEL:-}" == "1" ]]; then
    # -------------------------------------------------------------------------
    # EXECUTION MODE: already on a compute node — run directly
    # -------------------------------------------------------------------------
    log_message "🔧 Called by submit_parallel_windows.sh (SLURM_JOB_ID=$SLURM_JOB_ID) - executing directly"

    JOB_SCRIPT="/tmp/rsqsim_${REGION}_${MODE}_$$.sh"
    generate_slurm_script "$REGION" "$MODE" "$CONFIG_FILE" "$IMT_LABEL" > "$JOB_SCRIPT"
    chmod +x "$JOB_SCRIPT"

    log_message "Executing simulation directly on allocated node..."
    echo "  Region:  $REGION"
    echo "  Mode:    $MODE"
    echo "  IMT:     $IMT_LABEL"
    echo "  Pattern: ${PATTERN:-"default"}"
    echo "  Job ID:  $SLURM_JOB_ID"
    echo "  Node:    $(hostname)"
    echo

    bash "$JOB_SCRIPT"
    EXIT_CODE=$?

    rm -f "$JOB_SCRIPT"

    if [[ $EXIT_CODE -ne 0 ]]; then
        log_message "❌ Simulation failed with exit code: $EXIT_CODE"
        exit $EXIT_CODE
    fi

    log_message "✅ Simulation completed successfully"

else
    # -------------------------------------------------------------------------
    # SUBMISSION MODE: on a login node — generate script and submit via sbatch
    # -------------------------------------------------------------------------
    log_message "Generating job script for BC cluster..."

    JOB_SCRIPT="/tmp/rsqsim_${REGION}_${MODE}_$$.sh"
    generate_slurm_script "$REGION" "$MODE" "$CONFIG_FILE" "$IMT_LABEL" > "$JOB_SCRIPT"
    chmod +x "$JOB_SCRIPT"

    if [[ "$DRY_RUN" == "true" ]]; then
        log_message "Job script (dry run):"
        echo "================================"
        cat "$JOB_SCRIPT"
        echo "================================"
    else
        log_message "Submitting job..."
        echo "  Region:  $REGION"
        echo "  Mode:    $MODE"
        echo "  IMT:     $IMT_LABEL"
        echo "  Pattern: ${PATTERN:-"default"}"
        echo "  Cores:   $CORES_PER_NODE"
        echo "  Memory:  $MEMORY"
        echo "  Queue:   $QUEUE"
        echo "  Time:    $WALLTIME"
        echo

        sbatch "$JOB_SCRIPT"

        if [[ $? -eq 0 ]]; then
            log_message "✅ Job submitted successfully!"
            echo
            echo "Monitor with:"
            echo "  squeue -u $USER"
            echo
            echo "Output location (from config):"
            extracted=$(extract_config_paths "$REGION" "$MODE" "$PROJECT_ROOT" "$IMT_LABEL" 2>/dev/null)
            config_out=$(echo "$extracted" | grep '^CONFIG_OUTPUT_DIR=' | cut -d'"' -f2)
            if [[ -n "$config_out" ]]; then
                echo "  $config_out"
            else
                echo "  $RSQSIM_WORK_BASE/$USER/rsqsim_data/output/$REGION/$MODE/"
            fi
        else
            log_message "❌ Job submission failed"
            exit 1
        fi

        rm -f "$JOB_SCRIPT"
    fi
fi

log_message "Script completed."