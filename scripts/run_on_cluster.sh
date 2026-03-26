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
DEFAULT_WALLTIME="5:00:00"
DEFAULT_QUEUE="short"

# BC Cluster specific settings
PROJECT_ACCOUNT="ebelseismo"
CLUSTER_EMAIL="olawoyiv@bc.edu"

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
  --pattern FILE  File pattern to match window files  
  --help          Show this help message

Examples:
  $0 san_francisco sequential
  $0 san_francisco random --config configs/custom_config.py
  $0 san_francisco sequential --pattern "los_angeles_seq_window_0001.csv"
  $0 san_francisco sequential --create-dirs --dry-run
EOF
}

log_message() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

create_folder_structure() {
    local region=$1
    local mode=$2
    
    log_message "Creating folder structure for $region/$mode..."
    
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
        
        # CONFIG-DRIVEN: Extract paths from the Python config instead of hardcoding
        log_message "Extracting paths from Python config for $region..."
        
        local config_paths
        config_paths=$(python -c "
import sys, os
sys.path.insert(0, '$PROJECT_ROOT')
os.environ.setdefault('RSQSIM_WORK_DIR', '$RSQSIM_WORK_BASE/$USER/rsqsim_data')

try:
    from configs.${region}_config import generate_paths
    paths = generate_paths('${mode}')
    for key, value in paths.items():
        print(f'{key}={value}')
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
            # Parse config paths and create all directories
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
# =============================================================================
extract_config_paths() {
    local region=$1
    local mode=$2
    local project_root=$3
    
    log_message "📋 Extracting paths from configs.${region}_config for mode=${mode}..." >&2
    
    # Extract paths as shell-sourceable variables
    python -c "
import sys, os, json
sys.path.insert(0, '${project_root}')
os.environ.setdefault('RSQSIM_WORK_DIR', '${RSQSIM_WORK_BASE}/${USER}/rsqsim_data')

try:
    from configs.${region}_config import generate_paths
    paths = generate_paths('${mode}')
    
    # Output as shell variable assignments
    for key, value in paths.items():
        # Convert key to uppercase for shell convention
        shell_key = 'CONFIG_' + key.upper()
        print(f'{shell_key}=\"{value}\"')
    
    # Signal success
    print('CONFIG_EXTRACT_OK=\"true\"')
except Exception as e:
    print(f'CONFIG_EXTRACT_OK=\"false\"', file=sys.stdout)
    print(f'CONFIG_EXTRACT_ERROR=\"{e}\"', file=sys.stdout)
    sys.exit(0)  # Don't fail - let the shell script handle fallback
"
}

# FIXED: Updated function signature to accept pattern parameter
generate_slurm_script() {
    local region=$1
    local mode=$2
    local config_file=$3
    local job_name="${region}_${mode}_gm_sim"
    
    # =========================================================================
    # CONFIG-DRIVEN: Get paths from Python config for use in SLURM script
    # =========================================================================
    local config_output_dir=""
    local config_log_dir=""
    local config_windows_dir=""
    
    local extracted
    extracted=$(extract_config_paths "$region" "$mode" "$PROJECT_ROOT" 2>/dev/null)
    
    if echo "$extracted" | grep -q 'CONFIG_EXTRACT_OK="true"'; then
        config_output_dir=$(echo "$extracted" | grep '^CONFIG_OUTPUT_DIR=' | cut -d'"' -f2)
        config_log_dir=$(echo "$extracted" | grep '^CONFIG_LOG_DIR=' | cut -d'"' -f2)
        config_windows_dir=$(echo "$extracted" | grep '^CONFIG_WINDOWS_DIR=' | cut -d'"' -f2)
        log_message "✅ Config paths extracted:" >&2
        log_message "   Output:  $config_output_dir" >&2
        log_message "   Logs:    $config_log_dir" >&2
        log_message "   Windows: $config_windows_dir" >&2
    else
        log_message "⚠️  Could not extract config paths, will use fallback" >&2
        config_output_dir=""
        config_log_dir=""
        config_windows_dir=""
    fi
    
    # Use config paths for log output, with fallback
    local output_dir="${config_log_dir:-$PROJECT_ROOT/logs/$region/$mode}"
    
    # Create logs directory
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
echo "Pattern: ${PATTERN:-"default"}"
echo "Working directory: \$(pwd)"
echo

# MINIMAL FIX: Only fix the conda detection syntax error
echo "=== Setting up conda environment ==="

# Simple conda detection without syntax errors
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
    echo "Please check that conda is installed and accessible"
    exit 1
fi

# Activate the rsqsim-python-tools environment
echo "Activating rsqsim-python-tools environment..."
conda activate rsqsim-python-tools

if [ \$? -eq 0 ]; then
    echo "✅ Successfully activated rsqsim-python-tools environment"
else
    echo "❌ ERROR: Failed to activate rsqsim-python-tools environment"
    echo "Available environments:"
    conda env list
    exit 1
fi

# Verify the environment is working
echo "=== Environment Verification ==="
echo "Conda environment: \$CONDA_DEFAULT_ENV"
echo "Python executable: \$(which python)"
echo "Python version: \$(python --version)"

# Test critical imports to make sure everything works
echo "Testing critical package imports..."
python -c "
import sys
print(f'Python path: {sys.executable}')

# Test all critical packages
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
    echo "Environment details:"
    conda list | head -20
    exit 1
fi

echo "✅ Environment verification passed"
echo

unset SLURM_MEM_PER_CPU
unset SLURM_MEM_PER_GPU  
unset SLURM_MEM_PER_NODE

# FIXED: Set storage directories with proper environment variables
export RSQSIM_PROJECT_ROOT="$PROJECT_ROOT"
export RSQSIM_HOME="\$HOME/$RSQSIM_HOME_BASE"
export RSQSIM_WORK_DIR="$RSQSIM_WORK_BASE/\$USER/rsqsim_data"
export RSQSIM_PROJECT_DIR="$RSQSIM_PROJECT_BASE/\$USER"
export TMPDIR="$RSQSIM_WORK_BASE/\$USER/tmp"

# Set processing environment
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export PYTHONPATH="\$RSQSIM_PROJECT_ROOT:\$PYTHONPATH"

echo "=== Storage Configuration ==="
echo "  Home (code):    \$RSQSIM_HOME"
echo "  Work (scratch): \$RSQSIM_WORK_DIR"
echo "  Project (long): \$RSQSIM_PROJECT_DIR"
echo "  Temp:           \$TMPDIR"
echo

# Create base directory structure (always needed)
echo "Creating base directory structure..."
mkdir -p "\$RSQSIM_WORK_DIR"/{data,logs}
mkdir -p "\$RSQSIM_PROJECT_DIR"/{rsqsim_results,rsqsim_archive}
mkdir -p "\$TMPDIR"

# =============================================================================
# CONFIG-DRIVEN: Extract paths from Python config (single source of truth)
# =============================================================================
echo "=== Extracting Paths from Python Config ==="
echo "Reading paths from configs.${region}_config for mode=${mode}..."

# Extract all paths from the region config into shell variables
eval \$(python -c "
import sys, os
sys.path.insert(0, '\$RSQSIM_PROJECT_ROOT')
os.environ.setdefault('RSQSIM_WORK_DIR', '\$RSQSIM_WORK_DIR')

try:
    from configs.${region}_config import generate_paths
    paths = generate_paths('${mode}')
    
    for key, value in paths.items():
        shell_key = 'CONFIG_' + key.upper()
        print(f'{shell_key}=\"{value}\"')
    
    print('CONFIG_LOADED=true')
    print(f'# Successfully loaded {len(paths)} paths from config')
except Exception as e:
    print(f'CONFIG_LOADED=false')
    print(f'# ERROR: {e}', file=sys.stderr)
")

# Verify config was loaded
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
# Create the complete output folder structure FROM CONFIG
# =============================================================================
echo "=== Creating Output Folder Structure (from config) ==="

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
# CONFIG-DRIVEN SYMLINKS: Link scratch directories into home for easy access
# =============================================================================
echo "=== Creating Symlinks to Home Directory ==="

# Always symlink data
if [ -d "\$RSQSIM_WORK_DIR/data" ] && [ ! -L "\$RSQSIM_HOME/data" ]; then
    echo "Creating data symlink..."
    ln -sf "\$RSQSIM_WORK_DIR/data" "\$RSQSIM_HOME/data"
fi

# Config-driven: Use Python to extract the top-level folder names and create symlinks
# This avoids tricky bash parameter substitution inside heredocs
python -c "
import os
from pathlib import Path

work_dir = '\$RSQSIM_WORK_DIR'
home_dir = '\$RSQSIM_HOME'

# Config paths to symlink
config_paths = ['\$CONFIG_OUTPUT_DIR', '\$CONFIG_LOG_DIR']

for config_path in config_paths:
    if not config_path or not config_path.startswith(work_dir):
        continue
    
    # Extract the first directory component after RSQSIM_WORK_DIR
    # e.g., /scratch/user/rsqsim_data/output_100kyr/los_angeles/seq -> output_100kyr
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
            print(f'⚠️  Skipping {home_link}: real directory exists (not a symlink)')
        else:
            os.makedirs(os.path.dirname(home_link), exist_ok=True)
            os.symlink(scratch_target, home_link)
            print(f'✅ Created symlink: {home_link} -> {scratch_target}')
    else:
        print(f'⚠️  Target does not exist yet: {scratch_target}')
"

echo "✅ Symlinks configured"

# Change to project directory
cd "\$RSQSIM_PROJECT_ROOT"

# =============================================================================
# Verify folder structure using CONFIG paths
# =============================================================================
echo "=== Verifying Folder Structure ==="
python -c "
import os

# These come from the config extraction above
config_dirs = {
    'output_dir': '\$CONFIG_OUTPUT_DIR',
    'log_dir': '\$CONFIG_LOG_DIR',
    'viz_dir': '\$CONFIG_VIZ_DIR',
    'maps_dir': '\$CONFIG_MAPS_DIR',
    'plots_dir': '\$CONFIG_PLOTS_DIR',
    'gis_dir': '\$CONFIG_GIS_DIR',
    'regional_summary_dir': '\$CONFIG_REGIONAL_SUMMARY_DIR'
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

# Final verification before running simulation
echo "=== Final Pre-flight Check ==="
echo "Current directory: \$(pwd)"
echo "Conda environment: \$CONDA_DEFAULT_ENV"
echo "Python executable: \$(which python)"

# Check if main script exists
if [ ! -f "scripts/run_mc.py" ]; then
    echo "❌ Main script not found: scripts/run_mc.py"
    echo "Current directory contents:"
    ls -la
    exit 1
fi

echo "✅ Pre-flight check complete"
echo

# Run the simulation
echo "=== Starting Ground Motion Simulation ==="
echo "Region: $region"
echo "Mode: $mode"
echo "Config: ${config_file:-"default"}"
echo "Pattern: ${PATTERN:-"default"}"
echo "Expected output directory: \$CONFIG_OUTPUT_DIR"
echo


# Always use direct execution instead of srun
echo "🚀 Executing simulation with direct command (no srun)"
echo "📌 This prevents multi-node result fragmentation"
echo

# Build the command
SIMULATION_CMD="python scripts/run_mc.py --region $region --mode $mode --log-level ERROR"
if [[ -n "$config_file" ]]; then
    SIMULATION_CMD="\$SIMULATION_CMD --config $config_file"
fi
if [[ -n "$PATTERN" ]]; then
    SIMULATION_CMD="\$SIMULATION_CMD --pattern '$PATTERN'"
    echo "🎯 Using specific pattern: $PATTERN"
fi

echo "🔍 Final command: \$SIMULATION_CMD"
echo

# Execute the simulation
eval "\$SIMULATION_CMD"

# Log the execution method used
echo "✅ Simulation executed using direct eval (single-node mode)"


# Check exit status
SIMULATION_EXIT_CODE=\$?

# Post-processing - CONFIG-DRIVEN output verification
echo
echo "=== Post-processing ==="
if [ \$SIMULATION_EXIT_CODE -eq 0 ]; then
    echo "✅ Simulation completed successfully"
    
    # CONFIG-DRIVEN: Check for output files in the CONFIG output directory
    echo "Checking for output files in: \$CONFIG_OUTPUT_DIR"
    
    # Count output files
    HAZARD_FILES=\$(find "\$CONFIG_OUTPUT_DIR" -name "hazard_results_*.txt" 2>/dev/null | wc -l)
    SUMMARY_FILES=\$(find "\$CONFIG_OUTPUT_DIR" -name "summary_*.csv" 2>/dev/null | wc -l)
    VIZ_FILES=\$(find "\$CONFIG_OUTPUT_DIR/visualizations" -type f 2>/dev/null | wc -l)
    
    echo "Output files found:"
    echo "  Hazard results: \$HAZARD_FILES"
    echo "  Summary CSVs: \$SUMMARY_FILES"
    echo "  Visualization files: \$VIZ_FILES"
    
    if [ \$HAZARD_FILES -gt 0 ] || [ \$SUMMARY_FILES -gt 0 ]; then
        echo "✅ Output files were created successfully"
        
        # Backup important results
        echo "Backing up results to project directory..."
        mkdir -p "\$RSQSIM_PROJECT_DIR/rsqsim_results/$region/$mode"
        
        # Use rsync for reliable copying
        if command -v rsync &> /dev/null; then
            rsync -av "\$CONFIG_OUTPUT_DIR/" "\$RSQSIM_PROJECT_DIR/rsqsim_results/$region/$mode/" 2>/dev/null || {
                echo "Rsync failed, trying cp..."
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
    
    # Create success summary
    cat > "\$RSQSIM_PROJECT_DIR/rsqsim_results/${job_name}_SUCCESS.txt" << SUMMARY
RSQSim Ground Motion Simulation - SUCCESS
========================================
Job ID: \$SLURM_JOB_ID
Region: $region
Mode: $mode
Pattern: ${PATTERN:-"default"}
Completed: \$(date)
Conda Environment: \$CONDA_DEFAULT_ENV
Python Path: \$(which python)

Config-Driven Paths:
  Output:  \$CONFIG_OUTPUT_DIR
  Logs:    \$CONFIG_LOG_DIR
  Windows: \$CONFIG_WINDOWS_DIR

Output Files Created:
  Hazard Results: \$HAZARD_FILES files
  Summary CSVs: \$SUMMARY_FILES files
  Visualization Files: \$VIZ_FILES files

Output Locations:
  Primary: \$CONFIG_OUTPUT_DIR/
  Backup: \$RSQSIM_PROJECT_DIR/rsqsim_results/$region/$mode/

Final Storage Usage:
  Work: \$(du -sh \$RSQSIM_WORK_DIR 2>/dev/null | cut -f1 || echo "Unknown")
  Project: \$(du -sh \$RSQSIM_PROJECT_DIR 2>/dev/null | cut -f1 || echo "Unknown")
SUMMARY

else
    echo "❌ Simulation failed with exit code: \$SIMULATION_EXIT_CODE"
    
    # Check if any partial results exist (using config path)
    if [ -d "\$CONFIG_OUTPUT_DIR" ]; then
        echo "Checking for partial results in config output dir..."
        find "\$CONFIG_OUTPUT_DIR" -type f -ls 2>/dev/null | head -10
    fi
    
    # Create error summary
    cat > "\$RSQSIM_PROJECT_DIR/rsqsim_results/${job_name}_ERROR.txt" << ERROR_SUMMARY
RSQSim Ground Motion Simulation - ERROR
======================================
Job ID: \$SLURM_JOB_ID
Region: $region
Mode: $mode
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
echo "Exit code: \$SIMULATION_EXIT_CODE"
echo "Conda environment used: \$CONDA_DEFAULT_ENV"
echo "Results location: \$RSQSIM_PROJECT_DIR/rsqsim_results/$region/$mode/"
echo "Output directory (from config): \$CONFIG_OUTPUT_DIR"
echo "Log directory (from config): \$CONFIG_LOG_DIR"
echo "Log files: $output_dir/"
echo "Job completed at: \$(date)"

exit \$SIMULATION_EXIT_CODE
EOF
}

# =============================================================================
# Main Script Logic
# =============================================================================

# Parse command line arguments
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
PATTERN=""  # Initialize pattern variable
DRY_RUN=false
CREATE_DIRS=false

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
            echo "Tried: $PROJECT_ROOT"
            exit 1
        fi
    fi
else
    PROJECT_ROOT="$RSQSIM_PROJECT_ROOT"
fi

# Create folder structure if requested or if it doesn't exist
if [[ "$CREATE_DIRS" == "true" ]] || [[ "$DRY_RUN" == "false" ]]; then
    log_message "Creating folder structure before job submission..."
    create_folder_structure "$REGION" "$MODE"
fi

# =============================================================================
# CRITICAL: Detect if we were called by submit_parallel_windows.sh (via sbatch)
# vs. being run directly by the user (from login node OR interactive session).
#
# When submit_parallel_windows.sh calls: sbatch run_on_cluster.sh ...
# we're already ON a compute node with resources allocated - run directly.
#
# When the user runs: ./run_on_cluster.sh los_angeles sequential
# (even from an interactive salloc session), we should generate and sbatch.
#
# Detection: submit_parallel_windows.sh sets RSQSIM_SUBMITTED_BY_PARALLEL=1
# =============================================================================

if [[ "${RSQSIM_SUBMITTED_BY_PARALLEL:-}" == "1" ]]; then
    # =========================================================================
    # EXECUTION MODE: Called by submit_parallel_windows.sh - run directly
    # =========================================================================
    log_message "🔧 Called by submit_parallel_windows.sh (SLURM_JOB_ID=$SLURM_JOB_ID) - executing directly"
    
    # Generate the job script content but execute it directly instead of submitting
    JOB_SCRIPT="/tmp/rsqsim_${REGION}_${MODE}_$$.sh"
    generate_slurm_script "$REGION" "$MODE" "$CONFIG_FILE" > "$JOB_SCRIPT"
    chmod +x "$JOB_SCRIPT"
    
    # Strip the #SBATCH headers and execute the script body directly
    # (we're already in a SLURM allocation, those directives are irrelevant)
    log_message "Executing simulation directly on allocated node..."
    echo "  Region: $REGION"
    echo "  Mode: $MODE"
    echo "  Pattern: ${PATTERN:-"default"}"
    echo "  SLURM Job ID: $SLURM_JOB_ID"
    echo "  Node: $(hostname)"
    echo
    
    # Source the script (skip #SBATCH lines, they're just comments to bash)
    bash "$JOB_SCRIPT"
    EXIT_CODE=$?
    
    rm -f "$JOB_SCRIPT"
    
    if [[ $EXIT_CODE -ne 0 ]]; then
        log_message "❌ Simulation failed with exit code: $EXIT_CODE"
        exit $EXIT_CODE
    fi
    
    log_message "✅ Simulation completed successfully"

else
    # =========================================================================
    # SUBMISSION MODE: We're on a login node - generate and submit via sbatch
    # =========================================================================
    log_message "Generating job script for BC cluster..."
    
    JOB_SCRIPT="/tmp/rsqsim_${REGION}_${MODE}_$$.sh"
    generate_slurm_script "$REGION" "$MODE" "$CONFIG_FILE" > "$JOB_SCRIPT"
    chmod +x "$JOB_SCRIPT"
    
    if [[ "$DRY_RUN" == "true" ]]; then
        log_message "Job script (dry run):"
        echo "================================"
        cat "$JOB_SCRIPT"
        echo "================================"
    else
        log_message "Submitting job..."
        echo "  Region: $REGION"
        echo "  Mode: $MODE"
        echo "  Pattern: ${PATTERN:-"default"}"
        echo "  Nodes: $NODES"
        echo "  Cores per node: $CORES_PER_NODE"
        echo "  Memory: $MEMORY"
        echo "  Queue: $QUEUE"
        echo "  Wall time: $WALLTIME"
        echo
        
        sbatch "$JOB_SCRIPT"
        
        if [[ $? -eq 0 ]]; then
            log_message "✅ Job submitted successfully!"
            echo
            echo "Monitor with:"
            echo "  squeue -u $USER"
            echo
            echo "Output location (from config):"
            
            # Show the config-driven output path
            extracted=$(extract_config_paths "$REGION" "$MODE" "$PROJECT_ROOT" 2>/dev/null)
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