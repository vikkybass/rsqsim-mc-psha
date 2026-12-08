#!/bin/bash
# OpenQuake Installation for HPC Cluster (FIXED)
# This installs the full openquake.engine package which includes hazardlib

set -e

echo "========================================================================"
echo "OpenQuake Installation for HPC Cluster"
echo "========================================================================"


echo ""
echo "Step 1: Installing prerequisites..."
conda install -c conda-forge numpy scipy h5py pandas -y

echo ""
echo "Step 2: Installing OpenQuake engine (includes hazardlib)..."
# The package is called openquake.engine, not openquake.hazardlib
pip install openquake.engine

echo ""
echo "Step 3: Verifying installation..."
python << 'EOF'
import sys

print("\n" + "="*70)
print("Testing OpenQuake Installation")
print("="*70)

try:
    # Test basic imports
    from openquake.hazardlib import const, imt
    from openquake.hazardlib.gsim import (
        abrahamson_2014,
        boore_2014,
        campbell_bozorgnia_2014,
        chiou_youngs_2014
    )
    print("\n✅ All NGA-West2 models imported successfully")
    
    # Quick calculation test
    from openquake.hazardlib.gsim.campbell_bozorgnia_2014 import CampbellBozorgnia2014
    from openquake.hazardlib.imt import PGA
    from openquake.hazardlib.contexts import RuptureContext
    import numpy as np
    
    gsim = CampbellBozorgnia2014()
    ctx = RuptureContext()
    
    # Set required parameters
    ctx.sids = np.array([0])
    ctx.mag = 6.5
    ctx.rrup = np.array([20.0])
    ctx.vs30 = np.array([760.0])
    ctx.vs30measured = np.array([True])
    ctx.rjb = np.array([20.0])
    ctx.z1pt0 = np.array([100.0])
    ctx.z2pt5 = np.array([2.0])
    ctx.rake = 0.0
    ctx.dip = 90.0
    ctx.ztor = 5.0
    ctx.width = 10.0
    ctx.rx = np.array([20.0])
    ctx.ry0 = np.array([20.0])
    ctx.hypo_depth = 10.0
    
    # Calculate ground motion
    mean, stddev = gsim.get_mean_and_stddevs(
        ctx, ctx, ctx, PGA(), [const.StdDev.TOTAL]
    )
    
    # Convert from ln(g) to g
    pga_g = np.exp(mean[0])
    print(f"✅ Test calculation: M6.5 @ 20km → {pga_g:.4f}g")
    
    print("\n" + "="*70)
    print("✅ OpenQuake installation successful!")
    print("="*70)
    
    sys.exit(0)
    
except Exception as e:
    print(f"\n❌ Installation verification failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
EOF

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================================================"
    echo "✅ Installation Complete!"
    echo "========================================================================"
    echo ""
    echo "Next steps:"
    echo "  1. Copy openquake_adapter.py to src/"
    echo "  2. Run: python test_openquake_migration.py"
    echo "  3. Set use_openquake: True in config"
    echo ""
else
    echo ""
    echo "Installation failed - see errors above"
    exit 1
fi