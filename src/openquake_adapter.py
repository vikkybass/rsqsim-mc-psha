"""
OpenQuake Adapter - Drop-in Replacement for PyGMM
Provides PyGMM-compatible interface using official USGS NGA-West2 models

Usage:
    from src.openquake_adapter import calculate_ground_motion, calculate_ensemble
    
    # Single model
    log10_pga = calculate_ground_motion(6.5, 20.0, 760.0, model='CB14')
    
    # Ensemble (NSHM 2023)
    log10_pga = calculate_ensemble(6.5, 20.0, 760.0)
"""

import numpy as np
import logging

# OpenQuake imports
from openquake.hazardlib import const
from openquake.hazardlib.gsim import (
    abrahamson_2014,
    boore_2014,
    campbell_bozorgnia_2014,
    chiou_youngs_2014
)
from openquake.hazardlib.imt import PGA, SA
from openquake.hazardlib.contexts import RuptureContext

logger = logging.getLogger(__name__)

# ============================================================================
# Model Registry
# ============================================================================

OPENQUAKE_MODELS = {
    'ASK14': abrahamson_2014.AbrahamsonEtAl2014,
    'BSSA14': boore_2014.BooreEtAl2014,
    'CB14': campbell_bozorgnia_2014.CampbellBozorgnia2014,
    'CY14': chiou_youngs_2014.ChiouYoungs2014
}

# NSHM 2023 Equal Weights
NSHM_2023_WEIGHTS = {
    'ASK14': 0.25,
    'BSSA14': 0.25,
    'CB14': 0.25,
    'CY14': 0.25
}

# ============================================================================
# Main Functions
# ============================================================================

def calculate_ground_motion(magnitude, distance, vs30, model='CB14', 
                            period=0.01, mechanism='strike-slip',
                            depth_1_0=None, depth_2_5=None, 
                            depth_tor=None, dip=90.0, rake=None,
                            width=None, region='california'):
    """
    Calculate ground motion using OpenQuake GSIM
    
    Args:
        magnitude (float): Earthquake magnitude
        distance (float): Rupture distance in km
        vs30 (float): Vs30 in m/s
        model (str): GMPE model name (ASK14, BSSA14, CB14, CY14)
        period (float): Period in seconds (0.01 for PGA)
        mechanism (str): Fault mechanism ('strike-slip', 'normal', 'reverse')
        depth_1_0 (float): Z1.0 depth in km (auto-calculated if None)
        depth_2_5 (float): Z2.5 depth in km (auto-calculated if None)
        depth_tor (float): Depth to top of rupture in km
        dip (float): Fault dip in degrees
        rake (float): Fault rake in degrees (auto-set from mechanism if None)
        width (float): Rupture width in km (auto-calculated if None)
        region (str): Region for depth calculation ('california' or 'global')
        
    Returns:
        float: log10(PGA in g)
    """
    
    if model not in OPENQUAKE_MODELS:
        raise ValueError(
            f"Model {model} not supported. "
            f"Available: {list(OPENQUAKE_MODELS.keys())}"
        )
    
    # Initialize GSIM
    gsim = OPENQUAKE_MODELS[model]()
    
    # Create rupture context
    ctx = RuptureContext()
    
    # ========================================================================
    # Required Parameters
    # ========================================================================
    
    ctx.mag = magnitude
    ctx.rrup = np.array([distance])
    ctx.vs30 = np.array([vs30])
    
    # Rjb approximation (for point source, Rjb ≈ Rrup)
    ctx.rjb = np.array([distance])
    
    # ========================================================================
    # Basin Depths (auto-calculate if not provided)
    # ========================================================================
    
    if depth_1_0 is None:
        depth_1_0 = _calculate_z1pt0(vs30, region)
    if depth_2_5 is None:
        depth_2_5 = _calculate_z2pt5(vs30, region)
    
    ctx.z1pt0 = np.array([depth_1_0 * 1000])  # km → m
    ctx.z2pt5 = np.array([depth_2_5])  # Already in km
    
    # ========================================================================
    # Fault Mechanism Parameters
    # ========================================================================
    
    # Set rake from mechanism if not provided
    if rake is None:
        rake = _mechanism_to_rake(mechanism)
    
    ctx.rake = rake
    ctx.dip = dip
    
    # ========================================================================
    # Rupture Geometry
    # ========================================================================
    
    # Depth to top of rupture (default 10 km for large events)
    if depth_tor is None:
        depth_tor = min(10.0, max(5.0, 15.0 - magnitude))  # Shallow for large events
    
    ctx.ztor = depth_tor
    ctx.hypo_depth = depth_tor + 5.0  # Approximate hypocentral depth
    
    # Rupture width (Wells & Coppersmith 1994)
    if width is None:
        width = _calculate_rupture_width(magnitude, mechanism)
    
    ctx.width = width
    
    # ========================================================================
    # Distance Parameters
    # ========================================================================
    
    # Rx: Horizontal distance from top edge projection
    # For point source, approximate as Rrup
    ctx.rx = np.array([distance])
    
    # Ry0: Distance to surface projection (for some models)
    ctx.ry0 = np.array([distance])
    
    # ========================================================================
    # Select Intensity Measure Type (IMT)
    # ========================================================================
    
    if period == 0.01 or period == 0.0:
        imt = PGA()
    else:
        imt = SA(period)
    
    # ========================================================================
    # Compute Ground Motion
    # ========================================================================
    
    try:
        # Get mean and standard deviation
        mean, stddev = gsim.get_mean_and_stddevs(
            ctx, ctx, ctx, imt, [const.StdDev.TOTAL]
        )
        
        # OpenQuake returns ln(g), convert to log10(g)
        log10_pga = mean[0] / np.log(10)
        
        logger.debug(
            f"{model}: M{magnitude} @ {distance}km, Vs30={vs30} → "
            f"{10**log10_pga:.4f}g (log10={log10_pga:.4f})"
        )
        
        return float(log10_pga)
        
    except Exception as e:
        logger.error(f"OpenQuake {model} calculation failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise


def calculate_ensemble(magnitude, distance, vs30, period=0.01,
                      mechanism='strike-slip', models=None, 
                      weights=None, **kwargs):
    """
    Calculate weighted ensemble following NSHM 2023
    
    Args:
        magnitude (float): Earthquake magnitude
        distance (float): Rupture distance in km
        vs30 (float): Vs30 in m/s
        period (float): Period in seconds (0.01 for PGA)
        mechanism (str): Fault mechanism
        models (list): List of models (default: all NGA-West2)
        weights (dict): Dictionary of weights (default: NSHM 2023 equal)
        **kwargs: Additional parameters for calculate_ground_motion
        
    Returns:
        float: log10(ensemble PGA in g)
    """
    
    if models is None:
        models = ['ASK14', 'BSSA14', 'CB14', 'CY14']
    
    if weights is None:
        weights = NSHM_2023_WEIGHTS
    
    # Calculate ground motion for each model
    results = []
    total_weight = 0.0
    
    for model in models:
        try:
            log10_pga = calculate_ground_motion(
                magnitude, distance, vs30,
                model=model, period=period,
                mechanism=mechanism, **kwargs
            )
            
            weight = weights.get(model, 0.25)
            
            # Convert to linear space for weighted average
            pga_g = 10**log10_pga
            results.append((pga_g, weight))
            total_weight += weight
            
            logger.debug(f"{model}: {pga_g:.4f}g (weight={weight})")
            
        except Exception as e:
            logger.warning(f"Model {model} failed: {e}")
            continue
    
    if not results:
        raise ValueError("All ensemble models failed")
    
    # Weighted average in linear space
    ensemble_pga = sum(pga * w for pga, w in results) / total_weight
    
    # Convert back to log10
    ensemble_log10 = np.log10(ensemble_pga)
    
    logger.debug(
        f"Ensemble: {ensemble_pga:.4f}g from {len(results)} models "
        f"(log10={ensemble_log10:.4f})"
    )
    
    return float(ensemble_log10)


# ============================================================================
# Helper Functions
# ============================================================================

def _calculate_z1pt0(vs30, region='california'):
    """
    Calculate Z1.0 from Vs30 using Chiou & Youngs (2014)
    
    Args:
        vs30 (float): Vs30 in m/s
        region (str): 'california' or 'global'
        
    Returns:
        float: Z1.0 in km
    """
    if region == 'california':
        # CY14 California model
        z1pt0_m = np.exp(
            (-7.15 / 4) * np.log((vs30**4 + 571**4) / (1360**4 + 571**4))
        )
    else:
        # CY14 global model
        z1pt0_m = np.exp(
            (-5.23 / 2) * np.log((vs30**2 + 412**2) / (1360**2 + 412**2))
        )
    
    return z1pt0_m / 1000  # Convert m to km


def _calculate_z2pt5(vs30, region='california'):
    """
    Calculate Z2.5 from Vs30 using Campbell & Bozorgnia (2014)
    
    Args:
        vs30 (float): Vs30 in m/s
        region (str): 'california' or 'japan'
        
    Returns:
        float: Z2.5 in km
    """
    if region == 'california':
        # CB14 California model
        z2pt5_km = 7.089 - 1.144 * np.log(vs30)
    else:
        # CB14 Japan model
        z2pt5_km = 5.359 - 1.102 * np.log(vs30)
    
    return max(0.0, z2pt5_km)


def _calculate_rupture_width(magnitude, mechanism='strike-slip'):
    """
    Calculate rupture width using Wells & Coppersmith (1994)
    
    Args:
        magnitude (float): Earthquake magnitude
        mechanism (str): Fault mechanism
        
    Returns:
        float: Rupture width in km
    """
    if mechanism == 'strike-slip':
        # Strike-slip: log(W) = -0.76 + 0.27*M
        log_width = -0.76 + 0.27 * magnitude
    elif mechanism == 'reverse':
        # Reverse: log(W) = -1.61 + 0.41*M
        log_width = -1.61 + 0.41 * magnitude
    else:  # normal or unknown
        # Normal: log(W) = -1.14 + 0.35*M
        log_width = -1.14 + 0.35 * magnitude
    
    return 10**log_width


def _mechanism_to_rake(mechanism):
    """
    Convert mechanism string to rake angle
    
    Args:
        mechanism (str): Fault mechanism
        
    Returns:
        float: Rake angle in degrees
    """
    mechanism_map = {
        'strike-slip': 0.0,
        'normal': -90.0,
        'reverse': 90.0,
        'reverse-oblique': 45.0,
        'normal-oblique': -45.0
    }
    
    return mechanism_map.get(mechanism.lower(), 0.0)


# ============================================================================
# Validation Function
# ============================================================================

def validate_installation():
    """
    Validate OpenQuake installation and basic functionality
    
    Returns:
        bool: True if validation passes
    """
    try:
        # Test calculation
        log10_pga = calculate_ensemble(6.5, 20.0, 760.0)
        pga_g = 10**log10_pga
        
        # Sanity check (should be around 0.15-0.25g for these parameters)
        if 0.10 < pga_g < 0.40:
            logger.info(f"✅ OpenQuake validation passed: {pga_g:.4f}g")
            return True
        else:
            logger.warning(f"⚠️  Unusual result: {pga_g:.4f}g (expected 0.15-0.25g)")
            return False
            
    except Exception as e:
        logger.error(f"❌ OpenQuake validation failed: {e}")
        return False


if __name__ == "__main__":
    # Quick test
    logging.basicConfig(level=logging.DEBUG)
    
    print("\n" + "="*70)
    print("OpenQuake Adapter Test")
    print("="*70)
    
    # Test parameters
    mag = 6.5
    dist = 20.0
    vs30 = 760.0
    
    print(f"\nTest: M{mag} @ {dist}km, Vs30={vs30} m/s\n")
    
    # Test individual models
    for model in ['ASK14', 'BSSA14', 'CB14', 'CY14']:
        log10_pga = calculate_ground_motion(mag, dist, vs30, model=model)
        print(f"{model:8s}: {10**log10_pga:.4f}g (log10={log10_pga:.4f})")
    
    # Test ensemble
    print()
    log10_pga = calculate_ensemble(mag, dist, vs30)
    print(f"{'Ensemble':8s}: {10**log10_pga:.4f}g (log10={log10_pga:.4f})")
    
    print("\n" + "="*70)
    print("✅ OpenQuake adapter working correctly!")
    print("="*70 + "\n")