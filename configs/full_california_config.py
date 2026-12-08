"""
Full California Region Configuration

Regional-specific configuration that inherits from base config.
Only contains Full California-specific overrides - no redundant settings.

FIX (2025-04): generate_paths() now accepts an `imt` parameter so that
PGA, SA(0.2), and SA(1.0) runs write to SEPARATE output directories and
never collide.  The IMT label is sanitised (parentheses removed) so it
is safe to use in shell paths without triggering bash eval errors.
"""

import os
from pathlib import Path
import logging
import glob

# Import base GMPE configuration
from configs.config import load_gmpe_config, RSQSIM_WORK_DIR


# Setup logging
logger = logging.getLogger(__name__)

# ============================================================================
# REGION-SPECIFIC DATA (Only things unique to Full California)
# ============================================================================

# Regional polygon for Full California
full_california_POLYGON = [
    # Southern border (Mexico-California border, San Diego area)
    [32.534, -117.124],   # San Diego (starting point, onshore)
    [32.715, -117.000],   # East of San Diego Bay
    [32.721, -116.000],   # Imperial Valley (eastern boundary)
    [33.000, -115.300],   # Southeast corner near Arizona border
    
    # Eastern border (Nevada and Arizona state line)
    [34.000, -115.500],   # Mojave Desert region
    [35.000, -116.000],   # Death Valley area
    [36.000, -117.000],   # Owens Valley (Eastern Sierra)
    [37.000, -118.000],   # High Sierra eastern boundary
    [38.000, -119.500],   # Near Reno, NV border
    [39.000, -120.000],   # Northeast California
    [40.500, -120.000],   # Lassen/Modoc County area
    [42.000, -120.000],   # Oregon border (eastern side)
    
    # Northern border (California-Oregon state line)
    [42.000, -121.500],   # Moving west along Oregon border
    [42.000, -124.000],   # Northwestern corner near coast
    
    # Western border (Pacific Ocean coastline - CAREFULLY TRACED TO STAY ONSHORE)
    [41.750, -124.200],   # Del Norte County (northernmost coastal point)
    [40.800, -124.150],   # Humboldt County coast
    [40.000, -124.100],   # Cape Mendocino area
    [39.500, -123.800],   # Mendocino County coast
    [39.000, -123.600],   # Southern Mendocino
    [38.500, -123.400],   # Sonoma County coast
    [38.000, -123.100],   # Marin County coastline
    [37.700, -122.500],   # San Francisco Bay area (staying onshore)
    [37.300, -122.300],   # San Mateo County
    [37.000, -122.100],   # Santa Clara County coast
    [36.600, -121.900],   # Santa Cruz area
    [36.200, -121.700],   # Northern Monterey County
    [36.000, -121.600],   # Monterey Peninsula
    [35.500, -121.200],   # Big Sur region
    [35.200, -120.900],   # Northern San Luis Obispo County
    [35.000, -120.600],   # San Luis Obispo area
    [34.700, -120.400],   # Northern Santa Barbara County
    [34.550, -120.000],   # Santa Barbara (MOVED INLAND - avoids Channel Islands offshore area)
    [34.400, -119.700],   # Ventura area
    [34.200, -119.400],   # Eastern Ventura County
    [34.100, -118.900],   # Malibu coastline
    [34.050, -118.700],   # Western Los Angeles (coastal)
    [34.000, -118.500],   # LAX/El Segundo area
    [33.900, -118.400],   # South Bay Los Angeles
    [33.750, -118.250],   # Long Beach/San Pedro harbor area
    [33.600, -118.100],   # Orange County northern coast
    [33.400, -117.800],   # Huntington Beach/Newport Beach
    [33.200, -117.600],   # South Orange County coast
    [33.000, -117.400],   # North San Diego County (Oceanside area)
    [32.850, -117.250],   # Carlsbad/Encinitas area
    [32.715, -117.157],   # San Diego County coast
    [32.534, -117.124],   # Back to starting point (completes polygon)
]

# Major cities for visualization (statewide)
full_california_MAJOR_CITIES = {
    'Los Angeles': (-118.25, 34.05),
    'San Diego': (-117.16, 32.72),
    'San Jose': (-121.89, 37.34),
    'San Francisco': (-122.42, 37.77),
    'Fresno': (-119.79, 36.75),
    'Sacramento': (-121.49, 38.58),
    'Long Beach': (-118.19, 33.77),
    'Oakland': (-122.27, 37.80),
    'Bakersfield': (-119.02, 35.37),
    'Anaheim': (-117.91, 33.84),
    'Santa Ana': (-117.87, 33.75),
    'Riverside': (-117.40, 33.95),
    'Stockton': (-121.29, 37.96),
    'Irvine': (-117.83, 33.68),
    'Chula Vista': (-117.08, 32.64)
}

# Example sites (if not using grid)
full_california_EXAMPLE_SITES = [
    (34.05, -118.25),   # Los Angeles
    (32.72, -117.16),   # San Diego
    (37.34, -121.89),   # San Jose
    (37.77, -122.42),   # San Francisco
    (36.75, -119.79),   # Fresno
    (38.58, -121.49)    # Sacramento
]

full_california_MAJOR_CITIES_SECOND = [
    (34.05, -118.25),   # Los Angeles
    (32.72, -117.16),   # San Diego
    (37.34, -121.89),   # San Jose
    (37.77, -122.42),   # San Francisco
    (36.75, -119.79),   # Fresno
    (38.58, -121.49),   # Sacramento
    (33.77, -118.19),   # Long Beach
    (37.80, -122.27),   # Oakland
    (35.37, -119.02),   # Bakersfield
    (33.84, -117.91),   # Anaheim
    (33.75, -117.87),   # Santa Ana
    (33.95, -117.40),   # Riverside
    (37.96, -121.29),   # Stockton
    (33.68, -117.83),   # Irvine
    (32.64, -117.08)    # Chula Vista
]


# ============================================================================
# IMT label helper
# ============================================================================

def _imt_dir_label(imt: str) -> str:
    """
    Convert an IMT string to a shell-safe directory label.

    Examples
    --------
    'PGA'     -> 'pga'
    'SA(0.2)' -> 'sa0p2'
    'SA(1.0)' -> 'sa1p0'
    """
    label = imt.strip().lower()
    # Remove parentheses and replace decimal point with 'p'
    label = label.replace('(', '').replace(')', '').replace('.', 'p')
    return label


# ============================================================================
# Helper Functions
# ============================================================================

def get_region_bounds():
    """Calculate bounding box from regional polygon"""
    lats = [point[0] for point in full_california_POLYGON]
    lons = [point[1] for point in full_california_POLYGON]
    
    return {
        "min_lat": min(lats),
        "max_lat": max(lats),
        "min_lon": min(lons),
        "max_lon": max(lons)
    }


def generate_paths(mode: str = "sequential", imt: str = "PGA"):
    """
    Generate standardised paths for Full California.

    Parameters
    ----------
    mode : str
        'sequential' or 'random'
    imt : str
        Intensity measure type: 'PGA', 'SA(0.2)', or 'SA(1.0)'.
        The label is sanitised so paths never contain parentheses,
        which previously caused bash `eval` failures on the cluster.
    """
    imt_label = _imt_dir_label(imt)          # e.g. 'pga', 'sa0p2', 'sa1p0'
    base_output = os.path.join(RSQSIM_WORK_DIR, 'output')
    region_imt  = f"full_california_{imt_label}"   # e.g. 'full_california_pga'

    return {
        # Input (same windows regardless of IMT)
        "windows_dir": f"{RSQSIM_WORK_DIR}/data/Catalog_4983/windows/full_california/{mode}",

        # Output — IMT-specific subdirectory prevents cross-IMT collisions
        "output_dir": f"{base_output}/{region_imt}/{mode}",
        "log_dir":    f"{RSQSIM_WORK_DIR}/logs/{region_imt}/{mode}",

        # Visualisations
        "viz_dir":   f"{base_output}/{region_imt}/{mode}/visualizations",
        "maps_dir":  f"{base_output}/{region_imt}/{mode}/visualizations/maps",
        "plots_dir": f"{base_output}/{region_imt}/{mode}/visualizations/plots",
        "gis_dir":   f"{base_output}/{region_imt}/{mode}/visualizations/gis",

        # Summary
        "regional_summary_dir": f"{base_output}/{region_imt}/{mode}/regional_summary",
    }


def generate_grid_sites(spacing: float = 0.25):
    """Generate grid sites within the Full California polygon"""
    bounds = get_region_bounds()
    sites = []
    
    lat = bounds["min_lat"]
    while lat <= bounds["max_lat"]:
        lon = bounds["min_lon"]
        while lon <= bounds["max_lon"]:
            if point_in_polygon(lat, lon, full_california_POLYGON):
                sites.append((round(lat, 4), round(lon, 4)))
            lon += spacing
        lat += spacing
    
    return sites


def create_directories(paths: dict):
    """Create all necessary directories"""
    essential_dirs = [
        "output_dir", "log_dir", "viz_dir",
        "maps_dir", "plots_dir", "gis_dir", "regional_summary_dir"
    ]
    
    created = []
    failed = []
    
    for key in essential_dirs:
        if key in paths:
            try:
                Path(paths[key]).mkdir(parents=True, exist_ok=True)
                created.append(paths[key])
                logger.debug(f"✅ Created: {paths[key]}")
            except Exception as e:
                failed.append((paths[key], str(e)))
                logger.error(f"❌ Failed to create {paths[key]}: {e}")
    
    if failed:
        raise RuntimeError(f"Failed to create {len(failed)} directories")
    
    logger.info(f"✅ Created {len(created)} directories")
    return len(created)


def point_in_polygon(lat, lon, polygon):
    """Check if point is inside polygon using ray casting"""
    x, y = lon, lat
    n = len(polygon)
    inside = False
    
    p1x, p1y = polygon[0][1], polygon[0][0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n][1], polygon[i % n][0]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside


def load_config(mode: str = "sequential", imt: str = "PGA"):
    """
    Load the complete Full California configuration.

    Parameters
    ----------
    mode : str
        'sequential' or 'random'
    imt : str
        Intensity measure type passed through to generate_paths().
    """
    logger.info(f"🚀 Loading Full California config for mode={mode}, imt={imt}")

    # 1. Load base configuration
    base_config = load_gmpe_config()
    logger.debug("✅ Loaded base GMPE configuration")

    # 2. Get Full California-specific data
    bounds = get_region_bounds()
    paths  = generate_paths(mode, imt)

    # 3. Create directories
    create_directories(paths)

    # 4. Determine numeric period from IMT string
    imt_upper = imt.strip().upper()
    if imt_upper == "PGA":
        period = 0.01
    elif imt_upper.startswith("SA(") and imt_upper.endswith(")"):
        period = float(imt_upper[3:-1])
    else:
        period = 0.01
        logger.warning(f"⚠️  Unrecognised IMT '{imt}', defaulting period to 0.01 (PGA)")

    # 5. Build Full California-specific configuration
    full_california_config = {
        # Regional information
        "region": {
            "name": "full_california",
            "pygmm_region": "california",
            "description": "Full California",
            "polygon": full_california_POLYGON,
            "bounds": bounds,
            "mode": mode,
            "major_cities": full_california_MAJOR_CITIES
        },

        # Paths (IMT-specific)
        "paths": paths,

        # Site configuration
        "site": {
            "grid_mode": False,
            "grid_lat_min": bounds["min_lat"],
            "grid_lat_max": bounds["max_lat"],
            "grid_lon_min": bounds["min_lon"],
            "grid_lon_max": bounds["max_lon"],
            "grid_lat_spacing": 0.2,
            "grid_lon_spacing": 0.2,
            "sites": generate_grid_sites(0.25),
            "max_distance_km": 300.0,
            **{k: v for k, v in base_config["site_defaults"].items()
               if k in ["vs30", "z1p0", "z2p5", "include_scatter", "scatter_std_dev"]}
        },

        "gmpe": {
            "use_openquake": False,
            "use_ensemble": True,
            "models": ["ASK14", "BSSA14", "CB14", "CY14"],
            "ensemble_weights": {
                "ASK14": 0.25,
                "BSSA14": 0.25,
                "CB14": 0.25,
                "CY14": 0.25,
            },
            "default_model": "CB14",
            "mechanism": "strike-slip",
            # IMT driven by the function argument — no more hardcoded strings
            "imt": imt,
            "period": period,
        },

        # Regional analysis
        "regional_analysis": {
            "enabled": True,
            "multi_window_comparison": True,
            "statistical_summary": True,
            "polygon_filtering": True,
        },

        # Performance
        "resource_limits": {
            "max_memory_gb": 16,
            "batch_size": 50,
            "max_events_per_site": 20000,
        },
    }

    # 6. Merge configurations
    final_config = {**base_config, **full_california_config}

    # 7. Quick validation
    if not os.path.exists(paths["windows_dir"]):
        logger.warning(f"⚠️  Windows directory not found: {paths['windows_dir']}")
    else:
        csv_files = glob.glob(os.path.join(paths["windows_dir"], "*.csv"))
        logger.info(f"✅ Found {len(csv_files)} window files")

    gmpe_cfg = final_config.get('gmpe', {})
    if gmpe_cfg.get('use_ensemble'):
        logger.info(f"📊 Ensemble: {gmpe_cfg.get('models')}  IMT={imt}  period={period}s")
    else:
        logger.info(f"📊 Single model: {gmpe_cfg.get('default_model')}  IMT={imt}")

    logger.info(f"✅ Full California config loaded  mode={mode}  imt={imt}")
    return final_config


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    for test_imt in ["PGA", "SA(0.2)", "SA(1.0)"]:
        print(f"\n{'='*60}")
        print(f"IMT: {test_imt}")
        paths = generate_paths("sequential", test_imt)
        print(f"  output_dir : {paths['output_dir']}")
        print(f"  log_dir    : {paths['log_dir']}")