"""
Central Coast Region Configuration

Regional-specific configuration that inherits from base config.
Only contains Central Coast-specific overrides - no redundant settings.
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
# REGION-SPECIFIC DATA (Only things unique to Central Coast)
# ============================================================================

# Regional polygon for Central Coast (Santa Barbara to Monterey)
CENTRAL_COAST_POLYGON = [
    # Southern boundary (Ventura/Santa Barbara - staying onshore)
    [34.400, -119.700],   # Ventura area (start - onshore)
    [34.450, -119.800],   # Ventura coast
    
    # Western boundary (Pacific Coast - ONSHORE ONLY, avoiding Channel Islands)
    [34.550, -120.000],   # Santa Barbara area (moved inland from -119.970)
    [34.700, -120.400],   # North of Santa Barbara
    [35.000, -120.600],   # San Luis Obispo
    [35.200, -120.900],   # SLO north
    [35.500, -121.200],   # Big Sur region (staying onshore)
    [36.000, -121.600],   # Monterey area (staying onshore)
    [36.200, -121.700],   # Monterey Bay
    [36.519, -121.900],   # North Monterey (adjusted from -122.091 offshore)
    
    # Northern/Eastern boundary
    [36.547, -121.425],   # Inland
    [36.828, -121.110],   # East of Monterey Bay
    [36.814, -120.724],   # Inland
    [36.463, -120.636],   # Central Valley edge
    [35.982, -120.111],   # Inland
    [35.212, -119.848],   # Bakersfield area edge
    [34.400, -119.700],   # Back to start
]

# Major cities for visualization
CENTRAL_COAST_MAJOR_CITIES = {
    'Santa Barbara': (-119.70, 34.42),
    'San Luis Obispo': (-120.66, 35.28),
    'Salinas': (-121.66, 36.68),
    'Monterey': (-121.89, 36.60),
    'Santa Cruz': (-122.03, 36.97),
    'Watsonville': (-121.76, 36.91),
    'Santa Maria': (-120.44, 34.95),
    'Paso Robles': (-120.69, 35.63),
    'Hollister': (-121.40, 36.85),
    'King City': (-121.13, 36.21)
}

# Example sites (if not using grid)
CENTRAL_COAST_EXAMPLE_SITES = [
    (34.42, -119.70),   # Santa Barbara
    (35.28, -120.66),   # San Luis Obispo
    (36.68, -121.66),   # Salinas
    (36.60, -121.89)    # Monterey
]

CENTRAL_COAST_MAJOR_CITIES_SECOND = [
    (34.42, -119.70),   # Santa Barbara
    (35.28, -120.66),   # San Luis Obispo
    (36.68, -121.66),   # Salinas
    (36.60, -121.89),   # Monterey
    (36.97, -122.03),   # Santa Cruz
    (36.91, -121.76),   # Watsonville
    (34.95, -120.44),   # Santa Maria
    (35.63, -120.69),   # Paso Robles
    (36.85, -121.40),   # Hollister
    (36.21, -121.13)    # King City
]


# ============================================================================
# Helper Functions
# ============================================================================

def get_region_bounds():
    """Calculate bounding box from regional polygon"""
    lats = [point[0] for point in CENTRAL_COAST_POLYGON]
    lons = [point[1] for point in CENTRAL_COAST_POLYGON]
    
    return {
        "min_lat": min(lats),
        "max_lat": max(lats),
        "min_lon": min(lons),
        "max_lon": max(lons)
    }


def generate_paths(mode: str = "sequential"):
    """Generate standardized paths for Central Coast"""
    base_output = os.path.join(RSQSIM_WORK_DIR, 'output')
    
    return {
        # Input
        "windows_dir": f"{RSQSIM_WORK_DIR}/data/Catalog_4983/windows/central_coast/{mode}",
        
        # Output
        "output_dir": f"{base_output}/central_coast/{mode}",
        "log_dir": f"{RSQSIM_WORK_DIR}/logs/central_coast/{mode}",
        
        # Visualizations
        "viz_dir": f"{base_output}/central_coast/{mode}/visualizations",
        "maps_dir": f"{base_output}/central_coast/{mode}/visualizations/maps",
        "plots_dir": f"{base_output}/central_coast/{mode}/visualizations/plots",
        "gis_dir": f"{base_output}/central_coast/{mode}/visualizations/gis",
        
        # Summary
        "regional_summary_dir": f"{base_output}/central_coast/{mode}/regional_summary"
    }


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


def generate_grid_sites(spacing=0.1):
    """Generate sites within Central Coast polygon"""
    bounds = get_region_bounds()
    sites = []
    
    lat = bounds['min_lat']
    while lat <= bounds['max_lat']:
        lon = bounds['min_lon']
        while lon <= bounds['max_lon']:
            if point_in_polygon(lat, lon, CENTRAL_COAST_POLYGON):
                sites.append((lat, lon))
            lon += spacing
        lat += spacing
    
    logger.info(f"Generated {len(sites)} sites with {spacing}° spacing")
    return sites


# ============================================================================
# Main Configuration Function
# ============================================================================

def load_config(mode: str = "sequential"):
    """
    Load Central Coast configuration
    
    Inherits from base config and only overrides Central Coast-specific settings.
    
    Args:
        mode: Analysis mode ('sequential' or 'random')
    
    Returns:
        dict: Complete configuration for Central Coast
    """
    logger.info(f"🚀 Loading Central Coast config for {mode} mode")
    
    # 1. Load base configuration (contains all GMPE settings, defaults, etc.)
    base_config = load_gmpe_config()
    logger.debug("✅ Loaded base GMPE configuration")
    
    # 2. Get Central Coast-specific data
    bounds = get_region_bounds()
    paths = generate_paths(mode)
    
    # 3. Create directories
    create_directories(paths)
    
    # 4. Build Central Coast-specific configuration (ONLY overrides)
    central_coast_config = {
        # Regional information
        "region": {
            "name": "central_coast",
            "pygmm_region": "california",
            "description": "Central Coast (Santa Barbara to Monterey)",
            "polygon": CENTRAL_COAST_POLYGON,
            "bounds": bounds,
            "mode": mode,
            "major_cities": CENTRAL_COAST_MAJOR_CITIES
        },
        
        # Paths (Central Coast-specific)
        "paths": paths,
        
        # Site configuration (Central Coast-specific overrides)
        "site": {
            "grid_mode": False,
            "grid_lat_min": bounds["min_lat"],
            "grid_lat_max": bounds["max_lat"],
            "grid_lon_min": bounds["min_lon"],
            "grid_lon_max": bounds["max_lon"],
            "grid_lat_spacing": 0.1,
            "grid_lon_spacing": 0.1,
            "sites": generate_grid_sites(0.1),
            "max_distance_km": 300.0,
            # Inherit vs30, z1p0, scatter settings from base config
            **{k: v for k, v in base_config["site_defaults"].items() 
               if k in ["vs30", "z1p0", "z2p5", "include_scatter", "scatter_std_dev"]}
        },
        
        "gmpe": {
            # Choose one of the options below:
            
            # OPTION 1: NSHM 2023 Standard (recommended)
            "use_openquake": False,
            "use_ensemble": True,
            "models": ["ASK14", "BSSA14", "CB14", "CY14"],
            "ensemble_weights": {
                "ASK14": 0.25,
                "BSSA14": 0.25,
                "CB14": 0.25,
                "CY14": 0.25
            },
            
            # OPTION 2: Custom 2-model ensemble (uncomment to use)
            # "use_ensemble": True,
            # "models": ["CB14", "ASK14"],
            # "ensemble_weights": {
            #     "CB14": 0.6,
            #     "ASK14": 0.4
            # },
            
            # OPTION 3: Single model only (uncomment to use)
            # "use_ensemble": False,
            # "models": ["CB14"],
            # "ensemble_weights": {
            #     "CB14": 1.0
            # },
            
            # Common settings
            "default_model": "CB14",
            "mechanism": "strike-slip",
        },
        
        # Regional analysis (Central Coast-specific)
        "regional_analysis": {
            "enabled": True,
            "multi_window_comparison": True,
            "statistical_summary": True,
            "polygon_filtering": True
        },
        
        # Performance (Central Coast-specific if different from base)
        "resource_limits": {
            "max_memory_gb": 16,
            "batch_size": 50,
            "max_events_per_site": 20000
        }
    }
    
    # 5. Merge configurations (base + Central Coast overrides)
    final_config = {**base_config, **central_coast_config}
    
    # 6. Quick validation
    if not os.path.exists(paths["windows_dir"]):
        logger.warning(f"⚠️  Windows directory not found: {paths['windows_dir']}")
    else:
        csv_files = glob.glob(os.path.join(paths["windows_dir"], "*.csv"))
        logger.info(f"✅ Found {len(csv_files)} window files")
    
    # 7. Log GMPE configuration
    gmpe_cfg = final_config.get('gmpe', {})
    if gmpe_cfg.get('use_ensemble'):
        logger.info(f"📊 Using ensemble: {gmpe_cfg.get('models')}")
        logger.info(f"   Weights: {gmpe_cfg.get('ensemble_weights')}")
    else:
        logger.info(f"📊 Using single model: {gmpe_cfg.get('default_model')}")
    
    logger.info(f"✅ Central Coast configuration loaded for {mode} mode")
    return final_config

# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    print("Central Coast Configuration")
    print("=" * 60)
    
    # Test loading
    config = load_config("sequential")
    
    print(f"\n✅ Configuration loaded successfully:")
    print(f"   Region: {config['region']['name']}")
    print(f"   Mode: {config['region']['mode']}")
    print(f"   GMPE Model: {config['gmpe']['default_model']}")  # Inherited from base
    print(f"   Output: {config['paths']['output_dir']}")
    print(f"   Grid sites: {len(generate_grid_sites(0.1))}")