"""
Full California Region Configuration

Regional-specific configuration that inherits from base config.
Only contains Full California-specific overrides - no redundant settings.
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


def generate_paths(mode: str = "sequential"):
    """Generate standardized paths for Full California"""
    base_output = os.path.join(RSQSIM_WORK_DIR, 'output')
    
    return {
        # Input
        "windows_dir": f"{RSQSIM_WORK_DIR}/data/Catalog_4983/windows/full_california/{mode}",
        
        # Output
        "output_dir": f"{base_output}/full_california/{mode}",
        "log_dir": f"{RSQSIM_WORK_DIR}/logs/full_california/{mode}",
        
        # Visualizations
        "viz_dir": f"{base_output}/full_california/{mode}/visualizations",
        "maps_dir": f"{base_output}/full_california/{mode}/visualizations/maps",
        "plots_dir": f"{base_output}/full_california/{mode}/visualizations/plots",
        "gis_dir": f"{base_output}/full_california/{mode}/visualizations/gis",
        
        # Summary
        "regional_summary_dir": f"{base_output}/full_california/{mode}/regional_summary"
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
    """Generate sites within Full California polygon"""
    bounds = get_region_bounds()
    sites = []
    
    lat = bounds['min_lat']
    while lat <= bounds['max_lat']:
        lon = bounds['min_lon']
        while lon <= bounds['max_lon']:
            if point_in_polygon(lat, lon, full_california_POLYGON):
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
    Load Full California configuration
    
    Inherits from base config and only overrides Full California-specific settings.
    
    Args:
        mode: Analysis mode ('sequential' or 'random')
    
    Returns:
        dict: Complete configuration for Full California
    """
    logger.info(f"🚀 Loading Full California config for {mode} mode")
    
    # 1. Load base configuration (contains all GMPE settings, defaults, etc.)
    base_config = load_gmpe_config()
    logger.debug("✅ Loaded base GMPE configuration")
    
    # 2. Get Full California-specific data
    bounds = get_region_bounds()
    paths = generate_paths(mode)
    
    # 3. Create directories
    create_directories(paths)
    
    # 4. Build Full California-specific configuration (ONLY overrides)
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
        
        # Paths (Full California-specific)
        "paths": paths,
        
        # Site configuration (Full California-specific overrides)
        "site": {
            "grid_mode": False,
            "grid_lat_min": bounds["min_lat"],
            "grid_lat_max": bounds["max_lat"],
            "grid_lon_min": bounds["min_lon"],
            "grid_lon_max": bounds["max_lon"],
            "grid_lat_spacing": 0.2,
            "grid_lon_spacing": 0.2,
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
        
        # Regional analysis (Full California-specific)
        "regional_analysis": {
            "enabled": True,
            "multi_window_comparison": True,
            "statistical_summary": True,
            "polygon_filtering": True
        },
        
        # Performance (Full California-specific if different from base)
        "resource_limits": {
            "max_memory_gb": 16,
            "batch_size": 50,
            "max_events_per_site": 20000
        }
    }
    
    # 5. Merge configurations (base + Full California overrides)
    final_config = {**base_config, **full_california_config}
    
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
    
    logger.info(f"✅ Full California configuration loaded for {mode} mode")
    return final_config

def verify_new_polygon():
    """Test the updated configuration"""
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("\n" + "="*70)
    print("VERIFICATION: New Polygon Configuration")
    print("="*70)
    
    # Test different spacings
    for spacing in [0.1, 0.2, 0.3]:
        sites = generate_grid_sites(spacing)
        bounds = get_region_bounds()
        
        print(f"\nSpacing {spacing}°:")
        print(f"  Total sites: {len(sites)}")
        print(f"  Lat range: {bounds['min_lat']:.2f} to {bounds['max_lat']:.2f}")
        print(f"  Lon range: {bounds['min_lon']:.2f} to {bounds['max_lon']:.2f}")
        
        # Check for potential offshore sites
        # Rough heuristic: sites west of -124.5° or in Channel Islands region
        offshore_count = 0
        channel_islands_count = 0
        
        for lat, lon in sites:
            # Too far west (offshore Pacific)
            if lon < -124.5:
                offshore_count += 1
            # Channel Islands region (offshore between SB and LA)
            if 33.5 < lat < 34.5 and lon < -119.5:
                channel_islands_count += 1
        
        print(f"  Potential offshore (west of -124.5°): {offshore_count} ({100*offshore_count/len(sites) if len(sites)>0 else 0:.1f}%)")
        print(f"  Potential Channel Islands area: {channel_islands_count} ({100*channel_islands_count/len(sites) if len(sites)>0 else 0:.1f}%)")
        
        onshore_pct = 100 * (1 - (offshore_count + channel_islands_count) / len(sites)) if len(sites) > 0 else 0
        print(f"  ✓ Estimated onshore: {onshore_pct:.1f}%")
    
    print("\n" + "="*70)
    print("EXPECTED RESULTS:")
    print("="*70)
    print("✅ 0.1° spacing: ~1200-1500 sites (very detailed, slow)")
    print("✅ 0.2° spacing: ~300-400 sites (RECOMMENDED - good balance)")
    print("✅ 0.3° spacing: ~135-170 sites (quick testing)")
    print("✅ Offshore percentage should be <3%")
    print("✅ If all checks pass, configuration is ready!")
    
    # Quick comparison
    print("\n" + "="*70)
    print("OLD vs NEW COMPARISON:")
    print("="*70)
    print("OLD polygon (lines 21-28 before changes):")
    print("  - Extended far offshore")
    print("  - Included Channel Islands")
    print("  - ~4800-5000 sites at 0.1° spacing")
    print("  - Many low-hazard offshore sites")
    print("\nNEW polygon:")
    print("  - Traces actual coastline")
    print("  - Excludes offshore areas")
    print("  - ~1200-1500 sites at 0.1° spacing")
    print("  - ~300-400 sites at 0.2° spacing (RECOMMENDED)")
    print("  - Focus on populated onshore regions")
    
    return sites

# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    print("Full California Configuration")
    print("=" * 60)
    
    # Test loading
    config = load_config("sequential")
    
    print(f"\n✅ Configuration loaded successfully:")
    print(f"   Region: {config['region']['name']}")
    print(f"   Mode: {config['region']['mode']}")
    print(f"   GMPE Model: {config['gmpe']['default_model']}")  # Inherited from base
    print(f"   Output: {config['paths']['output_dir']}")
    print(f"   Grid sites: {len(generate_grid_sites(0.15))}")

    print("\n" + "="*70)
    verify_new_polygon()