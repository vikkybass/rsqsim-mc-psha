import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
import glob
import argparse
import time
import cProfile
import pstats
import multiprocessing as mp
from src.memory_manager import MemoryManager, BatchProcessor
from src.rupture_geometry import (
    RSQSimGeometryReader,
    RSQSimCatalogReader,
    EventRupture
)

# Add the project root to the path to import from src
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# ============================================================================
# Module-level globals for worker processes (memory-optimized parallelism)
# ============================================================================
_worker_catalog_events = None
_worker_geometry = None
_worker_rupture_cache = None
_worker_site_config = None
_worker_default_model = None


def _init_worker(catalog_events, geometry, rupture_cache, site_config, default_model):
    """
    Initializer for worker processes in mp.Pool.
    Called once per worker when the pool starts.
    Data is inherited via fork() copy-on-write, NOT pickled per task.
    """
    global _worker_catalog_events, _worker_geometry, _worker_rupture_cache
    global _worker_site_config, _worker_default_model
    
    _worker_catalog_events = catalog_events
    _worker_geometry = geometry
    _worker_rupture_cache = rupture_cache
    _worker_site_config = site_config
    _worker_default_model = default_model


def _process_site_wrapper(site_data):
    """
    Lightweight wrapper that only receives site_data (3 values: index, lat, lon).
    Reads shared data from module globals set by _init_worker.
    """
    return process_single_site((
        site_data,
        _worker_catalog_events,
        _worker_site_config,
        _worker_default_model,
        _worker_geometry,
        _worker_rupture_cache
    ))


def split_sites_across_nodes(sites):
    """Force single-node processing to avoid result collection issues"""
    import os
    
    total_nodes = int(os.environ.get('SLURM_NPROCS', 1))
    if total_nodes > 1:
        logger.info(f"SLURM detected {total_nodes} nodes, forcing single-node processing for {len(sites)} sites")
    
    return sites

def get_window_time_range_from_results(all_site_results):
    """Extract actual time range from synthetic events across all sites"""
    all_times = []
    
    for site_result in all_site_results:
        synthetic_events = site_result.get('synthetic_events', [])
        if synthetic_events:
            times = [event.time for event in synthetic_events]
            all_times.extend(times)
    
    if all_times:
        min_time = min(all_times)
        max_time = max(all_times)
        return f"{min_time:,.0f} - {max_time:,.0f} years"
    
    return "No time data"

# Add at the top of the file
def setup_cluster_storage():
    """Setup storage for cluster execution"""
    import os
    work_dir = os.environ.get('RSQSIM_WORK_DIR', '/scratch/olawoyiv/rsqsim_data')
    project_dir = os.environ.get('RSQSIM_PROJECT_DIR', '/projects/ebelseismo/olawoyiv')
    
    # Create directories
    os.makedirs(f"{work_dir}/output", exist_ok=True)
    os.makedirs(f"{work_dir}/logs", exist_ok=True)
    os.makedirs(f"{project_dir}/rsqsim_results", exist_ok=True)
    
    return work_dir, project_dir

# Add backup function
def backup_results(output_file):
    """Backup results to project directory"""
    import shutil
    import os
    project_dir = os.environ.get('RSQSIM_PROJECT_DIR', '/projects/ebelseismo/olawoyiv')
    if os.path.exists(output_file):
        backup_path = f"{project_dir}/rsqsim_results/{os.path.basename(output_file)}"
        shutil.copy2(output_file, backup_path)
        print(f"Backed up to: {backup_path}")

# Import ALL the functions from new_Ran.py that we need
from src.new_Ran import (
    load_gmpe_coefficients,
    MaxAcc,
    calculate_hazard_values,
    output_site_results,
    logger,
    calculate_distance,
    safe_open_file,
    # Import visualization functions from new_Ran.py
    plot_hazard_curves,
    calculate_distance_vectorized,
    visualize_hazard_results,
    create_hazard_map,
    get_top_hazard_sites,
    generate_visualizations,
    export_hazard_for_gis
)

# Optional: Can still import log_a for backward compatibility
# from src.unified_gmpe import log_a
from src.gmpe_adapter import RSQSimEvent, RSQSimGMPEAdapter

def setup_region_logging(region_name: str, log_dir: str = "logs") -> None:
    """Setup logging for a specific region"""
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)
    
    log_file = log_path / f"gm_simulation_{region_name}.log"
    
    # Configure logging with both file and console handlers
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def load_regional_bounds(windows_metadata_file: str) -> Dict:
    """
    Load regional bounds from the time window metadata file
    """
    try:
        metadata_df = pd.read_csv(windows_metadata_file)
        
        # Extract bounds from metadata
        bounds = {
            'min_lat': metadata_df['min_lat'].iloc[0],
            'max_lat': metadata_df['max_lat'].iloc[0], 
            'min_lon': metadata_df['min_lon'].iloc[0],
            'max_lon': metadata_df['max_lon'].iloc[0],
            'region_name': metadata_df['region'].iloc[0] if 'region' in metadata_df.columns else 'unknown'
        }
        
        logger.info(f"Loaded regional bounds: {bounds}")
        return bounds
        
    except Exception as e:
        logger.error(f"Error loading regional bounds: {e}")
        raise

def generate_regional_sites(bounds: Dict, site_config: Dict) -> List[Tuple[float, float]]:
    """
    Generate sites based on configuration - FIXED VERSION
    """
    
    if site_config.get('grid_mode', True):
        # FIXED: Always try to use site_config bounds first, then bounds parameter
        lat_min = site_config.get('grid_lat_min')
        lat_max = site_config.get('grid_lat_max')
        lon_min = site_config.get('grid_lon_min')
        lon_max = site_config.get('grid_lon_max')
        
        # If site_config doesn't have bounds, use bounds parameter
        if lat_min is None and bounds:
            lat_min = bounds['min_lat']
            lat_max = bounds['max_lat']
            lon_min = bounds['min_lon'] 
            lon_max = bounds['max_lon']
        
        # Final fallback to defaults (this should rarely happen now)
        if lat_min is None:
            lat_min = 33.5
            lat_max = 34.5
            lon_min = -119.0
            lon_max = -118.0
            logger.warning("Using fallback grid bounds - check your configuration!")
        
        # Get spacing from config
        lat_spacing = site_config.get('grid_lat_spacing', 0.1)
        lon_spacing = site_config.get('grid_lon_spacing', 0.1)
        
        # FIXED: Generate grid using bounds and spacing (no hardcoded counts)
        lats = np.arange(lat_min, lat_max + lat_spacing/2, lat_spacing)
        lons = np.arange(lon_min, lon_max + lon_spacing/2, lon_spacing)
        
        sites = [(lat, lon) for lat in lats for lon in lons]
        
        logger.info(f"FIXED Grid generation:")
        logger.info(f"  Bounds: lat [{lat_min:.2f}, {lat_max:.2f}], lon [{lon_min:.2f}, {lon_max:.2f}]")
        logger.info(f"  Spacing: {lat_spacing:.3f}° lat, {lon_spacing:.3f}° lon")
        logger.info(f"  Generated: {len(lats)} lats × {len(lons)} lons = {len(sites)} sites")
        
    else:
        # Individual sites mode
        sites = site_config.get('sites', [(34.05, -118.25)])
        logger.info(f"Using {len(sites)} individual sites")
    
    return sites

def process_single_site(args):
    """
    Process a single site - OPTIMIZED with vectorized pre-filtering
    

    OPTIMIZATIONS:
    - Uses calculate_distance_vectorized() for bulk epicentral distance filtering
    - Only iterates over nearby events (skips distant events entirely)

    FIXES (preserved):
    - Uses fixed gmpe_adapter with proper distance calculations
    - Passes EventRupture for accurate R_rup and R_jb
    - Includes width and dip in calculations
    """
    site_data, catalog_events, site_config, default_model, geometry, rupture_cache = args
    site_idx, site_lat, site_lon = site_data

    import logging
    import numpy as np
    logger = logging.getLogger(__name__)

    logger.info(f"Processing site {site_idx + 1}: ({site_lat:.4f}, {site_lon:.4f})")

    # Get filtering parameters
    min_threshold = site_config.get('min_ground_motion')

    if min_threshold is None:
        min_threshold = site_config.get('output_settings', {}).get('min_ground_motion', 0.05)

    

    max_distance = site_config.get('max_distance_km')

    if max_distance is None:
        max_distance = site_config.get('simulation', {}).get('filtering', {}).get('max_distance_km', 300.0)


    vs30 = site_config.get('vs30', 760.0)
    gmpe_config = site_config.get('gmpe', {})

    use_ensemble = gmpe_config.get('use_ensemble', True)
    models = gmpe_config.get('models', ['ASK14', 'BSSA14', 'CB14', 'CY14'])
    weights = gmpe_config.get('ensemble_weights', None)
    mechanism = gmpe_config.get('mechanism', 'strike-slip')
    period = gmpe_config.get('period', 0.01)
    imt_label = gmpe_config.get('imt', 'PGA')

    from src.gmpe_calculator import GMPECalculator
    calculator = GMPECalculator(models=models, weights=weights)

    adapter = RSQSimGMPEAdapter(
        geometry_reader=geometry,
        calculator=calculator,
        use_ensemble=use_ensemble,
        vs30=vs30,
        mechanism=mechanism
    )

    

    # =========================================================================
    # OPTIMIZATION: Vectorized epicentral distance pre-filter
    # Uses existing calculate_distance_vectorized from new_Ran.py
    # Replaces ~396k individual geodesic() calls with one numpy operation
    # =========================================================================
    coords = np.array([[e.cent_lat, e.cent_lon] for e in catalog_events])
    epic_dists_km = calculate_distance_vectorized(site_lat, site_lon, coords)

    # 2026-11-04: per-event buffer instead of a fixed +50 km.
    # The centroid lies inside the rupture's bounding box, so every slipped patch is
    # within bbox_diagonal of it. A fixed +50 km dropped long ruptures (e.g. M7.8 San
    # Andreas, ~300 km long) whose centroid is >350 km away but whose end is <300 km
    # from the site. The exact R_rup <= max_distance test below still decides.
    if rupture_cache is not None:
        extent_km = np.array([
            rupture_cache[e.event_id].bbox_diagonal / 1000.0
            if e.event_id in rupture_cache else 50.0
            for e in catalog_events])
    else:
        extent_km = np.full(len(catalog_events), 50.0)
    nearby_mask = epic_dists_km <= (max_distance + np.maximum(extent_km, 50.0) + 5.0)
    nearby_indices = np.where(nearby_mask)[0]
    events_too_distant = int((~nearby_mask).sum())

    logger.info(f"  Vectorized pre-filter: {len(nearby_indices)} / {len(catalog_events)} events within "
                f"{max_distance:.0f} km + per-event rupture extent of the centroid")

    

    # Storage for significant events
    synthetic_events = []

    # Counters for statistics
    total_events_processed = len(catalog_events)
    events_above_threshold = 0
    events_below_threshold = 0

    
    # =========================================================================
    # Only iterate over nearby events (the expensive part: rupture distances + GMPE)
    # =========================================================================

    for idx in nearby_indices:
        event = catalog_events[idx]
        epicentral_dist = epic_dists_km[idx]

        try:
            # Get EventRupture for proper distance calculations
            event_rupture = None
            if rupture_cache is not None and event.event_id in rupture_cache:
                try:
                    event_rupture = rupture_cache[event.event_id]
                    rrup, rjb, nearest_patch = event_rupture.distance_to_site_latlon(
                        site_lat, site_lon
                    )

                    if rrup > max_distance:
                        events_too_distant += 1
                        continue 

                except Exception as e:
                    logger.debug(f"Rupture distance failed for event {event.event_id}: {e}")
                    event_rupture = None

                    if epicentral_dist > max_distance:
                        events_too_distant += 1
                        continue

            else:
                if epicentral_dist > max_distance:
                    events_too_distant += 1
                    continue

            # Calculate ground motion
            gm_result = adapter.calculate_ground_motion_from_event(
                event=event,
                site_lat=site_lat,
                site_lon=site_lon,
                event_rupture=event_rupture,
                vs30=vs30,
                period=period
            )

            # Extract median results
            log10_im = gm_result['log10_pga']
            im_g = gm_result['pga_g']

            # ================================================================
            # SAMPLE ALEATORY VARIABILITY (sigma)
            # Standard PSHA practice: ln(PGA) = ln(median) + epsilon * sigma
            # Without this, all events of same M/R produce identical PGA,
            # creating step-function hazard curves that underestimate tail
            # probabilities driving 2% in 50yr hazard.
            # See test_rsqsim_psha_diagnostic.py Tests 2-5 for validation.
            # ================================================================
            sigma = gm_result.get('total_stddev', gm_result.get('stddev', 0.6))
            epsilon = np.random.standard_normal()
            epsilon = np.clip(epsilon, -3, 3)  # Truncate at +/-3 sigma (USGS practice)
            im_g = im_g * np.exp(epsilon * sigma)
            log10_im = np.log10(im_g)

            # Filter by threshold
            if im_g >= min_threshold:

                # Create MaxAcc object for hazard analysis
                synthetic_event = MaxAcc(
                    time=event.time,
                    lat=event.cent_lat,
                    lon=event.cent_lon,
                    mag=event.magnitude,
                    log10_a=log10_im,
                    epic_d=gm_result['distance_rup']  # Use proper rupture distance
                )
                
                synthetic_events.append(synthetic_event)
                events_above_threshold += 1
            else:
                events_below_threshold += 1    

        except Exception as e:
            logger.warning(f"Error processing event {event.event_id}: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            continue

    # Log filtering statistics
    logger.info(f"Site {site_idx + 1} filtering results:")
    logger.info(f"  Total events in catalog: {total_events_processed}")
    logger.info(f"  Events too distant (>{max_distance}km): {events_too_distant}")
    logger.info(f"  Events processed for GM: {total_events_processed - events_too_distant}")
    logger.info(f"  Events above threshold ({min_threshold}g): {events_above_threshold}")
    logger.info(f"  Events below threshold (filtered): {events_below_threshold}")

    if total_events_processed > 0:
        filter_rate = (events_above_threshold / total_events_processed) * 100
        logger.info(f"  Retention rate: {filter_rate:.2f}%")

    return {
        'site_lat': site_lat,
        'site_lon': site_lon,
        'site_index': site_idx,
        'synthetic_events': synthetic_events,
        'filtering_stats': {
            'processed': total_events_processed,
            'above_threshold': events_above_threshold,
            'below_threshold': events_below_threshold,
            'too_distant': events_too_distant
        }
    }

def simulate_ground_motion_for_window(
    window_file: str,
    site_config: Dict,
    output_dir: str,                          
    gmpe_config_path: Optional[str] = None,  
    regional_bounds: Optional[Dict] = None,
    config: Optional[Dict] = None
) -> Tuple[str, str, str]:
    """
    Simulate ground motion for RSQSim catalog window - CLEANED FINAL VERSION
    
    All PyGMM fixes applied, all legacy code removed.
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create visualization subdirectories
    viz_output_dir = os.path.join(output_dir, "visualizations")
    os.makedirs(viz_output_dir, exist_ok=True)
    os.makedirs(os.path.join(viz_output_dir, "maps"), exist_ok=True)
    os.makedirs(os.path.join(viz_output_dir, "plots"), exist_ok=True)
    os.makedirs(os.path.join(viz_output_dir, "gis"), exist_ok=True)
    
    # STEP 1: Load Geometry and Catalog Readers
    try:
        geometry_file = config.get('geom_paths', {}).get('geometry_file', 
                                                         '/home/olawoyiv/rsqsim_mc/data/Catalog_4983/geometry.flt')
        geometry = RSQSimGeometryReader(geometry_file)
        logger.info(f"Loaded {len(geometry.patches)} fault patches from {geometry_file}")
    except Exception as e:
        logger.warning(f"Could not load geometry: {e}. Falling back to epicentral distance")
        geometry = None

    try:
        catalog_base = config.get('geom_paths', {}).get('catalog_base', 
                                                        '/home/olawoyiv/rsqsim_mc/data/Catalog_4983')
        catalog_reader = RSQSimCatalogReader(
            f"{catalog_base}/catalog.eList",
            f"{catalog_base}/catalog.pList",
            f"{catalog_base}/catalog.dList",
            f"{catalog_base}/catalog.tList"
        )
        logger.info("Loaded RSQSim catalog readers for rupture distance")
    except Exception as e:
        logger.warning(f"Could not load catalog readers: {e}")
        catalog_reader = None
    
    # STEP 2: Load RSQSim Catalog as RSQSimEvent Objects
    try:
        catalog_df = pd.read_csv(window_file)
        logger.info(f"Loaded RSQSim synthetic catalog: {len(catalog_df)} events from {window_file}")
    except Exception as e:
        logger.error(f"Error loading window file {window_file}: {e}")
        raise
    
    from src.gmpe_adapter import RSQSimEvent
    
    catalog_events = []
    for idx, row in catalog_df.iterrows():
        try:
            event = RSQSimEvent.from_csv_row(row)
            catalog_events.append(event)
        except Exception as e:
            logger.warning(f"Error loading event {idx}: {e}")
            continue
    
    logger.info(f"Loaded {len(catalog_events)} RSQSimEvent objects")
    
    if catalog_events:
        mags = [e.magnitude for e in catalog_events]
        lats = [e.cent_lat for e in catalog_events]
        lons = [e.cent_lon for e in catalog_events]
        logger.info(f"  Magnitude range: {min(mags):.1f} to {max(mags):.1f}")
        logger.info(f"  Spatial bounds: lat [{min(lats):.2f}, {max(lats):.2f}], "
                   f"lon [{min(lons):.2f}, {max(lons):.2f}]")
    
    # STEP 3: Get GMPE Configuration
    gmpe_cfg = config.get('gmpe', {})

    if gmpe_cfg.get('use_ensemble', False):
        models = gmpe_cfg.get('models', [])
        weights = gmpe_cfg.get('ensemble_weights', {})
        
        if len(models) == 4 and set(models) == {'ASK14', 'BSSA14', 'CB14', 'CY14'}:
            default_model = "NSHM2023-Ensemble(ASK14+BSSA14+CB14+CY14)"
        else:
            default_model = f"Ensemble({'+'.join(sorted(models))})"
        
        logger.info(f"Using ensemble: {default_model}")
    else:
        default_model = gmpe_cfg.get('default_model', 'CB14')
        logger.info(f"Using single model: {default_model}")
        
    # STEP 4: Generate Sites
    if site_config.get('grid_mode', True):
        sites = generate_regional_sites(regional_bounds, site_config)
    else:
        sites = site_config.get('sites', [(site_config.get('lat', 34.05), 
                                           site_config.get('lon', -118.25))])
        logger.info(f"Using {len(sites)} individual sites from configuration")
    
    sites = split_sites_across_nodes(sites)
    
    # STEP 5: Set Filtering Parameters
    min_gm = config.get('output_settings', {}).get('min_ground_motion')
    if min_gm is None:
        raise ValueError("Missing 'min_ground_motion' in config['output_settings']")
    
    site_config['min_ground_motion'] = min_gm
    site_config['gmpe'] = gmpe_cfg
    
    if 'max_distance_km' not in site_config:
        max_dist = config.get('simulation', {}).get('filtering', {}).get('max_distance_km')
        if max_dist is None:
            max_dist = config.get('computation', {}).get('maximum_distance', 300.0)
        site_config['max_distance_km'] = max_dist
    
    logger.info(f"Filtering: min_gm={site_config['min_ground_motion']}g, max_dist={site_config['max_distance_km']}km")
    
    # STEP 6: Build Rupture Cache
    rupture_cache = None
    
    if catalog_reader and geometry and catalog_events:
        logger.info("Pre-building rupture surfaces for all events...")
        unique_event_ids = list(set(e.event_id for e in catalog_events))
        
        rupture_cache = {}
        start_time = time.time()
        
        for idx, event_id in enumerate(unique_event_ids):
            try:
                rupture_cache[int(event_id)] = catalog_reader.get_event_rupture(
                    int(event_id), geometry
                )
            except Exception as e:
                logger.warning(f"Could not build rupture for event {event_id}: {e}")
        
        elapsed = time.time() - start_time
        patch_counts = [rup.n_patches for rup in rupture_cache.values()] if rupture_cache else [0]
        logger.info(f"Rupture cache built: {len(rupture_cache)} events in {elapsed:.1f}s "
                   f"(avg {np.mean(patch_counts):.0f} patches/event, max {max(patch_counts)})")


    slurm_cpus = int(os.getenv("SLURM_CPUS_PER_TASK", "0")) or mp.cpu_count()
    max_workers = min(slurm_cpus, len(sites))
    
    site_data_list = [(i, lat, lon) for i, (lat, lon) in enumerate(sites)]
    
    # Sort heaviest sites first (near major faults) for better load balancing
    fault_center_lat, fault_center_lon = 35.5, -118.0
    site_data_list.sort(
        key=lambda x: abs(x[1] - fault_center_lat) + abs(x[2] - fault_center_lon)
    )
    
    logger.info(f"Parallel setup: {max_workers} workers for {len(sites)} sites "
               f"(SLURM_CPUS={os.getenv('SLURM_CPUS_PER_TASK', 'NOT SET')})")
    
    # STEP 8: Process Sites in Parallel using mp.Pool with initializer
    # Data is shared via fork() copy-on-write, NOT pickled per task
    all_site_results = []
    
    with mp.Pool(
        processes=max_workers,
        initializer=_init_worker,
        initargs=(catalog_events, geometry, rupture_cache, site_config, default_model)
    ) as pool:
        
        completed = 0
        total_events_above_threshold = 0
        total_events_processed = 0
        total_events_too_distant = 0
        
        for site_result in pool.imap_unordered(_process_site_wrapper, site_data_list, chunksize=1):
            try:
                all_site_results.append(site_result)
                completed += 1

                if completed % 200 == 0:
                    import gc
                    gc.collect()
                    
                stats = site_result['filtering_stats']
                total_events_processed += stats['processed']
                total_events_above_threshold += stats['above_threshold']
                total_events_too_distant += stats['too_distant']
                
                if completed % 100 == 0:
                    overall_filter_rate = (total_events_above_threshold / total_events_processed * 100) if total_events_processed > 0 else 0
                    logger.info(f"Progress: {completed}/{len(sites)} sites ({100*completed/len(sites):.1f}%) - "
                               f"{total_events_above_threshold:,} significant / {total_events_processed:,} processed ({overall_filter_rate:.2f}%)")
                    
            except Exception as e:
                logger.error(f"Error processing a site: {e}")
    
    # STEP 9: Processing Complete
    logger.info(f"\n===== GROUND MOTION PROCESSING COMPLETE =====")
    logger.info(f"Sites: {completed}, Events processed: {total_events_processed:,}, "
               f"Significant: {total_events_above_threshold:,}, Distant (skipped): {total_events_too_distant:,}")
    
    if total_events_processed > 0:
        filter_pct = ((total_events_processed - total_events_above_threshold) / total_events_processed) * 100
        logger.info(f"Filtering efficiency: {filter_pct:.1f}% filtered out")
    
    avg_events_per_site = total_events_above_threshold / completed if completed > 0 else 0
    if avg_events_per_site > 5000:
        logger.warning(f"Many events per site ({avg_events_per_site:.0f}). Consider raising min_ground_motion.")
    elif avg_events_per_site < 10:
        logger.warning(f"Very few events per site ({avg_events_per_site:.0f}). Consider lowering min_ground_motion.")
    else:
        logger.info(f"Average significant events per site: {avg_events_per_site:.1f}")
    
    # =========================================================================
    # STEP 10: Build Hazard Curves
    # =========================================================================
    logger.info("\n===== BUILDING HAZARD CURVES =====")
    
    # Generate output filenames — stamped with IMT
    base_name = os.path.splitext(os.path.basename(window_file))[0]
    imt_label = site_config.get('gmpe', {}).get('imt', 'PGA')
    imt_str = imt_label.replace('(', '').replace(')', '').replace('.', 'p')
    # → "PGA", "SA0p2", "SA1p0"
    main_output_file = os.path.join(output_dir, f"hazard_results_{base_name}_{imt_str}.txt")
    summary_csv = os.path.join(output_dir, f"summary_{base_name}_{imt_str}.csv")
    
    # Get synduration from config
    synduration = config.get('synduration')
    if synduration is None:
        synduration = config.get('simulation', {}).get('synduration', 50000)
    
    # Get output settings
    output_settings = config.get('output_settings', {})
    if not output_settings:
        output_settings = {
            "full_output": False,
            "min_ground_motion": site_config['min_ground_motion'],
            "probability_type": "annual",
            "probabilities": [(50, 0.02), (50, 0.1)]
        }
    
    # Initialize main output file with header
    try:
        with safe_open_file(main_output_file, 'w') as f:
            f.write(f"RSQSim Ground Motion Hazard Analysis Results\n")
            f.write(f"=" * 80 + "\n")
            f.write(f"Synthetic catalog window: {os.path.basename(window_file)}\n")
            f.write(f"Ground motion model: {default_model}\n")
            gmpe_cfg = config.get('gmpe', {})
            if gmpe_cfg.get('use_ensemble', False):
                models = gmpe_cfg.get('models', [])
                weights = gmpe_cfg.get('ensemble_weights', {})
                f.write(f"Ensemble models: {', '.join(models)}\n")
                f.write(f"Model weights: ")
                for model in sorted(models):
                    f.write(f"{model}={weights.get(model, 0.0):.3f} ")
                f.write("\n")
            f.write(f"Total sites analyzed: {len(all_site_results)}\n")
            f.write(f"Minimum ground motion threshold: {site_config['min_ground_motion']}g\n")
            f.write(f"Maximum distance: {site_config['max_distance_km']}km\n")
            f.write(f"Total significant events across all sites: {total_events_above_threshold:,}\n")
            f.write(f"Random seed: {config.get('seed', config.get('simulation', {}).get('seed', 42))}\n")
            f.write(f"Synthetic duration: {synduration} years\n")
            f.write(f"=" * 80 + "\n\n")
        
        logger.info(f"Initialized main output file: {main_output_file}")
    except Exception as e:
        logger.error(f"Error creating main output file: {e}")
        return None, None, "Unknown"
    
    # Process each site for hazard analysis
    successful_sites = 0
    summary_data = []
    all_results = {}
    
    for i, site_result in enumerate(all_site_results):
        site_lat = site_result['site_lat']
        site_lon = site_result['site_lon']
        synthetic_events = site_result['synthetic_events']
        
        logger.info(f"Building hazard curve for site {i+1}/{len(all_site_results)}: "
                   f"({site_lat:.4f}, {site_lon:.4f})")
        
        if synthetic_events:
            try:
                # Calculate hazard values
                hazard_values = calculate_hazard_values(
                    synthetic_events=synthetic_events,
                    site_lat=site_lat,
                    site_lon=site_lon,
                    synduration=synduration,
                    output_settings=output_settings,
                    config=config
                )
                
                # Save results
                output_site_results(
                    site_lat=site_lat,
                    site_lon=site_lon,
                    synthetic_events=synthetic_events,
                    hazard_values=hazard_values,
                    output_settings=output_settings,
                    output_file=main_output_file,
                    config=config,
                    mode='a'
                )
                
                # Store results for visualization
                all_results[(site_lat, site_lon)] = {
                    'hazard_values': hazard_values,
                    'synthetic_events': synthetic_events
                }
                
                # Collect summary data
                summary_record = {
                    'site_lat': site_lat,
                    'site_lon': site_lon,
                    'num_significant_events': len(synthetic_events),
                }
                
                # Add ground motion statistics
                if synthetic_events:
                    gm_values = [10**event.log10_a for event in synthetic_events]
                    gm_array = np.array(gm_values)
                    
                    summary_record['ground_motion_min_g'] = np.percentile(gm_array, 5)
                    summary_record['ground_motion_median_g'] = np.percentile(gm_array, 50)
                    summary_record['ground_motion_95th_g'] = np.percentile(gm_array, 95)
                    summary_record['ground_motion_99th_g'] = np.percentile(gm_array, 99)
                    
                    abs_max = np.max(gm_array)
                    if abs_max <= 5.0:
                        summary_record['ground_motion_max_g'] = abs_max
                    else:
                        summary_record['ground_motion_max_g'] = summary_record['ground_motion_99th_g']
                        summary_record['max_value_capped'] = True
                        summary_record['actual_max_g'] = abs_max
                else:
                    summary_record['ground_motion_min_g'] = 0
                    summary_record['ground_motion_median_g'] = 0
                    summary_record['ground_motion_95th_g'] = 0
                    summary_record['ground_motion_99th_g'] = 0
                    summary_record['ground_motion_max_g'] = 0
                
                # Add hazard curve summary
                if hazard_values.get('ground_motions'):
                    summary_record['hazard_curve_points'] = len(hazard_values['ground_motions'])
                    hc_gm = hazard_values['ground_motions']
                    reasonable_hc_max = min(max(hc_gm), 2.0)
                    summary_record['hazard_curve_max_gm'] = reasonable_hc_max
                
                # Add probability values
                if hazard_values.get('probabilities'):
                    for prob_type, value in hazard_values['probabilities'].items():
                        if 'non_exceed_50yr_0.98' in prob_type:
                            summary_record['probs_2pct_50yr_g'] = value
                        elif 'non_exceed_50yr_0.95' in prob_type:
                            summary_record['probs_5pct_50yr_g'] = value
                        elif 'non_exceed_50yr_0.90' in prob_type:
                            summary_record['probs_10pct_50yr_g'] = value
                        summary_record[f'hazard_{prob_type}'] = value
                
                # Add quality flags
                if synthetic_events:
                    if summary_record.get('ground_motion_95th_g', 0) > 3.0:
                        summary_record['high_values_flag'] = True
                    if len(synthetic_events) < 10:
                        summary_record['low_data_flag'] = True
                    if len(gm_values) > 1:
                        summary_record['ground_motion_cov'] = np.std(gm_values) / np.mean(gm_values)
                
                summary_data.append(summary_record)
                successful_sites += 1
                
            except Exception as e:
                logger.error(f"Error processing hazard curves for site ({site_lat}, {site_lon}): {e}")
        else:
            logger.warning(f"No significant events for site ({site_lat}, {site_lon}) - skipping hazard analysis")
    
    # =========================================================================
    # STEP 11: Save Summary CSV
    # =========================================================================
    try:
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            
            # Define preferred column order
            preferred_columns = [
                'site_lat', 'site_lon', 'num_significant_events',
                'probs_2pct_50yr_g', 'probs_5pct_50yr_g', 'probs_10pct_50yr_g',
                'ground_motion_median_g', 'ground_motion_95th_g', 'ground_motion_99th_g',
                'ground_motion_max_g', 'ground_motion_min_g',
                'hazard_curve_points', 'hazard_curve_max_gm',
                'ground_motion_cov', 'high_values_flag', 'low_data_flag',
                'max_value_capped', 'actual_max_g'
            ]
            
            available_columns = [col for col in preferred_columns if col in summary_df.columns]
            extra_columns = [col for col in summary_df.columns if col not in preferred_columns]
            final_columns = available_columns + extra_columns
            
            summary_df = summary_df[final_columns]
            summary_df.to_csv(summary_csv, index=False, float_format='%.6f')
            
            logger.info(f"Saved summary data for {len(summary_data)} sites to {summary_csv}")
        else:
            logger.warning("No summary data to save")
            summary_csv = None
    except Exception as e:
        logger.error(f"Error saving summary data: {e}")
        summary_csv = None
    
    # =========================================================================
    # STEP 12: Generate Visualizations
    # =========================================================================
    if all_results:
        logger.info(f"\n===== GENERATING VISUALIZATIONS =====")
        
        try:
            viz_config = config.copy() if config else {}
            viz_config['output_file'] = main_output_file

            # Generate hazard curves
            if viz_config.get('output_settings', {}).get('plot_hazard_curves', True):
                logger.info("Generating hazard curves...")
                try:
                    plot_hazard_curves(all_results, viz_output_dir, viz_config)
                    logger.info(f"✅ Hazard curves saved to {viz_output_dir}/plots/")
                except Exception as e:
                    logger.warning(f"Error generating hazard curves: {e}")

            # Generate hazard map
            if len(all_results) > 1:
                logger.info("Generating hazard map...")
                try:
                    map_file = create_hazard_map(all_results, viz_config)
                    if map_file:
                        logger.info(f"✅ Hazard map saved to {map_file}")
                except Exception as e:
                    logger.warning(f"Error generating hazard map: {e}")

            # Export GIS data
            if viz_config.get('output_settings', {}).get('export_gis_csv', True):
                logger.info("Generating GIS CSV...")
                try:
                    gis_dir = os.path.join(viz_output_dir, "gis")
                    os.makedirs(gis_dir, exist_ok=True)
                    csv_file = export_hazard_for_gis(all_results, viz_config, gis_dir)
                    if csv_file:
                        logger.info(f"✅ GIS CSV saved to {csv_file}")
                except Exception as e:
                    logger.warning(f"Error generating GIS CSV: {e}")

            logger.info(f"✅ All visualizations saved to: {viz_output_dir}")

        except Exception as e:
            logger.warning(f"Error in visualization generation: {e}")
    
    # =========================================================================
    # STEP 13: Extract Time Range and Save Metadata
    # =========================================================================
    window_time_range = get_window_time_range_from_results(all_site_results)
    logger.info(f"📅 Window time range: {window_time_range}")
    
    try:
        metadata_file = os.path.join(output_dir, f"window_metadata_{base_name}_{imt_str}.txt")
        with open(metadata_file, 'w') as f:
            f.write(f"Window file: {os.path.basename(window_file)}\n")
            f.write(f"Time range: {window_time_range}\n")
            f.write(f"Sites processed: {successful_sites}\n")
            f.write(f"Total significant events: {total_events_above_threshold}\n")
        logger.info(f"📝 Saved window metadata: {metadata_file}")
    except Exception as e:
        logger.warning(f"⚠️  Could not save window metadata: {e}")
    
    # =========================================================================
    # STEP 14: Final Summary
    # =========================================================================
    logger.info(f"\n===== HAZARD ANALYSIS COMPLETE =====")
    logger.info(f"Successfully processed: {successful_sites} sites")
    logger.info(f"Failed: {len(all_site_results) - successful_sites} sites")
    logger.info(f"Main results saved to: {main_output_file}")
    if summary_csv:
        logger.info(f"Summary data saved to: {summary_csv}")
    
    return main_output_file, summary_csv, window_time_range

def switch_to_random_mode(config: dict):
    """
    Switch a configuration from sequential to random mode
    Updates all relevant paths
    Args:
        config: Configuration dictionary
    Returns:
        Updated configuration with random paths
    """
    if 'paths' in config:
        for key in config['paths']:
            if 'sequential' in str(config['paths'][key]):
                config['paths'][key] = config['paths'][key].replace('sequential', 'random')
    
    return config    
    

def run_regional_batch_simulation(
    region_name: str,
    windows_dir: str,
    output_dir: str,
    config: Dict,
    window_pattern: str = "*.csv"
) -> None:
    """
    Run batch simulation for all windows in a region - COMPATIBLE with your existing configs and scripts
    """

    # Record start time for performance tracking
    start_time = time.time()

    # FIXED: Initialize memory management with proper error handling
    try:
        memory_manager = MemoryManager(
            max_memory_gb=config.get('resource_limits', {}).get('max_memory_gb', 16),
            warning_threshold=0.8
        )
        
        batch_processor = BatchProcessor(
            batch_size=config.get('resource_limits', {}).get('batch_size', 50),
            max_events_per_site=config.get('max_events_per_site', 10000)
        )
        
        # Connect memory manager to batch processor
        batch_processor.set_memory_manager(memory_manager)
        
        logger.info("✅ Memory management initialized successfully")
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize memory management: {e}")
        logger.info("🔄 Continuing without advanced memory management")
        memory_manager = None
        batch_processor = None

    # Resource monitoring
    import psutil
    import shutil
    
    process = psutil.Process()
    start_memory_mb = process.memory_info().rss / 1024 / 1024
    available_gb = psutil.virtual_memory().available / (1024**3)
    config_memory_gb = config.get('resource_limits', {}).get('max_memory_gb', 16)
    
    logger.info(f"System: {available_gb:.1f}GB available, {psutil.cpu_count()} CPUs, "
               f"process at {start_memory_mb:.0f}MB")
    
    if config_memory_gb > available_gb * 0.8:
        logger.warning(f"Config requests {config_memory_gb}GB but only {available_gb:.1f}GB available")
    
    # Create batch processor
    batch_processor = BatchProcessor(
        batch_size=config.get('batch_size', 50),
        max_events_per_site=config.get('max_events_per_site', 10000)
    )
    
    # Setup logging for this region
    setup_region_logging(region_name)
    
    # Simple mode detection from paths
    detected_mode = "sequential"  # default
    if "random" in windows_dir.lower() or "random" in output_dir.lower():
        detected_mode = "random"
    elif "sequential" in windows_dir.lower() or "sequential" in output_dir.lower():
        detected_mode = "sequential"
    
    logger.info(f"Starting RSQSim batch simulation for region: {region_name}")
    logger.info(f"Mode: {detected_mode}")
    logger.info(f"Windows directory: {windows_dir}")
    logger.info(f"Output directory: {output_dir}")
    
    # Verify directories exist
    if not os.path.exists(windows_dir):
        logger.error(f"❌ Windows directory does not exist: {windows_dir}")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"✅ Output directory ready: {output_dir}")
    
    # Load regional bounds if metadata file exists
    metadata_file = os.path.join(windows_dir, f"{region_name}_windows_metadata.csv")
    regional_bounds = None
    
    if os.path.exists(metadata_file):
        try:
            regional_bounds = load_regional_bounds(metadata_file)
            logger.info(f"Using regional bounds for site generation")
        except Exception as e:
            logger.warning(f"Could not load regional bounds, using config defaults: {e}")

    window_files = []

    # FIRST: Try the user-specified pattern
    if window_pattern != "*.csv":  # User provided a specific pattern
        logger.info(f"Using user-specified pattern: {window_pattern}")
        search_path = os.path.join(windows_dir, window_pattern)
        window_files = sorted(glob.glob(search_path))
        
        if window_files:
            logger.info(f"✅ Found {len(window_files)} files with user pattern: {window_pattern}")
        else:
            logger.error(f"❌ No files found with user pattern: {window_pattern}")
            logger.info("Available files in directory:")
            all_files = [f for f in os.listdir(windows_dir) if f.endswith('.csv')]
            for file in all_files[:10]:  # Show first 10
                logger.info(f"  - {file}")
            if len(all_files) > 10:
                logger.info(f"  ... and {len(all_files) - 10} more files")
            
            # STRICT MODE: Don't fall back, just exit
            logger.error("❌ TERMINATING: User-specified pattern not found and no fallback allowed")
            logger.info(f"💡 Tip: You requested mode '{detected_mode}' - ensure files are in the correct directory")
            return

    # FALLBACK: If no user pattern specified, try automatic detection
    if not window_files:
        logger.info("No user pattern specified, trying automatic pattern detection...")
        search_patterns = [
            f"{region_name}*{detected_mode}*.csv",  # Full_california_single*sequential*.csv
            f"{region_name}*.csv",                  # Full_california_single*.csv  
            f"*{detected_mode}*.csv",               # *sequential*.csv
            "*.csv"                                 # fallback to all CSV files
        ]
        
        for pattern in search_patterns:
            search_path = os.path.join(windows_dir, pattern)
            found_files = sorted(glob.glob(search_path))
            if found_files:
                logger.info(f"✅ Found {len(found_files)} files with automatic pattern: {pattern}")
                window_files = found_files
                break

    if not window_files:
        logger.error(f"❌ No window files found in {windows_dir}")
        logger.info("Available files:")
        try:
            for file in os.listdir(windows_dir):
                if file.endswith('.csv'):
                    logger.info(f"  - {file}")
        except Exception as e:
            logger.error(f"Cannot list directory: {e}")
        return

    logger.info(f"Found {len(window_files)} window files to process")
    for i, file in enumerate(window_files[:5]):  # Show first 5
        logger.info(f"  {i+1}. {os.path.basename(file)}")
    if len(window_files) > 5:
        logger.info(f"  ... and {len(window_files) - 5} more files")
    
    # Create region-specific output directory
    mode_output_dir = output_dir

    os.makedirs(mode_output_dir, exist_ok=True)

    # Process each window
    successful_windows = 0
    failed_windows = 0
    
    # Store results from all windows for regional visualization
    all_windows_results = {}
    
    for i, window_file in enumerate(window_files):
        logger.info(f"\n" + "="*80)
        logger.info(f"Processing window {i+1}/{len(window_files)}: {os.path.basename(window_file)}")
        logger.info(f"="*80)

        # ===== ADD MEMORY CHECK BEFORE EACH WINDOW =====
        # Monitor memory between windows
        if i > 0:
            current_memory_mb = process.memory_info().rss / 1024 / 1024
            if current_memory_mb > config_memory_gb * 1024 * 0.8:
                logger.warning(f"High memory: {current_memory_mb:.0f}MB")
                import gc
                gc.collect()
        try:
            result = simulate_ground_motion_for_window(
                window_file=window_file,
                site_config=config['site'],
                gmpe_config_path=config.get('paths', {}).get('gmpe_config', None),
                output_dir=mode_output_dir,
                regional_bounds=regional_bounds,
                config=config
            )

            # FIXED: Handle both 2-tuple and 3-tuple returns
            if isinstance(result, tuple) and len(result) == 3:
                main_output, summary_output, window_time_range = result
            elif isinstance(result, tuple) and len(result) == 2:
                main_output, summary_output = result
                window_time_range = "Unknown time range"
            else:
                main_output = result
                summary_output = None
                window_time_range = "Unknown time range"
            
            if main_output:
                successful_windows += 1
                
                # Store window results with time range for multi-window analysis
                window_name = os.path.splitext(os.path.basename(window_file))[0]
                all_windows_results[window_name] = {
                    'main_output': main_output,
                    'summary_output': summary_output,
                    'time_range': window_time_range,  # NEW: Store actual time range
                    'window_file': window_file
                }
                
                logger.info(f"✅ Successfully processed window: {os.path.basename(window_file)}")
                logger.info(f"   Results: {main_output}")
                logger.info(f"   Time range: {window_time_range}")  # NEW: Log time range
                if summary_output:
                    logger.info(f"   Summary: {summary_output}")
            else:
                failed_windows += 1
                logger.warning(f"❌ Failed to process window: {os.path.basename(window_file)}")
                
        except MemoryError as e:
            failed_windows += 1
            logger.error(f"💾 Memory error processing {os.path.basename(window_file)}: {e}")
            # Try to free memory
            import gc
            gc.collect()
            logger.info("🧹 Attempted memory cleanup")
            
        except FileNotFoundError as e:
            failed_windows += 1
            logger.error(f"📁 File not found processing {os.path.basename(window_file)}: {e}")
            
        except ValueError as e:
            failed_windows += 1
            logger.error(f"📊 Data error processing {os.path.basename(window_file)}: {e}")
            
        except Exception as e:
            failed_windows += 1
            logger.error(f"❌ Unexpected error processing {os.path.basename(window_file)}: {e}")
            logger.debug(f"Error details: {type(e).__name__}")
            
            # Log the error but continue with other windows
            logger.info(f"⏭️  Continuing with remaining windows...")
            continue

    # Multi-window analysis check
    if window_pattern != "*.csv" and "*window_*" in window_pattern:
        logger.info(f"Individual window job - run multi-window analysis separately after all jobs complete")
    elif successful_windows > 1:
        logger.info(f"Multiple windows processed. Run multi-window analysis separately with run_multiwindow.py")
        
    # ========== NEW: GENERATE REGIONAL SUMMARY VISUALIZATIONS ==========
    if successful_windows > 0:
        logger.info(f"\n===== GENERATING REGIONAL SUMMARY =====")
        
        try:
            # Create regional summary directory
            regional_summary_dir = os.path.join(mode_output_dir, "regional_summary")
            os.makedirs(regional_summary_dir, exist_ok=True)
            
            # Generate regional summary report
            generate_regional_summary_report(
                region_name=region_name,
                mode=detected_mode,  
                windows_results=all_windows_results,
                output_dir=regional_summary_dir,
                config=config
            )

            # If multiple windows, generate comparison visualizations
            
            logger.info(f"✅ Regional summary saved to: {regional_summary_dir}")
            
        except Exception as e:
            logger.warning(f"Error generating regional summary: {e}")
    
    # Final summary
    logger.info(f"\n{'='*80}")
    logger.info(f"BATCH COMPLETE: {region_name.upper()} - {successful_windows} succeeded, {failed_windows} failed "
               f"({(successful_windows/(successful_windows+failed_windows))*100:.0f}%)")
    logger.info(f"Results: {mode_output_dir}")
    logger.info(f"{'='*80}")

    # Final memory summary
    try:
        if memory_manager:
            memory_manager.log_memory_summary()
        else:
            logger.info(f"Runtime: {(time.time() - start_time)/60:.1f} minutes")
    except Exception as e:
        logger.warning(f"Could not generate memory summary: {e}")

def generate_regional_summary_report(region_name: str, mode: str, windows_results: Dict, output_dir: str, config: Dict):
    """
    Generate a comprehensive regional summary report combining all windows
    """
    import csv
    from datetime import datetime

    logger.info("Generating regional summary report...")
    summary_file = os.path.join(output_dir, f"{region_name}_{mode}_regional_summary.txt")
    
    try:
        with open(summary_file, 'w') as f:
            f.write(f"RSQSim Regional Ground Motion Hazard Summary\n")
            f.write(f"=" * 80 + "\n")
            f.write(f"Region: {region_name}\n")
            f.write(f"Mode: {mode}\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            # ✅ FIX: Check for ensemble mode
            gmpe_cfg = config.get('gmpe', {})
            if gmpe_cfg.get('use_ensemble', False):
                models = gmpe_cfg.get('models', [])
                model_str = '+'.join(sorted(models))
                f.write(f"Ground Motion Model: Ensemble({model_str})\n")
            else:
                f.write(f"Ground Motion Model: {config.get('default_model', 'Unknown')}\n")
            f.write(f"Total Windows Processed: {len(windows_results)}\n")
            f.write(f"=" * 80 + "\n\n")
            
            # Process each window summary
            total_sites = 0
            total_events = 0
            
            for window_name, results in windows_results.items():
                f.write(f"Window: {window_name}\n")
                f.write(f"  Main Results: {results['main_output']}\n")
                if results['summary_output']:
                    f.write(f"  Summary CSV: {results['summary_output']}\n")
                    
                    # Try to read summary statistics
                    try:
                        summary_df = pd.read_csv(results['summary_output'])
                        sites_in_window = len(summary_df)
                        events_in_window = summary_df['num_significant_events'].sum()
                        
                        f.write(f"  Sites Analyzed: {sites_in_window}\n")
                        f.write(f"  Significant Events: {events_in_window:,}\n")
                        f.write(f"  Max Ground Motion: {summary_df['ground_motion_max_g'].max():.3f}g\n")
                        
                        total_sites += sites_in_window
                        total_events += events_in_window
                        
                    except Exception as e:
                        f.write(f"  Error reading summary: {e}\n")
                
                f.write("\n")
            
            # Regional totals
            f.write(f"REGIONAL TOTALS:\n")
            f.write(f"  Total Sites: {total_sites:,}\n")
            f.write(f"  Total Significant Events: {total_events:,}\n")
            f.write(f"  Average Events per Site: {total_events/total_sites:.1f}\n" if total_sites > 0 else "  Average Events per Site: N/A\n")
            
        logger.info(f"✅ Regional summary report saved to: {summary_file}")
        
    except Exception as e:
        logger.error(f"Error generating regional summary report: {e}")


if __name__ == "__main__":
    # Example usage when run directly - COMPATIBLE with your existing workflow
    if len(sys.argv) == 1:
        # Default example
        from configs.los_angeles_config import load_config
        
        config = load_config()
        run_regional_batch_simulation(
            region_name="los_angeles",
            windows_dir="data/Catalog_4983/windows/los_angeles/sequential",
            output_dir="data/output",
            config=config
        )
    else:
        # Command-line usage
        import argparse
        
        parser = argparse.ArgumentParser(description="Run RSQSim batch simulation for a region")
        parser.add_argument("--region", type=str, required=True, help="Region name (e.g., los_angeles)")
        parser.add_argument("--windows_dir", type=str, required=True, help="Directory containing window CSV files")
        parser.add_argument("--output_dir", type=str, required=True, help="Directory to save outputs")
        parser.add_argument("--config_file", type=str, required=True, help="Path to configuration file (YAML or JSON)")
        parser.add_argument("--window_pattern", type=str, default="*.csv", help="Pattern to match window files (default: *.csv)")
        
        args = parser.parse_args()
        
        # Load config
        try:
            config = load_config(args.config_file)
            logger.info(f"✅ Loaded configuration from {args.config_file}")
        except Exception as e:
            logger.error(f"❌ Failed to load configuration: {e}")
            sys.exit(1)
        
        run_regional_batch_simulation(
            region_name=args.region,
            windows_dir=args.windows_dir,
            output_dir=args.output_dir,
            config=config,
            window_pattern=args.window_pattern
        )