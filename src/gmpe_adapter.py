"""
GMPE Adapter
============

FIXES APPLIED:
1. ✅ Proper distance calculations (R_rup vs R_jb) using rupture_geometry
2. ✅ Correct width calculation (down-dip width from dip angle)
3. ✅ Integration with RSQSimEvent dataclass
4. ✅ PyGMM-compatible parameter passing

Author: Victor Olawoyin
Date: January 2026
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

# FIXED: Correct import path
from src.gmpe_calculator import GMPECalculator, calculate_ground_motion
from src.rupture_geometry import EventRupture, RSQSimGeometryReader

logger = logging.getLogger(__name__)


@dataclass
class RSQSimEvent:
    """
    Data class for RSQSim events with new catalog format
    
    ENHANCED: Added methods for proper width and depth calculations
    """
    event_id: int
    time: float  # seconds
    magnitude: float
    moment: float  # N-m
    area: float  # m^2
    num_elements: int
    avg_slip: float  # m
    slip_rate: float  # m/yr
    hypo_lat: float
    hypo_lon: float
    hypo_depth: float  # km
    cent_lat: float
    cent_lon: float
    cent_depth: float  # km
    upper_depth: float  # km
    lower_depth: float  # km
    # 2026-11-04: per-event NGA-West2 mechanism ('strike-slip'/'reverse'/'normal') from the
    # moment-weighted rake of the slipped patches (window CSV column 'GMM Mechanism').
    # None -> the adapter's config default, so old window CSVs still run unchanged.
    gmm_mechanism: Optional[str] = None
    mean_rake: Optional[float] = None
    
    @classmethod
    def from_csv_row(cls, row: pd.Series) -> 'RSQSimEvent':
        """Create RSQSimEvent from pandas Series (CSV row)"""
        return cls(
            event_id=int(row['Event ID']),
            time=float(row['Occurrence Time (s)']),
            magnitude=float(row['Magnitude']),
            moment=float(row['Moment (N-m)']),
            area=float(row['Area (m^2)']),
            num_elements=int(row['Number of Participating Elements']),
            avg_slip=float(row['Average Slip (m)']),
            slip_rate=float(row['Average Element Slip Rate (m/yr)']),
            hypo_lat=float(row['Hypocenter Latitude']),
            hypo_lon=float(row['Hypocenter Longitude']),
            hypo_depth=float(row['Hypocenter Depth (km)']),
            cent_lat=float(row['Centroid Latitude']),
            cent_lon=float(row['Centroid Longitude']),
            cent_depth=float(row['Centroid Depth (km)']),
            upper_depth=float(row['Upper Depth (km)']),
            lower_depth=float(row['Lower Depth (km)']),
            gmm_mechanism=(str(row['GMM Mechanism'])
                           if 'GMM Mechanism' in row.index and pd.notna(row['GMM Mechanism']) else None),
            mean_rake=(float(row['Mean Rake (deg)'])
                       if 'Mean Rake (deg)' in row.index and pd.notna(row['Mean Rake (deg)']) else None),
        )
    
    def get_vertical_extent(self) -> float:
        """
        Get vertical extent of rupture
        
        Returns:
            Vertical extent in km
        """
        return self.lower_depth - self.upper_depth
    
    def get_rupture_width(self, dip: float = 90.0) -> float:
        """
        Calculate down-dip rupture width
        
        FIX #7: Properly accounts for dip angle
        
        Args:
            dip: Fault dip angle in degrees (90 = vertical)
            
        Returns:
            Down-dip width in km
        """
        vertical_extent = self.get_vertical_extent()
        
        # For vertical faults, width = vertical extent
        if abs(dip - 90.0) < 0.1:
            return vertical_extent
        
        # For dipping faults: width = vertical_extent / sin(dip)
        dip_rad = np.radians(dip)
        width = vertical_extent / np.sin(dip_rad)
        
        return width
    
    def estimate_dip_from_geometry(self) -> float:
        """
        Estimate dip from area and vertical extent
        
        Uses: Area = length × width
              width = vertical_extent / sin(dip)
        
        Returns:
            Estimated dip angle in degrees (defaults to 90 if can't estimate)
        """
        vertical_extent_m = self.get_vertical_extent() * 1000.0  # Convert to meters
        
        if self.area > 0 and vertical_extent_m > 0:
            # Estimate width from area assuming square-ish rupture
            length_m = np.sqrt(self.area)
            width_m = self.area / length_m
            
            # Calculate dip: sin(dip) = vertical_extent / width
            sin_dip = vertical_extent_m / width_m
            
            # Clamp to valid range
            sin_dip = np.clip(sin_dip, 0.0, 1.0)
            dip = np.degrees(np.arcsin(sin_dip))
            
            # Sanity check: dip should be reasonable (30-90 degrees)
            if 30.0 <= dip <= 90.0:
                return dip
        
        # Default to vertical if can't estimate
        return 90.0
    
    def get_ztor(self) -> float:
        """Get depth to top of rupture (km)"""
        return self.upper_depth
    
    def get_depth_hyp(self) -> float:
        """Get hypocenter depth (km)"""
        return self.hypo_depth

def _compute_dist_x_from_rupture(
    site_lat: float,
    site_lon: float,
    event_rupture,
) -> float:
    """
    Compute dist_x (rx) from EventRupture patch geometry.

    Algorithm:
      1. Convert site to UTM (same CRS as patch vertices)
      2. Find top-edge vertices (minimum z, within 500m tolerance)
      3. PCA on top-edge xy positions → along-strike unit vector
      4. Hanging wall normal = 90° clockwise rotation of strike vector
      5. dist_x = dot(site_vector, hw_normal) / 1000 [km]

    Sign convention (NGA-West2 / CY14 / ASK14):
      Positive (+) = hanging wall side
      Negative (-) = footwall side

    Returns:
        dist_x in km (0.0 if geometry unavailable)
    """
    if event_rupture is None or not event_rupture.triangles:
        return 0.0

    # Convert site to UTM (same coordinate system as patch vertices)
    site_x, site_y = event_rupture._cached_latlon_to_utm(site_lat, site_lon)

    # Collect all vertices: shape (N_total_verts, 3)
    all_verts = np.vstack([tri.vertices for tri in event_rupture.triangles])
    z_vals = all_verts[:, 2]   # depth in meters, positive = deeper

    # Top edge = vertices within 500m of minimum depth
    z_min = z_vals.min()
    top_mask = (z_vals - z_min) <= 500.0
    top_verts = all_verts[top_mask]

    if len(top_verts) < 2:
        return 0.0

    # PCA on top-edge horizontal positions to find along-strike direction
    top_xy = top_verts[:, :2]
    top_center = top_xy.mean(axis=0)
    centered = top_xy - top_center

    cov = np.cov(centered.T)
    if cov.ndim < 2:
        return 0.0

    eigvals, eigvecs = np.linalg.eigh(cov)
    strike_vec = eigvecs[:, np.argmax(eigvals)]   # unit vector along strike (x, y)

    # Hanging wall normal: 90° clockwise from strike vector
    # strike = (sx, sy) → clockwise 90° → (sy, -sx)
    hw_normal = np.array([strike_vec[1], -strike_vec[0]])

    # Signed distance from site to top-edge center, projected onto hw_normal
    site_vec = np.array([site_x - top_center[0], site_y - top_center[1]])
    dist_x_m = float(np.dot(site_vec, hw_normal))

    return dist_x_m / 1000.0   # Convert meters to km

class RSQSimGMPEAdapter:
    """
    Adapter class to use PyGMM GMPE calculator with RSQSim events
    
    FULLY FIXED:
    - Proper distance calculations using EventRupture
    - Correct width calculations accounting for dip
    - PyGMM-compatible parameter passing
    """
    
    def __init__(self,
                 geometry_reader: Optional[RSQSimGeometryReader] = None,
                 calculator: Optional[GMPECalculator] = None,
                 use_ensemble: bool = True,
                 vs30: float = 760.0,
                 mechanism: str = 'strike-slip'):
        """
        Initialize adapter
        
        Args:
            geometry_reader: RSQSim geometry reader for distance calculations
            models: List of GMPE models to use (default: all NGA-West2)
            use_ensemble: Use NSHM 2023 weighted ensemble
            vs30: Default site velocity
            mechanism: Default fault mechanism
            calculator: Optional custom GMPECalculator instance
        """
        
        # Use provided calculator or create default
        if calculator is not None:
            self.calculator = calculator  # ✅ Use custom
        else:
            self.calculator = GMPECalculator()  # Default
        
        self.geometry_reader = geometry_reader
        self.use_ensemble = use_ensemble
        self.default_vs30 = vs30
        self.default_mechanism = mechanism
        
        logger.debug(f"RSQSim-GMPE Adapter initialized (ensemble={use_ensemble}, vs30={vs30})")
    
    def calculate_ground_motion_from_event(self,
                                          event: RSQSimEvent,
                                          site_lat: float,
                                          site_lon: float,
                                          event_rupture: Optional[EventRupture] = None,
                                          vs30: Optional[float] = None,
                                          period: float = 0.01,
                                          mechanism: Optional[str] = None) -> Dict:
        """
        Calculate ground motion for an RSQSim event at a site
        
        FIX #5 & #7: Proper distance and width calculations
        
        Args:
            event: RSQSimEvent object
            site_lat: Site latitude
            site_lon: Site longitude  
            event_rupture: EventRupture object (for proper distances)
            vs30: Site velocity (uses default if None)
            period: Spectral period (0.01 for PGA)
            mechanism: Fault mechanism (uses default if None)
            
        Returns:
            Dictionary with ground motion results
        """
        if vs30 is None:
            vs30 = self.default_vs30
        
        if mechanism is None:
            mechanism = getattr(event, 'gmm_mechanism', None) or self.default_mechanism
        
        # ========================================================
        # FIX #5: Proper distance calculations
        # ========================================================
        if event_rupture is not None:
            # Use EventRupture for accurate R_rup and R_jb
            dist_rup, dist_jb, nearest_patch = event_rupture.distance_to_site_latlon(
                site_lat, site_lon
            )

            # ✅ FIX: Compute dist_x from patch geometry
            # Uses PCA on shallowest patch vertices to find fault strike,
            # then computes signed perpendicular site distance.
            # Critical for CY14/ASK14/CB14 hanging wall term (f_hw).
            # Effect: vertical faults (SAF, Hayward) → f_hw≈0 regardless.
            #         thrust faults (Puente Hills, Sierra Madre) → 35-120% PGA.
            dist_x = _compute_dist_x_from_rupture(
                site_lat=site_lat,
                site_lon=site_lon,
                event_rupture=event_rupture,
            )

            logger.debug(
                f"Event {event.event_id}: R_rup={dist_rup:.2f}km, "
                f"R_jb={dist_jb:.2f}km, dist_x={dist_x:.1f}km (from geometry)"
            )
            
        else:
            # Fallback: Use simple distance calculation
            # This is less accurate but still better than nothing
            logger.warning(
                f"Event {event.event_id}: No EventRupture provided, "
                f"using simplified distance calculation"
            )
            
            dist_rup = self._calculate_simple_distance(
                event.hypo_lat, event.hypo_lon, event.hypo_depth,
                site_lat, site_lon
            )
            
            # For vertical faults, R_jb ≈ R_rup
            # For dipping faults, this is an approximation
            dip = event.estimate_dip_from_geometry()
            if abs(dip - 90.0) < 5.0:
                dist_jb = dist_rup  # Nearly vertical
            else:
                # Rough approximation for dipping faults
                dist_jb = dist_rup * 0.9  # Typically smaller
            
            dist_x = 0.0  # Default
        
        # ========================================================
        # FIX #7: Proper width calculation
        # ========================================================
        dip = event.estimate_dip_from_geometry()
        width = event.get_rupture_width(dip=dip)
        depth_tor = event.get_ztor()
        depth_hyp = event.get_depth_hyp()
        
        logger.debug(
            f"Event {event.event_id}: M{event.magnitude:.2f}, "
            f"width={width:.2f}km, dip={dip:.1f}°, Ztor={depth_tor:.2f}km"
        )
        
        # Calculate ground motion
        if self.use_ensemble:
            result = self.calculator.calculate_weighted_ensemble(
                magnitude=event.magnitude,
                distance=dist_rup,
                vs30=vs30,
                mechanism=mechanism,
                period=period,
                width=width,
                depth_tor=depth_tor,
                depth_hyp=depth_hyp,
                dist_jb=dist_jb,
                dist_x=dist_x,
                dip=dip,
                include_individual=False
            )
            
            return {
                'log10_pga': result['median_log10'],
                'pga_g': result['median_g'],
                'ln_pga': result['median_ln'],
                'total_stddev': result['total_stddev_ln'],
                'aleatory_stddev': result['aleatory_stddev_ln'],
                'epistemic_stddev': result['epistemic_stddev_ln'],
                'event_id': event.event_id,
                'magnitude': event.magnitude,
                'distance_rup': dist_rup,
                'distance_jb': dist_jb,
                'width': width,
                'dip': dip,
                'vs30': vs30
            }
        else:
            # Use first model only
            result = self.calculator.calculate_single_model(
                model=self.calculator.models[0],
                magnitude=event.magnitude,
                distance=dist_rup,
                vs30=vs30,
                mechanism=mechanism,
                period=period,
                width=width,
                depth_tor=depth_tor,
                depth_hyp=depth_hyp,
                dist_jb=dist_jb,
                dist_x=dist_x,
                dip=dip
            )
            
            return {
                'log10_pga': result['median_log10'],
                'pga_g': result['median_g'],
                'ln_pga': result['median_ln'],
                'stddev': result['stddev_ln'],
                'event_id': event.event_id,
                'magnitude': event.magnitude,
                'distance_rup': dist_rup,
                'distance_jb': dist_jb,
                'width': width,
                'dip': dip,
                'vs30': vs30
            }
    
    def _calculate_simple_distance(self,
                                   event_lat: float,
                                   event_lon: float,
                                   event_depth: float,
                                   site_lat: float,
                                   site_lon: float) -> float:
        """
        Simple distance calculation (fallback when no geometry available)
        
        Uses great circle distance + depth correction
        
        Returns:
            Distance in km
        """
        # Haversine formula for surface distance
        lat1, lon1 = np.radians(event_lat), np.radians(event_lon)
        lat2, lon2 = np.radians(site_lat), np.radians(site_lon)
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        # Earth radius in km
        R = 6371.0
        horiz_dist = R * c
        
        # Add depth component (Pythagorean theorem)
        dist_3d = np.sqrt(horiz_dist**2 + event_depth**2)
        
        return dist_3d
    
    def process_catalog_for_site(self,
                                 catalog_file: str,
                                 site_lat: float,
                                 site_lon: float,
                                 max_distance: float = 300.0,
                                 min_magnitude: float = 5.0) -> List[Dict]:
        """
        Process entire RSQSim catalog for a single site
        
        Args:
            catalog_file: Path to RSQSim catalog CSV
            site_lat: Site latitude
            site_lon: Site longitude
            max_distance: Maximum distance to consider (km)
            min_magnitude: Minimum magnitude to consider
            
        Returns:
            List of ground motion results
        """
        logger.info(f"📖 Reading catalog: {catalog_file}")
        
        # Read catalog
        df = pd.read_csv(catalog_file)
        logger.info(f"   Total events in catalog: {len(df):,}")
        
        # Filter by magnitude
        df = df[df['Magnitude'] >= min_magnitude]
        logger.info(f"   Events with M≥{min_magnitude}: {len(df):,}")
        
        results = []
        events_processed = 0
        events_within_distance = 0
        
        for idx, row in df.iterrows():
            try:
                # Create event object
                event = RSQSimEvent.from_csv_row(row)
                
                # Quick distance check using hypocenter
                approx_dist = self._calculate_simple_distance(
                    event.hypo_lat, event.hypo_lon, event.hypo_depth,
                    site_lat, site_lon
                )
                
                if approx_dist > max_distance:
                    continue
                
                events_within_distance += 1
                
                # Calculate ground motion
                # NOTE: For best results, provide EventRupture object
                gm_result = self.calculate_ground_motion_from_event(
                    event=event,
                    site_lat=site_lat,
                    site_lon=site_lon,
                    event_rupture=None  # Will use simplified distances
                )
                
                results.append(gm_result)
                events_processed += 1
                
                if events_processed % 1000 == 0:
                    logger.info(f"   Processed {events_processed:,} events...")
                
            except Exception as e:
                logger.error(f"Error processing event {row.get('Event ID', 'unknown')}: {e}")
                continue
        
        logger.info(
            f"✅ Processed {events_processed:,} events "
            f"({events_within_distance:,} within {max_distance}km)"
        )
        
        return results


# ============================================================================
# Backward-compatible log_a functions
# ============================================================================

_global_calculator = None


def log_a(magnitude: float,
          distance: float,
          vs30: float = 760.0,
          model: str = 'CB14',
          period: float = 0.01,
          mechanism: str = 'strike-slip',
          **kwargs) -> float:
    """
    ENHANCED log_a() function - Drop-in replacement for legacy version
    
    NOTE: Uses single model, not ensemble. For ensemble, use log_a_ensemble()
    """
    global _global_calculator
    
    if _global_calculator is None:
        _global_calculator = GMPECalculator()
    
    result = _global_calculator.calculate_single_model(
        model=model,
        magnitude=magnitude,
        distance=distance,
        vs30=vs30,
        mechanism=mechanism,
        period=period,
        **kwargs
    )
    
    return result['median_log10']


def log_a_ensemble(magnitude: float,
                   distance: float,
                   vs30: float = 760.0,
                   period: float = 0.01,
                   mechanism: str = 'strike-slip',
                   **kwargs) -> float:
    """
    Calculate log10(PGA) using NSHM 2023 weighted ensemble
    
    RECOMMENDED for PSHA calculations
    """
    global _global_calculator
    
    if _global_calculator is None:
        _global_calculator = GMPECalculator()
    
    result = _global_calculator.calculate_weighted_ensemble(
        magnitude=magnitude,
        distance=distance,
        vs30=vs30,
        mechanism=mechanism,
        period=period,
        **kwargs
    )
    
    return result['median_log10']


if __name__ == '__main__':
    from dataclasses import dataclass

    @dataclass
    class FakeTri:
        vertices: np.ndarray
        patch_id: int = 0
        rake: float = 90.0
        slip_rate: float = 1e-3

    class FakeRupture:
        def __init__(self, triangles):
            self.triangles = triangles
        def _cached_latlon_to_utm(self, lat, lon):
            # Approximate conversion centered on 34°N, -118°W
            x = 390000 + (lon - (-118.0)) * 111320 * np.cos(np.radians(34.0))
            y = 3762000 + (lat - 34.0) * 111320
            return x, y

    # Build fake Puente Hills thrust patches
    # Strike 290° (NW), dip 25° toward NORTH → hanging wall = NORTH side
    cx, cy = 390000, 3762000
    s_rad = np.radians(290)
    along = np.array([np.sin(s_rad), np.cos(s_rad)]) * 1000   # 1km along strike
    d_horiz = np.array([np.cos(s_rad), -np.sin(s_rad)]) * 1000  # 1km down-dip horiz
    d_vert = 1000 * np.tan(np.radians(25))

    patches = []
    for i in range(-3, 4):
        for j in range(4):
            x0 = cx + i*along[0] + j*d_horiz[0]
            y0 = cy + i*along[1] + j*d_horiz[1]
            z0 = j * d_vert
            v1 = np.array([x0, y0, z0])
            v2 = np.array([x0+along[0], y0+along[1], z0])
            v3 = np.array([x0+d_horiz[0], y0+d_horiz[1], z0+d_vert])
            patches.append(FakeTri(np.array([v1, v2, v3]), patch_id=len(patches)))

    rup = FakeRupture(patches)

    print("=" * 65)
    print("VERIFICATION: Puente Hills thrust (strike=290°, dip=25°N)")
    print("Hanging wall = NORTH side of fault → expect positive dist_x")
    print("=" * 65)

    cases = [
        (34.3, -118.0, '+', 'North of fault → hanging wall'),
        (33.7, -118.0, '-', 'South of fault → footwall'),
        (34.0, -118.0, '0', 'On fault trace'),
        (34.2, -118.4, '+', 'NW, hanging wall side'),
        (33.8, -117.7, '-', 'SE, footwall side'),
    ]

    all_pass = True
    for lat, lon, exp, desc in cases:
        dx = _compute_dist_x_from_rupture(lat, lon, rup)
        ok = (dx > 2 and exp == '+') or (dx < -2 and exp == '-') or (abs(dx) < 15 and exp == '0')
        if not ok:
            all_pass = False
        print(f"  {'OK' if ok else 'FAIL'}  dist_x = {dx:+.1f} km  [{desc}]")

    print()
    print("=" * 65)
    if all_pass:
        print("ALL TESTS PASS — safe to apply to gmpe_adapter.py")
    else:
        print("FAILURES — review before applying")
    print("=" * 65)
    print()
    print("Files to modify:  gmpe_adapter.py  (2 changes only)")
    print("Files unchanged:  gmpe_calculator.py, scenario_builder.py,")
    print("                  gm_simulator_main.py, rupture_geometry.py,")
    print("                  unified_gmpe.py")