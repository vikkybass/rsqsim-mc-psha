"""
Shared IM label utilities for RSQSim PSHA plotting scripts.
Import with:  from im_utils import resolve_im_labels

resolve_im_labels(token) → (im_short, im_full)
  im_short — compact label used in panel titles / axis labels   e.g. 'SA(0.2)'
  im_full  — full descriptive label used in suptitles / colorbars
             e.g. 'Spectral Acceleration SA(0.2s)'
"""

# Keys are lowercase tokens that may appear in filenames or --im args.
# Values are (short_label, full_label).
_IM_DISPLAY = {
    'pga':   ('PGA',     'Peak Ground Acceleration (PGA)'),
    'pgv':   ('PGV',     'Peak Ground Velocity (PGV)'),
    'sa0p1': ('SA(0.1)', 'Spectral Acceleration SA(0.1s)'),
    'sa0p2': ('SA(0.2)', 'Spectral Acceleration SA(0.2s)'),
    'sa02':  ('SA(0.2)', 'Spectral Acceleration SA(0.2s)'),
    'sa0p3': ('SA(0.3)', 'Spectral Acceleration SA(0.3s)'),
    'sa0p5': ('SA(0.5)', 'Spectral Acceleration SA(0.5s)'),
    'sa0p75':('SA(0.75)','Spectral Acceleration SA(0.75s)'),
    'sa1p0': ('SA(1.0)', 'Spectral Acceleration SA(1.0s)'),
    'sa10':  ('SA(1.0)', 'Spectral Acceleration SA(1.0s)'),
    'sa1p5': ('SA(1.5)', 'Spectral Acceleration SA(1.5s)'),
    'sa2p0': ('SA(2.0)', 'Spectral Acceleration SA(2.0s)'),
    'sa3p0': ('SA(3.0)', 'Spectral Acceleration SA(3.0s)'),
    'sa4p0': ('SA(4.0)', 'Spectral Acceleration SA(4.0s)'),
    'sa5p0': ('SA(5.0)', 'Spectral Acceleration SA(5.0s)'),
}


def resolve_im_labels(token: str):
    """
    Resolve an IM token (from --im arg or filename) to (im_short, im_full).

    Matching is case-insensitive. The token can be:
      - A filename stem:  'arcgis_data_sequential_SA0P2'
      - A short label:    'SA(0.2)' or 'sa0p2' or 'PGA'
      - A full label:     'Spectral Acceleration SA(0.2s)'

    Falls back to (token, token) with a warning if unrecognised, so the
    scripts always produce *something* rather than crashing.
    """
    if not token:
        return ('SA', 'Spectral Acceleration')

    key = token.lower().replace('(', '').replace(')', '').replace('.', 'p').replace(' ', '_')

    # Direct lookup
    if key in _IM_DISPLAY:
        return _IM_DISPLAY[key]

    # Substring scan — handles full filename stems like 'arcgis_data_sequential_sa0p2'
    for k, v in _IM_DISPLAY.items():
        if k in key:
            return v

    # Last resort: return token as-is for both short and full
    import logging
    logging.getLogger(__name__).warning(
        f"Unrecognised IM token '{token}'. "
        f"Using it verbatim. Known tokens: {list(_IM_DISPLAY.keys())}"
    )
    return (token, token)