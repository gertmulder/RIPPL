"""
Test OpenTopography DEM download and DEM import for the Netherlands.

Downloads a DEM for a Netherlands AOI in one OpenTopography request, splits it into
1x1 degree tiles, then builds a DEM grid with ImportDem.create_dem.

Requires an OpenTopography API key in user_settings.json:
  accounts -> OpenTopography -> api_key
Request a key via MyOpenTopo on https://portal.opentopography.org/

Change dem_type to any supported OpenTopography product, e.g.:
  SRTM1, SRTM3, COP30, COP90, AW3D30, NASADEM, EU_DTM, ...
"""

import os
import logging
import numpy as np

from rippl.user_settings import UserSettings
from rippl.orbit_geometry.coordinate_system import CoordinateSystem
from rippl.external_dems.geoid import GeoidInterp
from rippl.external_dems.opentopography.opentopography_download import (
    OpenTopographyDownload, get_dem_info, OPENTOPO_DEM_TYPES)
from rippl.processing_steps.import_dem import ImportDem

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# Examples: 'SRTM3', 'SRTM1', 'COP30', 'AW3D30', 'NASADEM', 'COP90', 'EU_DTM'
dem_type = 'SRTM3'
if dem_type not in OPENTOPO_DEM_TYPES:
    raise ValueError('Unsupported dem_type. Choose from: {}'.format(
        ', '.join(sorted(OPENTOPO_DEM_TYPES.keys()))))

info = get_dem_info(dem_type)
arc_sec = float(info['arc_sec'])

# Rough bounding box covering the Netherlands (WGS84)
lat_min, lat_max = 50.7, 53.6
lon_min, lon_max = 3.3, 7.3

settings = UserSettings()
settings.load_settings()

api_key = settings.settings.get('accounts', {}).get('OpenTopography', {}).get('api_key')
if not api_key:
    raise ValueError(
        'No OpenTopography API key found. Add it to user_settings.json under '
        'accounts["OpenTopography"]["api_key"], or re-run rippl/user_setup.py.'
    )

dem_folder = OpenTopographyDownload.default_dem_folder(dem_type, settings)
os.makedirs(dem_folder, exist_ok=True)

# ---------------------------------------------------------------------------
# Coordinate system for the Netherlands AOI
# ---------------------------------------------------------------------------
dlat = arc_sec / 3600.0
dlon = arc_sec / 3600.0
n_lines = int(np.round((lat_max - lat_min) / dlat)) + 1
n_pixels = int(np.round((lon_max - lon_min) / dlon)) + 1

coordinates = CoordinateSystem()
coordinates.create_geographic(dlat=dlat, dlon=dlon, lat0=lat_min, lon0=lon_min,
                              shape=(n_lines, n_pixels))

logging.info(
    'Netherlands AOI: lat [{:.2f}, {:.2f}], lon [{:.2f}, {:.2f}] -> shape {} ({})'.format(
        lat_min, lat_max, lon_min, lon_max, coordinates.shape, dem_type)
)

# ---------------------------------------------------------------------------
# Download full AOI via OpenTopography and split into tiles
# ---------------------------------------------------------------------------
download = OpenTopographyDownload(dem_folder=dem_folder, api_key=api_key, dem_type=dem_type)
download(coordinates=coordinates)

tiles = OpenTopographyDownload.select_tiles(
    coordinates, dem_folder, dem_type=dem_type, download=False)[0]
logging.info('Local tiles available: {}'.format(len(tiles)))
for tile in tiles:
    logging.info('  ' + os.path.basename(tile))

# ---------------------------------------------------------------------------
# Build DEM grid from downloaded tiles (ellipsoidal heights; water voids = geoid)
# ---------------------------------------------------------------------------
dem = ImportDem.create_dem(coordinates, dem_folder, dem_type=dem_type, quality=False)
geoid_file = os.path.join(settings.settings['paths']['DEM_database'], 'geoid', 'egm96.dat')
geoid = GeoidInterp.create_geoid(coordinates, geoid_file)
missing = ~np.isfinite(dem) | (dem <= -1000)
n_missing = int(np.count_nonzero(missing))
dem = ImportDem.to_ellipsoid_heights(
    dem, geoid, ellipsoidal=info.get('ellipsoidal', False))

logging.info(
    'Filled {} missing/water pixel(s) with ellipsoid (geoid) height.'.format(n_missing)
)
logging.info(
    'DEM grid shape {}: min={:.1f} m, max={:.1f} m, mean={:.1f} m (ellipsoidal)'.format(
        dem.shape,
        float(np.min(dem)),
        float(np.max(dem)),
        float(np.mean(dem)),
    )
)

logging.info('Netherlands OpenTopography DEM test finished successfully.')
