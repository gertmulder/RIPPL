"""
In this tutorial we explain the RIPPL workflow for NISAR data, based on the M7.0 earthquake in Tibet (China) on
October 22nd 2026 at 14:33 UTC, 189 km ENE of Nagqu (32.338 N, 93.784 E, depth 18 km).

USGS event page:
https://earthquake.usgs.gov/earthquakes/eventpage/us6000u43g

NISAR (NASA-ISRO SAR) is an L-band (24 cm wavelength) radar satellite, launched in July 2025. It images the earth every
12 days on both ascending and descending tracks. Because of the long wavelength, L-band keeps a much better coherence
than C-band (Sentinel-1) over vegetation and over longer time periods, which makes it very suitable for earthquakes.

Compared to Sentinel-1 there are a few differences:
- NISAR data is acquired in stripmap mode instead of TOPS mode. One image (a frame) covers about 240 x 240 km.
- NISAR is left looking, Sentinel-1 is right looking.
- Every image is about 14 GB (HDF5 file), only the area of interest is loaded in the data stack.
- The precise orbits are part of the product, so no separate orbit download is needed.
- NISAR images can be downloaded from ASF using the same EarthData account as for Sentinel-1.

Note that when you run this file as a python script (not in a notebook or console) the multiprocessing parts need the
if __name__ == '__main__': guard. In a notebook or the PyCharm console you can run the blocks one by one.
"""

import numpy as np
import datetime

from rippl.SAR_sensors.nisar.nisar_image_download import DownloadNisar
from rippl.orbit_geometry.read_write_shapes import ReadWriteShapes

# Area of interest around the epicenter of the earthquake (lon/lat)
epicenter_lon, epicenter_lat = 93.7837, 32.3376
Tibet_shape = [(epicenter_lon - 0.35, epicenter_lat - 0.25), (epicenter_lon + 0.35, epicenter_lat - 0.25),
               (epicenter_lon + 0.35, epicenter_lat + 0.25), (epicenter_lon - 0.35, epicenter_lat + 0.25),
               (epicenter_lon - 0.35, epicenter_lat - 0.25)]
study_area = ReadWriteShapes()
study_area(Tibet_shape)

"""
First we search which NISAR images are available around the date of the earthquake. Here we search two weeks before
and after the earthquake. The summary shows the different tracks (ascending and descending) and frames that cover our
area of interest.

The same acquisition can be published several times (urgent response, beta, provisional and validated products). The
search keeps only the most mature version of every acquisition.
"""

earthquake_date = datetime.datetime(year=2026, month=10, day=22, hour=14, minute=33)
time_window = datetime.timedelta(days=14)

find_track = DownloadNisar(date=earthquake_date, time_window=time_window, shape=study_area.shape)
find_track.nisar_search_ASF()
find_track.summarize_search_results(plot_cartopy=True, buffer=2)

"""
We use descending track 91, frame 72, which covers the epicenter fully. The last image before the earthquake was
acquired on October 18th and the first image after the earthquake on October 30th. This gives a 12-day interferogram.

To make sure only these two images (2 x ~14 GB) are downloaded, we select the dates, track and frame and the 20+5 MHz
range bandwidth (the main band has 20 MHz, the side band 5 MHz).
"""

from rippl.processing_templates.InSAR_processing import InSAR_Processing

track_no = 91
frame_no = 72
polarisation = 'HH'
stack_name = 'Tibet_october_2026_descending'
start_date = datetime.datetime(year=2026, month=10, day=17)
end_date = datetime.datetime(year=2026, month=10, day=31)
reference_date = datetime.datetime(year=2026, month=10, day=18)

# Expected terrain heights. These are used to select the part of the NISAR frame that covers the area of interest and
# later on for the DEM. (Heights are w.r.t. the ellipsoid, the geoid is about -40 m in this region.)
min_height = 4000
max_height = 6500

# Number of processes for parallel processing. Make sure that for every process at least 2GB of RAM is available
no_processes = 10
nisar_processing = InSAR_Processing(processes=no_processes, stack_name=stack_name, sensor='nisar')
nisar_processing.download_nisar_data(start_date=start_date, end_date=end_date, track=track_no, frame=frame_no,
                                     orbit_direction='DSC', range_bandwidth='20+5', shapefile=study_area.shape,
                                     n_processes=2)
nisar_processing.create_nisar_stack(start_date=start_date, end_date=end_date, reference_date=reference_date,
                                    track_no=track_no, frame_no=frame_no, polarisation=polarisation,
                                    shapefile=study_area.shape, min_height=min_height, max_height=max_height,
                                    cores=2)

# Finally load the stack itself. If you want to skip the download step later, run this line before other steps!
nisar_processing.read_stack(start_date=start_date, end_date=end_date)
nisar_processing.create_coverage_shp_kml_geojson()

"""
To define the location of the radar pixels on the ground we need the terrain elevation. We use the Copernicus 30 meter
DEM (COP30), which is downloaded from OpenTopography (you need an OpenTopography API key, see user_setup.py).
"""

dem_buffer = 0.1        # Buffer around radar image where DEM data is downloaded
dem_rounding = 0.1      # Rounding of DEM size in degrees
dem_type = 'COP30'      # DEM type of data we download

nisar_processing.create_dem_coordinates(dem_type=dem_type, buffer=dem_buffer, rounding=dem_rounding,
                                        min_height=min_height, max_height=max_height)
nisar_processing.download_external_dem(n_processes=no_processes, dem_type=dem_type)

"""
Using the elevation model the exact location of the radar pixels in cartesian (X,Y,Z) and geographic (Lat/Lon)
coordinates is derived for the reference image. This is called geocoding.
"""

nisar_processing.geocode_calc_geometry(dem_type=dem_type)

"""
RIPPL coregisters the images using the orbits and the DEM. For L-band this is not always accurate enough: the
ionosphere delays the radar signal by up to several meters, which differs between acquisitions and shifts the images
in range and azimuth. This effect scales with the wavelength squared, so it is about 20 times larger for NISAR (L-band)
than for Sentinel-1 (C-band). Already a shift of a fraction of a pixel reduces the coherence of the interferogram.

Therefore, we first measure the remaining shifts using offset tracking (cross correlation of the amplitudes of windows of
64 x 64 pixels), using the geometric coregistration as a first guess. The shifts of all windows are stored in the .json
files of the secondary images. Then a model (here a plane, degree=1) is fitted through these shifts, which is added to
the geometric coregistration in the next step.
"""

nisar_processing.estimate_offsets(polarisation=polarisation, window_size=(64, 64), search_range=(8, 8),
                                  window_spacing=(256, 256))
nisar_processing.fit_offset_model(degree=1)

"""
Next the secondary image is coregistered and resampled to the reference grid, and the flat earth and topographic phase
are removed. For NISAR there is no TOPS ramp, but the Doppler centroid is large (about 950 Hz). The deramp and reramp
steps therefore shift the azimuth spectrum to zero Doppler before resampling and back afterwards.
"""

nisar_processing.coregister_resample(polarisation=polarisation)

"""
The amplitude images are created on a geographic grid with 100 meter resolution. NISAR data is already calibrated, so
the calibrated amplitude is directly beta0/sigma0 in dB.
"""

dlat = 0.001
dlon = 0.001

nisar_processing.create_ml_coordinates(name='geographic_100m', coor_type='geographic', dlat=dlat, dlon=dlon,
                                       buffer=dem_buffer, rounding=dem_rounding, min_height=min_height,
                                       max_height=max_height)
nisar_processing.geocode_calc_geometry_multilooked(ml_name='geographic_100m', dem_type=dem_type)
nisar_processing.calc_calibrated_amplitude(polarisation=polarisation, ml_name='geographic_100m')
nisar_processing.create_output_geotiffs('calibrated_amplitude', ml_name='geographic_100m')

"""
Now we create the interferogram and coherence. With a wavelength of 24 cm, one fringe (2 pi) in the interferogram is
12 cm of deformation in the line of sight. For C-band (Sentinel-1) this would be 2.8 cm, so the L-band interferogram
shows far less fringes for the same earthquake and is easier to unwrap.
"""

nisar_processing.create_interferogram_network(max_temporal_baseline=30)
nisar_processing.calc_interferogram_coherence(polarisation=polarisation, ml_name='geographic_100m')

nisar_processing.create_output_geotiffs('coherence', ml_name='geographic_100m')
nisar_processing.create_output_geotiffs('interferogram', ml_name='geographic_100m')

"""
Finally the interferogram is unwrapped using snaphu, which gives the deformation in the line of sight in meters.
"""

nisar_processing.unwrap(polarisation, ml_name='geographic_100m')
nisar_processing.create_output_geotiffs('unwrap', ml_name='geographic_100m')

wavelength = 0.2439     # NISAR L-band frequency A (1.229 GHz)

for process_name, variable_name, cmap, title, cbar_title in [
        ('calibrated_amplitude', 'calibrated_amplitude_db', 'Greys_r', 'Calibrated Amplitude', 'dB'),
        ('dem', 'dem', 'terrain', 'DEM', 'meters'),
        ('coherence', 'coherence', 'Greys_r', 'Coherence', 'coherence'),
        ('interferogram', 'interferogram', 'jet', 'Interferogram', 'radians')]:
    nisar_processing.plot_figures(process_name=process_name, variable_name=variable_name, margins=-0.25,
                                  ml_name='geographic_100m', cmap=cmap, title=title, cbar_title=cbar_title)

nisar_processing.plot_figures(process_name='unwrap', variable_name='unwrapped', margins=-0.25,
                              ml_name='geographic_100m', cmap='jet', title='Unwrapped interferogram',
                              cbar_title='meter', factor=-wavelength / (np.pi * 4), min_max_mask=True,
                              plot_mask=False, coh_lims=[0.2, 1], quantiles=[0.02, 0.98])

"""
This finishes the tutorial! You can visualize the results of your processing in a GIS program or using the created plots.
"""
