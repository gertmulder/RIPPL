"""
In this tutorial we explain the RIPPL workflow for RADARSAT-2 data, based on a study case in the center of the
Netherlands: the Hagesteinsebrug and its surroundings.

The Hagesteinsebrug is the bridge of the A2 motorway over the river Lek between Vianen and Hagestein (about 51.98 N,
5.12 E). The area of interest around the bridge also covers the Lek river, Vianen, Nieuwegein, IJsselstein, the south of
Utrecht and Culemborg. Bridges, buildings and other man-made structures are strong and stable radar reflectors, which
makes them clearly visible in the amplitude images.

RADARSAT-2 is a Canadian C-band (5.6 cm wavelength) radar satellite. Data over the Netherlands is made available via the
Satellietdataportaal (https://www.satellietdataportaal.nl), for which you need an account (see user_setup.py).

Compared to Sentinel-1 there are a few differences:
- RADARSAT-2 data is acquired in stripmap mode instead of TOPS mode. The images used here are acquired in the Extra Fine
  Wide (XF0W2) beam with a pixel spacing of about 2.7 m in range and 2.5 m in azimuth, which is much finer than the
  Sentinel-1 pixels (about 2.3 x 14 m).
- The satellite repeats its orbit every 24 days (Sentinel-1 every 12 days).
- The data used here is acquired with HH polarisation.
- The orbits in the product are the downlinked orbits, which are less accurate than the precise orbits of Sentinel-1.
  Therefore, we estimate the remaining shifts between the images using offset tracking.
- The product is a zip file of about 6 GB, only the area of interest is loaded in the data stack.

In this tutorial we use the two images of descending track 202 acquired in January 2024, which are already available in
the radar database:
- 2024-01-02 05:54 UTC (reference image)
- 2024-01-26 05:54 UTC (secondary image)
This gives an interferogram with a temporal baseline of 24 days.

Note that when you run this file as a python script (not in a notebook or console) the multiprocessing parts need the
if __name__ == '__main__': guard. In a notebook or the PyCharm console you can run the blocks one by one.
"""

import numpy as np
import datetime

from rippl.SAR_sensors.radarsat.radarsat_image_download import DownloadRadarsat
from rippl.orbit_geometry.read_write_shapes import ReadWriteShapes

# Area of interest around the Hagesteinsebrug (lon/lat). This is about 35 x 22 km.
Hagestein_shape = [(4.95, 51.90), (5.30, 51.90), (5.30, 52.10), (4.95, 52.10), (4.95, 51.90)]
study_area = ReadWriteShapes()
study_area(Hagestein_shape)

"""
First we search which RADARSAT-2 images are available in January 2024. The summary shows the different tracks
(ascending and descending) and frames that cover our area of interest. For this search you need a
Satellietdataportaal account.

The images we use in this tutorial are already downloaded, so you can skip this search if you want. In that case set
search_data to False.
"""

search_data = False

start_date = datetime.datetime(year=2024, month=1, day=1)
end_date = datetime.datetime(year=2024, month=1, day=31)

if search_data:
    find_track = DownloadRadarsat(start_date=start_date, end_date=end_date, shape=study_area.shape)
    find_track.radarsat_search_SDP()
    find_track.summarize_search_results(plot_cartopy=True, buffer=1)

"""
We use descending track 202, which covers our area of interest in the XF0W2 beam. In January 2024 this track has two
acquisitions, on January 2nd and January 26th. We use the first one as the reference image.

The download step checks whether the images are already in the radar database and only downloads the missing ones. As
the two images of January 2024 are already downloaded, nothing new will be downloaded. If you do not have a
Satellietdataportaal account, you can skip the download by setting download_data to False.
"""

from rippl.processing_templates.InSAR_processing import InSAR_Processing

track_no = 202
orbit_direction = 'descending'
polarisation = 'HH'
stack_name = 'Hagestein_january_2024_descending'
reference_date = datetime.datetime(year=2024, month=1, day=2)

download_data = False

# Number of processes for parallel processing. Make sure that for every process at least 2GB of RAM is available
no_processes = 6
rs2_processing = InSAR_Processing(processes=no_processes, stack_name=stack_name, sensor='radarsat-2')
if download_data:
    rs2_processing.download_radarsat_data(start_date=start_date, end_date=end_date, track=track_no,
                                          polarisation=polarisation, orbit_direction=orbit_direction,
                                          shapefile=study_area.shape, n_processes=2)

# Load the area of interest from the downloaded images in the data stack.
rs2_processing.create_radarsat_stack(start_date=start_date, end_date=end_date, reference_date=reference_date,
                                     track_no=track_no, polarisation=polarisation, orbit_direction=orbit_direction,
                                     shapefile=study_area.shape, cores=2)

# Finally load the stack itself. If you want to skip the download step later, run this line before other steps!
rs2_processing.read_stack(start_date=start_date, end_date=end_date)
rs2_processing.create_coverage_shp_kml_geojson()

"""
To define the location of the radar pixels on the ground we need the terrain elevation. The Netherlands is very flat, but
the heights still matter for the geocoding and the topographic phase. We use the SRTM 1 arc-second (30 m) DEM, which is
downloaded from OpenTopography (you need an OpenTopography API key, see user_setup.py). The Copernicus 30 m DEM (COP30)
is a good alternative.

Note that the heights are given with respect to the ellipsoid. In the Netherlands the geoid is about 40-45 m above the
ellipsoid, so the terrain heights between -7 and 100 m above NAP give ellipsoidal heights of roughly 35 to 150 m.
"""

dem_buffer = 0.05       # Buffer around radar image where DEM data is downloaded
dem_rounding = 0.05     # Rounding of DEM size in degrees
min_height = 0          # Expected minimum elevation in area of interest (take geoid into account!)
max_height = 200        # Expected maximum elevation in area of interest
dem_type = 'SRTM1'      # DEM type of data we download

rs2_processing.create_dem_coordinates(dem_type=dem_type, buffer=dem_buffer, rounding=dem_rounding,
                                      min_height=min_height, max_height=max_height)
rs2_processing.download_external_dem(n_processes=no_processes, dem_type=dem_type)

"""
Using the elevation model the exact location of the radar pixels in cartesian (X,Y,Z) and geographic (Lat/Lon)
coordinates is derived for the reference image. This is called geocoding.
"""

rs2_processing.geocode_calc_geometry(dem_type=dem_type)

"""
RIPPL coregisters the images using the orbits and the DEM. Because the downlinked orbits of RADARSAT-2 are less
accurate than precise orbits, and the pixels are small (2.5 to 3 m), the geometric coregistration can be off by a few
tenths of a pixel or more. Already a shift of a fraction of a pixel reduces the coherence of the interferogram.

Therefore, we first measure the remaining shifts using offset tracking (cross correlation of the amplitudes of windows of
64 x 64 pixels), using the geometric coregistration as a first guess. The shifts of all windows are stored in the .json
files of the secondary images. Then a model (here a plane, degree=1) is fitted through these shifts, which is added to
the geometric coregistration in the next step. With a window every 256 lines and pixels we have about 40 x 25 windows
over our area of interest, which is enough to fit a plane.
"""

rs2_processing.estimate_offsets(polarisation=polarisation, window_size=(64, 64), search_range=(16, 16),
                                window_spacing=(256, 256))
rs2_processing.fit_offset_model(degree=1)

"""
Next the secondary image is coregistered and resampled to the reference grid, and the flat earth and topographic phase
are removed. For RADARSAT-2 there is no TOPS ramp, but the Doppler centroid is not zero. The deramp and reramp steps
therefore shift the azimuth spectrum to zero Doppler before resampling and back afterwards (Doppler demodulation).
"""

rs2_processing.coregister_resample(polarisation=polarisation)

"""
The independent SAR images can now be visualized using the amplitude of the resampled data. These are written as .tiff
files for a georeferenced grid of the region and can be visualized using QGIS or other GIS software. The amplitude
power is given in dB. Because the RADARSAT-2 pixels are small, we use a 10 meter grid. The Hagesteinsebrug, the other
bridges over the Lek, the locks and the buildings show up as bright features, the water of the river as dark areas.
"""

# Resolution of output georeferenced grid
# 0.0001 degrees latitude is 11 meters, 0.00015 degrees longitude is 10 meters at 52 degrees North.
dlat = 0.0001
dlon = 0.00015

rs2_processing.create_ml_coordinates(name='geographic_10m', coor_type='geographic', dlat=dlat, dlon=dlon,
                                     buffer=dem_buffer, rounding=dem_rounding, min_height=min_height,
                                     max_height=max_height)
# To calculate the calibrated amplitudes we need the incidence angle.
rs2_processing.geocode_calc_geometry_multilooked(ml_name='geographic_10m', dem_type=dem_type)
rs2_processing.calc_calibrated_amplitude(polarisation=polarisation, ml_name='geographic_10m')
rs2_processing.create_output_geotiffs('calibrated_amplitude', ml_name='geographic_10m')

"""
We can do the same thing using a projected grid with distances in meters. In this case we use the oblique mercator
projection. This projection can be configured in such a way that the grid follows the orbit of the satellite, which has
the advantage that the final product will be smaller, has less empty spaces and respects the satellite azimuth and
range directions.
"""

dx = 10
dy = 10

rs2_processing.create_ml_coordinates(name='mercator_10m', coor_type='projection', oblique_mercator=True, dx=dx, dy=dy,
                                     buffer=dem_buffer, rounding=dem_rounding, min_height=min_height,
                                     max_height=max_height, overwrite=True)
rs2_processing.geocode_calc_geometry_multilooked(ml_name='mercator_10m', dem_type=dem_type)
rs2_processing.calc_calibrated_amplitude(polarisation=polarisation, ml_name='mercator_10m')
rs2_processing.create_output_geotiffs('calibrated_amplitude', ml_name='mercator_10m')

"""
Now we create the interferogram and coherence. With a wavelength of 5.55 cm, one fringe (2 pi) in the interferogram is
2.8 cm of deformation in the line of sight.

Over 24 days in winter the coherence of the meadows and agricultural fields will be low, as the vegetation and the soil
moisture change. The bridges, buildings, roads and dikes keep a high coherence. Remaining fringes over the whole image
can be caused by orbit errors (the downlinked orbits are not as accurate as precise orbits) and by differences in the
atmosphere between the two acquisitions.
"""

rs2_processing.create_interferogram_network(max_temporal_baseline=30)

for ml_name in ['mercator_10m', 'geographic_10m']:
    rs2_processing.calc_interferogram_coherence(polarisation=polarisation, ml_name=ml_name)
    rs2_processing.create_output_geotiffs('coherence', ml_name=ml_name)
    rs2_processing.create_output_geotiffs('interferogram', ml_name=ml_name)

"""
Because the RADARSAT-2 pixels are small (about 2.7 x 2.5 m), it is also interesting to look at the interferogram at
full resolution, without multilooking. This shows the individual bridges, buildings and other structures in the radar
geometry of the reference image. These are stored in the radar grid of the reference image (ml_name 'reference_slc').

At full resolution the coherence of a single pixel cannot be estimated (it is always 1). Therefore, the coherence is
computed with a boxcar window of 3 x 3 pixels around every pixel, directly from the resampled SLCs. A larger window
gives a less noisy (and less biased) coherence, but a lower resolution.
"""

rs2_processing.calc_full_resolution_interferogram_coherence(polarisation=polarisation, boxcar=3)

"""
At 10 meter resolution the interferogram contains quite some phase noise, especially in areas with a low coherence.
To get clearer fringes and a more reliable unwrapping we apply a Goldstein filter. The interferogram is divided in
overlapping windows (32 x 32 pixels, every 8 pixels) and the spectrum of every window is weighted with its own smoothed
amplitude spectrum to the power alpha. alpha = 0 means no filtering, alpha = 1 strong filtering.

The filtered interferograms are exported as geotiffs to the goldstein_filter folder of the output products (band 1
amplitude, band 2 phase). Use the filtered phase for visualisation and unwrapping only, the filter changes the noise
statistics of the phase.
"""

for ml_name in ['mercator_10m', 'geographic_10m']:
    rs2_processing.filter_interferogram(polarisation=polarisation, ml_name=ml_name, alpha=0.5, window_size=32, step=8,
                                        export_geotiff=True)

"""
Finally the interferogram is unwrapped using snaphu, using the Goldstein filtered interferogram (filtered=True). The
unwrapping is only done for the oblique mercator grid, as it takes the most time. Be aware that in areas with a low
coherence the unwrapping is not reliable, so check the coherence image when interpreting the result.
"""

rs2_processing.unwrap(polarisation, ml_name='mercator_10m', filtered=True)
rs2_processing.create_output_geotiffs('unwrap', ml_name='mercator_10m')

"""
Finally, we can create images of the results, which do not need GIS software and can be used in reports or articles.
"""

wavelength = 0.05547    # RADARSAT-2 C-band (5.405 GHz)

for ml_name in ['mercator_10m', 'geographic_10m']:
    for process_name, variable_name, cmap, title, cbar_title in [
            ('calibrated_amplitude', 'calibrated_amplitude_db', 'Greys_r', 'Calibrated Amplitude', 'dB'),
            ('dem', 'dem', 'terrain', 'DEM', 'meters'),
            ('radar_geometry', 'incidence_angle', 'Greys_r', 'Incidence Angle', 'degrees'),
            ('coherence', 'coherence', 'Greys_r', 'Coherence', 'coherence'),
            ('interferogram', 'interferogram', 'jet', 'Interferogram', 'radians'),
            ('goldstein_filter', 'interferogram_filtered', 'jet', 'Goldstein filtered interferogram', 'radians')]:
        rs2_processing.plot_figures(process_name=process_name, variable_name=variable_name, margins=-0.25,
                                    ml_name=ml_name, cmap=cmap, title=title, cbar_title=cbar_title)

rs2_processing.plot_figures(process_name='unwrap', variable_name='unwrapped', margins=-0.25,
                            ml_name='mercator_10m', cmap='jet', title='Unwrapped interferogram',
                            cbar_title='meter', factor=-wavelength / (np.pi * 4), min_max_mask=True,
                            plot_mask=False, dB_lims=[-18, 10], coh_lims=[0.2, 1], quantiles=[0.02, 0.98])

"""
This finishes the tutorial! You can visualize the results of your processing in a GIS program or using the created
plots. Open the geotiffs of the calibrated amplitude and coherence in QGIS together with a map of the area to find the
Hagesteinsebrug and the other structures in the area.
"""
