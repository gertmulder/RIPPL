# Read the metadata of a NISAR L1 RSLC product (HDF5) and convert it to the RIPPL readfile / orbit / crop format.
#
# Product specification: NISAR L1 RSLC (JPL D-102268). A product contains one frame (about 240 x 240 km) in zero Doppler
# radar geometry. Frequency A is the main band (e.g. 20 or 40 MHz), frequency B the 5 MHz side band.
#
# Differences with Sentinel-1 that matter for the processing:
# - Stripmap without antenna steering, so there is no TOPS ramp. The Doppler centroid is however large (~1 kHz), so
#   the azimuth spectrum is demodulated before resampling ('Doppler_demodulation' in the readfile).
# - The data is calibrated: |slc|^2 is beta0, so the calibration constant is 1.
# - The orbit (MOE/POE) is included in the product.
# - NISAR is left looking.

import collections
import datetime
import logging
import os

import h5py
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from shapely import wkt
from shapely.geometry import Polygon, Point

from rippl.meta_data.image_processing_data import ImageProcessingData
from rippl.meta_data.process_data import ProcessData
from rippl.meta_data.orbit import Orbit
from rippl.meta_data.readfile import Readfile
from rippl.orbit_geometry.coordinate_system import CoordinateSystem

SOL = 299792458.0
TIME_FORMAT = '%Y-%m-%dT%H:%M:%S.%f'


class NisarRslcMetadata(object):
    """
    Metadata of one NISAR RSLC product, for one frequency band and polarisation.

    Usage:
        meta = NisarRslcMetadata('/path/NISAR_L1_PR_RSLC_....h5', polarisation='HH')
        slice = meta.create_slice(shape)    # ImageProcessingData with readfile, orbit and crop for the area of interest
    """

    def __init__(self, h5_path, polarisation='HH', frequency='A'):
        self.h5_path = h5_path
        self.polarisation = polarisation
        self.frequency = frequency
        self.base = 'science/LSAR/RSLC'
        self.swath_path = self.base + '/swaths/frequency' + frequency
        self.dataset_path = self.swath_path + '/' + polarisation

        with h5py.File(h5_path, 'r') as f:
            ident = f['science/LSAR/identification']
            swath = f[self.swath_path]

            pols = [p.decode() for p in swath['listOfPolarizations'][()]]
            if polarisation not in pols:
                raise ValueError('Polarisation ' + polarisation + ' not available in ' + os.path.basename(h5_path) +
                                 ' (available: ' + ', '.join(pols) + ')')

            self.granule_id = ident['granuleId'][()].decode()
            self.track = int(ident['trackNumber'][()])
            self.frame = int(ident['frameNumber'][()])
            self.absolute_orbit = int(ident['absoluteOrbitNumber'][()])
            self.pass_direction = ident['orbitPassDirection'][()].decode()
            self.look_direction = ident['lookDirection'][()].decode()
            self.footprint = Polygon([p[:2] for p in wkt.loads(ident['boundingPolygon'][()].decode()).exterior.coords])

            # Azimuth timing. Times are given in seconds since an epoch (midnight of the acquisition date).
            az_times = f[self.base + '/swaths/zeroDopplerTime']
            self.epoch = self.read_epoch(az_times.attrs['units'])
            self.az_first_time = float(az_times[0])
            self.az_step = float(f[self.base + '/swaths/zeroDopplerTimeSpacing'][()])
            self.lines = int(az_times.shape[0])

            # Range timing (two way)
            slant_range = swath['slantRange']
            self.slant_range_first = float(slant_range[0])
            self.range_spacing = float(swath['slantRangeSpacing'][()])
            self.pixels = int(slant_range.shape[0])
            self.ra_first_time = 2 * self.slant_range_first / SOL
            self.ra_step = 2 * self.range_spacing / SOL

            # Radar parameters
            self.center_frequency = float(swath['processedCenterFrequency'][()])
            self.wavelength = SOL / self.center_frequency
            self.range_bandwidth = float(swath['processedRangeBandwidth'][()])
            self.azimuth_bandwidth = float(swath['processedAzimuthBandwidth'][()])
            self.prf = float(swath['nominalAcquisitionPRF'][()])
            self.range_pixel_spacing = self.range_spacing
            self.azimuth_pixel_spacing = float(swath['sceneCenterAlongTrackSpacing'][()])
            self.dtype = swath[polarisation].dtype

            # Orbit
            orbit = f[self.base + '/metadata/orbit']
            orbit_epoch = self.read_epoch(orbit['time'].attrs['units'])
            self.orbit_time = orbit['time'][()] + (orbit_epoch - self.epoch).total_seconds()
            self.orbit_position = orbit['position'][()]
            self.orbit_velocity = orbit['velocity'][()]
            self.orbit_type = orbit['orbitType'][()].decode()

            # Doppler centroid LUT (azimuth time x slant range)
            params = f[self.base + '/metadata/processingInformation/parameters']
            self.dc_lut = params['frequency' + frequency + '/dopplerCentroid'][()]
            self.dc_az_times = params['frequency' + frequency + '/zeroDopplerTime'][()]
            self.dc_slant_range = params['frequency' + frequency + '/slantRange'][()]
            self.reference_terrain_height = float(np.mean(params['referenceTerrainHeight'][()]))

            # Geolocation grid (heights x azimuth times x slant ranges)
            grid = f[self.base + '/metadata/geolocationGrid']
            self.grid_heights = grid['heightAboveEllipsoid'][()]
            self.grid_az_times = grid['zeroDopplerTime'][()]
            self.grid_slant_range = grid['slantRange'][()]
            self.grid_lon = grid['coordinateX'][()]
            self.grid_lat = grid['coordinateY'][()]

        self.start_datetime = self.epoch + datetime.timedelta(seconds=self.az_first_time)
        self.date = self.start_datetime.strftime('%Y-%m-%d')

    @staticmethod
    def read_epoch(units):
        """ Convert 'seconds since 2026-10-30T00:00:00' to a datetime. """
        units = units.decode() if isinstance(units, bytes) else units
        epoch_str = units.split('since')[-1].strip()[:19]
        return datetime.datetime.strptime(epoch_str, '%Y-%m-%dT%H:%M:%S')

    def seconds_of_day(self, seconds_since_epoch):
        """ RIPPL uses seconds since midnight of the acquisition date. """
        midnight = datetime.datetime.strptime(self.date, '%Y-%m-%d')
        return seconds_since_epoch + (self.epoch - midnight).total_seconds()

    def time_string(self, seconds_since_epoch):
        return (self.epoch + datetime.timedelta(seconds=float(seconds_since_epoch))).strftime(TIME_FORMAT)

    # ------------------------------------------------------------------------------------------------------------------
    # Geolocation
    # ------------------------------------------------------------------------------------------------------------------

    def height_layer(self, height=None):
        if height is None:
            height = self.reference_terrain_height
        return int(np.argmin(np.abs(self.grid_heights - height)))

    def height_layers(self, min_height=None, max_height=None):
        """ Geolocation grid layers covering [min_height, max_height], including the layers just outside it. """
        if min_height is None or max_height is None:
            return list(range(len(self.grid_heights)))
        order = np.argsort(self.grid_heights)
        heights = self.grid_heights[order]
        first = max(int(np.searchsorted(heights, min_height, side='right')) - 1, 0)
        last = min(int(np.searchsorted(heights, max_height, side='left')), len(heights) - 1)
        return [int(i) for i in order[first:last + 1]]

    def line_pixel_to_lonlat(self, lines, pixels, height=None):
        """ Interpolate the geolocation grid at the given lines/pixels of the full frame. """
        from scipy.interpolate import RegularGridInterpolator
        layer = self.height_layer(height)
        az = self.az_first_time + np.asarray(lines, dtype=float) * self.az_step
        sr = self.slant_range_first + np.asarray(pixels, dtype=float) * self.range_spacing
        points = np.stack([az, sr], axis=-1)
        lon = RegularGridInterpolator((self.grid_az_times, self.grid_slant_range), self.grid_lon[layer],
                                      bounds_error=False, fill_value=None)(points)
        lat = RegularGridInterpolator((self.grid_az_times, self.grid_slant_range), self.grid_lat[layer],
                                      bounds_error=False, fill_value=None)(points)
        return lon, lat

    def shape_line_pixel_window(self, shape, min_height=None, max_height=None, buffer_pixels=0):
        """
        Find the window [first_line, last_line, first_pixel, last_pixel] of the full frame that covers a shape.

        Terrain height shifts pixels in range, so the window is computed for the geolocation grid heights between
        min_height and max_height (expected terrain heights in the area) and combined. If not given all grid heights
        are used, which is safe but gives a larger crop.
        """
        # Densify the shape boundary so the window is also correct for shapes larger than the grid cells.
        boundary = shape.exterior
        n = max(int(boundary.length / 0.005), 4)
        points = np.array([boundary.interpolate(i / n, normalized=True).coords[0] for i in range(n)])

        az_grid, sr_grid = np.meshgrid(self.grid_az_times, self.grid_slant_range, indexing='ij')
        lines, pixels = [], []
        heights = self.height_layers(min_height, max_height)
        for layer in heights:
            lonlat = np.stack([self.grid_lon[layer].ravel(), self.grid_lat[layer].ravel()], axis=-1)
            interp = LinearNDInterpolator(lonlat, np.stack([az_grid.ravel(), sr_grid.ravel()], axis=-1))
            az_sr = interp(points)
            valid = ~np.isnan(az_sr[:, 0])
            lines.extend((az_sr[valid, 0] - self.az_first_time) / self.az_step)
            pixels.extend((az_sr[valid, 1] - self.slant_range_first) / self.range_spacing)

        if len(lines) == 0:
            # The shape is larger than the frame or outside of it. Check whether it covers part of the frame.
            if not shape.intersects(self.footprint):
                raise ValueError('Area of interest does not overlap with ' + self.granule_id)
            return [0, self.lines - 1, 0, self.pixels - 1]

        # Corners of the frame inside the shape extend the window to the frame borders.
        first_line = int(np.floor(np.min(lines))) - buffer_pixels
        last_line = int(np.ceil(np.max(lines))) + buffer_pixels
        first_pixel = int(np.floor(np.min(pixels))) - buffer_pixels
        last_pixel = int(np.ceil(np.max(pixels))) + buffer_pixels
        if not shape.within(self.footprint):
            logging.info('Area of interest is only partly covered by ' + self.granule_id)
            corner_lines = [0, 0, self.lines - 1, self.lines - 1]
            corner_pixels = [0, self.pixels - 1, self.pixels - 1, 0]
            lon, lat = self.line_pixel_to_lonlat(corner_lines, corner_pixels)
            for l, p, x, y in zip(corner_lines, corner_pixels, lon, lat):
                if shape.contains(Point(x, y)):
                    first_line, last_line = min(first_line, l), max(last_line, l)
                    first_pixel, last_pixel = min(first_pixel, p), max(last_pixel, p)

        return [max(first_line, 0), min(last_line, self.lines - 1),
                max(first_pixel, 0), min(last_pixel, self.pixels - 1)]

    # ------------------------------------------------------------------------------------------------------------------
    # Conversion to RIPPL metadata
    # ------------------------------------------------------------------------------------------------------------------

    def doppler_polynomial(self):
        """ Quadratic fit of the Doppler centroid as function of two way range time at the frame center. """
        mid = len(self.dc_az_times) // 2
        ra_times = 2 * self.dc_slant_range / SOL
        ref_time = float(ra_times[len(ra_times) // 2])
        coeff = np.polyfit(ra_times - ref_time, self.dc_lut[mid, :], 2)[::-1]
        return float(self.dc_az_times[mid]), ref_time, [float(c) for c in coeff]

    def fm_rate_polynomial(self):
        """ Azimuth FM rate (Hz/s) of a zero Doppler stripmap image: -2 v^2 / (lambda R), as quadratic in range time. """
        mid_time = self.az_first_time + self.lines / 2 * self.az_step
        velocity = np.array([np.interp(mid_time, self.orbit_time, self.orbit_velocity[:, i]) for i in range(3)])
        v2 = float(np.sum(velocity ** 2))
        ref_time = self.ra_first_time + self.pixels / 2 * self.ra_step
        # k(tau) = -4 v^2 / (lambda c tau), Taylor expansion around ref_time
        k0 = -4 * v2 / (self.wavelength * SOL * ref_time)
        return mid_time, ref_time, [k0, -k0 / ref_time, k0 / ref_time ** 2]

    def heading(self, lat, lon):
        """ Heading of the satellite (degrees from north) at the frame center. """
        mid_time = self.az_first_time + self.lines / 2 * self.az_step
        v = np.array([np.interp(mid_time, self.orbit_time, self.orbit_velocity[:, i]) for i in range(3)])
        phi, lam = np.deg2rad(lat), np.deg2rad(lon)
        north = np.array([-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)])
        east = np.array([-np.sin(lam), np.cos(lam), 0])
        return float(np.rad2deg(np.arctan2(np.dot(v, east), np.dot(v, north))))

    def create_readfile(self, window=None, height=None):
        """
        Readfile of a window [first_line, last_line, first_pixel, last_pixel] of the frame (default the full frame).

        The readfile describes the window only, so the RIPPL image is the area of interest and not the full frame of
        ~240 x 240 km. The position of the window in the HDF5 dataset is stored in the 'First_line/First_pixel
        (w.r.t. tiff_image)' fields, the same way as the position of a Sentinel-1 burst in its tiff file.
        Corner and center coordinates are given for the terrain height.
        """
        if window is None:
            window = [0, self.lines - 1, 0, self.pixels - 1]
        first_line, last_line, first_pixel, last_pixel = [int(w) for w in window]
        lines = last_line - first_line + 1
        pixels = last_pixel - first_pixel + 1

        corner_lines = [first_line, first_line, last_line, last_line]
        corner_pixels = [first_pixel, last_pixel, last_pixel, first_pixel]
        corner_lon, corner_lat = self.line_pixel_to_lonlat(corner_lines, corner_pixels, height)
        center_lon, center_lat = self.line_pixel_to_lonlat([first_line + lines // 2], [first_pixel + pixels // 2],
                                                           height)
        center_lon, center_lat = float(center_lon[0]), float(center_lat[0])

        dc_az, dc_ra, dc = self.doppler_polynomial()
        fm_az, fm_ra, fm = self.fm_rate_polynomial()
        first_time_str = self.time_string(self.az_first_time + first_line * self.az_step)
        range_time_ms = (self.ra_first_time + first_pixel * self.ra_step) * 1000

        readfile = collections.OrderedDict([
            ('Volume_file', self.granule_id + '.h5'),
            ('Volume_ID', self.granule_id),
            ('Volume_identifier', 'blank'),
            ('Volume_set_identifier', 'blank'),
            ('SAR_processor', 'NISAR'),
            ('Swath', 1),
            ('Pass', self.pass_direction),
            ('Look_direction', self.look_direction),
            ('Image_mode', 'stripmap_frequency' + self.frequency),
            ('Polarisation', self.polarisation),
            ('Product type specifier', 'RSLC'),
            ('Track', self.track),
            ('Frame', self.frame),
            ('Number_of_lines_swath', self.lines),
            ('Number_of_pixels_swath', self.pixels),
            ('Range_pixel_spacing', self.range_pixel_spacing),
            ('Azimuth_pixel_spacing', self.azimuth_pixel_spacing),
            ('Number_of_bursts', 1),
            ('Burst_number_index', 1),
            ('Radar_frequency (Hz)', self.center_frequency),
            ('Scene_identification', 'Orbit: ' + str(self.absolute_orbit)),
            ('Sensor_platform_mission_identifer', 'NISAR'),
            ('Scene_center_heading', self.heading(center_lat, center_lon)),
            ('Scene_center_latitude', center_lat),
            ('Scene_center_longitude', center_lon),
            ('Radar_wavelength (m)', self.wavelength),
            ('Azimuth_steering_rate (deg/s)', 0.0),
            ('Pulse_repetition_frequency_raw_data (TOPSAR)', self.prf),
            ('Orig_first_pixel_azimuth_time (UTC)', first_time_str),
            ('First_pixel_azimuth_time (UTC)', first_time_str),
            ('Pulse_repetition_frequency (computed, Hz)', 1 / self.az_step),
            ('Azimuth_time_interval (s)', self.az_step),
            ('Total_azimuth_band_width (Hz)', self.azimuth_bandwidth),
            ('Weighting_azimuth', 'unknown'),
            ('Orig_range_time_to_first_pixel (2way) (ms)', range_time_ms),
            ('Range_time_to_first_pixel (2way) (ms)', range_time_ms),
            ('Range_sampling_rate (computed, MHz)', 1 / self.ra_step / 1e6),
            ('Total_range_band_width (MHz)', self.range_bandwidth / 1e6),
            ('Weighting_range', 'unknown'),
            ('DC_reference_azimuth_time', self.time_string(dc_az)),
            ('DC_reference_range_time', dc_ra),
            ('Xtrack_f_DC_constant (Hz, early edge)', dc[0]),
            ('Xtrack_f_DC_linear (Hz/s, early edge)', dc[1]),
            ('Xtrack_f_DC_quadratic (Hz/s/s, early edge)', dc[2]),
            ('FM_reference_azimuth_time', self.time_string(fm_az)),
            ('FM_reference_range_time', fm_ra),
            ('FM_polynomial_constant_coeff (Hz, early edge)', fm[0]),
            ('FM_polynomial_linear_coeff (Hz/s, early edge)', fm[1]),
            ('FM_polynomial_quadratic_coeff (Hz/s/s, early edge)', fm[2]),
            ('Doppler_demodulation', True),
            ('Calibration_beta0_constant', 1.0),
            ('Datafile', self.h5_path),
            ('Dataset', self.dataset_path),
            ('Dataformat', 'hdf5'),
            ('Slice', 'True'),
            ('Number_of_lines', lines),
            ('Number_of_pixels', pixels),
            ('First_line (w.r.t. tiff_image)', first_line),
            ('Last_line (w.r.t. tiff_image)', last_line),
            ('First_pixel (w.r.t. tiff_image)', first_pixel),
            ('Last_pixel (w.r.t. tiff_image)', last_pixel),
            ('Orig_first_line', 0),
            ('Orig_first_pixel', 0),
            ('First_line', 0),
            ('First_pixel', 0),
            ('Scene_center_line', lines // 2),
            ('Scene_center_pixel', pixels // 2),
            ('Scene_ul_corner_latitude', float(corner_lat[0])),
            ('Scene_ur_corner_latitude', float(corner_lat[1])),
            ('Scene_lr_corner_latitude', float(corner_lat[2])),
            ('Scene_ll_corner_latitude', float(corner_lat[3])),
            ('Scene_ul_corner_longitude', float(corner_lon[0])),
            ('Scene_ur_corner_longitude', float(corner_lon[1])),
            ('Scene_lr_corner_longitude', float(corner_lon[2])),
            ('Scene_ll_corner_longitude', float(corner_lon[3])),
        ])
        return Readfile(json_data=readfile)

    def rippl_orbit_type(self):
        """ NISAR POE (precise) and MOE (medium precision, ~cm-dm) are used as precise orbits in RIPPL. NOE/FOE (near
        real time / forecast) as restituted. """
        return 'precise' if self.orbit_type in ['POE', 'MOE'] else 'restituted'

    def create_orbit(self):
        orbit = Orbit()
        orbit.create_orbit(t=[float(t) for t in self.seconds_of_day(self.orbit_time)],
                           x=[float(x) for x in self.orbit_position[:, 0]],
                           y=[float(y) for y in self.orbit_position[:, 1]],
                           z=[float(z) for z in self.orbit_position[:, 2]],
                           v_x=[float(v) for v in self.orbit_velocity[:, 0]],
                           v_y=[float(v) for v in self.orbit_velocity[:, 1]],
                           v_z=[float(v) for v in self.orbit_velocity[:, 2]],
                           a_x=[], a_y=[], a_z=[],
                           date=self.date, satellite='NISAR', type=self.rippl_orbit_type())
        return orbit

    def create_slice(self, shape, buffer=0.0, min_height=None, max_height=None):
        """
        Create the RIPPL metadata (readfile, orbit and crop) of the part of this frame that covers shape.

        :param shapely.geometry.Polygon shape: area of interest (lon/lat)
        :param float buffer: extra buffer around the shape in degrees. Use a buffer for secondary images, so they fully
                    cover the reference image after coregistration.
        :param float min_height: expected minimum terrain height in the area of interest (m, ellipsoid)
        :param float max_height: expected maximum terrain height in the area of interest (m, ellipsoid)
        :return: ImageProcessingData of the slice and the window [first_line, last_line, first_pixel, last_pixel]
        """
        aoi = shape.buffer(buffer) if buffer else shape
        window = self.shape_line_pixel_window(aoi, min_height=min_height, max_height=max_height)

        height = (min_height + max_height) / 2 if min_height is not None and max_height is not None else None
        readfile = self.create_readfile(window, height)
        coordinates = CoordinateSystem()
        coordinates.load_readfile(readfile)
        coordinates.create_radar_coordinates([1, 1], [1, 1])
        coordinates.slice = True
        coordinates.first_line = 0
        coordinates.first_pixel = 0
        coordinates.shape = [window[1] - window[0] + 1, window[3] - window[2] + 1]
        crop = ProcessData('', 'crop', coordinates, polarisation=self.polarisation)
        # NISAR RSLC values are calibrated (std ~0.3), int16 would lose them. Store as complex float16.
        crop.add_process_image('crop', 'complex_short', coordinates.shape)

        slice = ImageProcessingData('')
        slice.add_readfile(readfile)
        slice.add_orbit(self.create_orbit())
        slice.create_header()
        slice.add_process(crop)
        return slice, window
