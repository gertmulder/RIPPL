# Read the metadata of a RADARSAT-2 SLC product (zip with product.xml and imagery_<pol>.tif) and convert it to the
# RIPPL readfile / orbit / crop format.
#
# Product specification: RADARSAT-2 Product Format Definition (RN-RP-51-2713). Notes on the conversion:
# - The pixels in the imagery file can be ordered with decreasing range time ('pixelTimeOrdering' Decreasing), which is
#   the case for descending right looking acquisitions. RIPPL expects increasing range time, so the data is flipped in
#   range when it is read (see radarsat_read_data.py). The same is done for lines with 'lineTimeOrdering' Decreasing.
# - The time between the lines is computed from the first and last zero Doppler times, as the line spacing can differ
#   from the PRF (e.g. 2x the PRF for the Extra Fine / Ultra Fine beams).
# - RADARSAT-2 is a stripmap sensor without antenna steering. The Doppler centroid is not zero, so the azimuth spectrum
#   is demodulated before resampling ('Doppler_demodulation' in the readfile).
# - The calibration (beta0) look up table is used as calibration constant: beta0 = DN^2 / A^2

import collections
import datetime
import logging
import os
import zipfile

import numpy as np
from lxml import etree
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Polygon

from rippl.meta_data.image_processing_data import ImageProcessingData
from rippl.meta_data.process_data import ProcessData
from rippl.meta_data.orbit import Orbit
from rippl.meta_data.readfile import Readfile
from rippl.orbit_geometry.coordinate_system import CoordinateSystem

SOL = 299792458.0
TIME_FORMAT = '%Y-%m-%dT%H:%M:%S.%f'


class RadarsatSlcMetadata(object):
    """
    Metadata of one RADARSAT-2 SLC product for one polarisation.

    Usage:
        meta = RadarsatSlcMetadata('/path/RS2_..._HH_SLC.zip', polarisation='HH')
        slice, window = meta.create_slice(shape)    # ImageProcessingData of the area of interest
    """

    def __init__(self, product_path, polarisation='HH'):
        self.product_path = product_path
        self.polarisation = polarisation

        # The product can be a zip file or an unzipped folder
        if product_path.endswith('.zip'):
            with zipfile.ZipFile(product_path) as zf:
                product_xml = [n for n in zf.namelist() if n.endswith('product.xml')][0]
                self.base = product_xml.rsplit('/', 1)[0]
                root = etree.parse(zf.open(product_xml)).getroot()
                lut_name = self.base + '/lutBeta.xml'
                lut = etree.parse(zf.open(lut_name)).getroot() if lut_name in zf.namelist() else None
        else:
            self.base = ''
            root = etree.parse(os.path.join(product_path, 'product.xml')).getroot()
            lut_path = os.path.join(product_path, 'lutBeta.xml')
            lut = etree.parse(lut_path).getroot() if os.path.exists(lut_path) else None

        self.ns = {'r': root.nsmap[None]}
        self.root = root
        pols = self.text('polarizations').split()
        if polarisation not in pols:
            raise ValueError('Polarisation ' + polarisation + ' not available in ' + os.path.basename(product_path) +
                             ' (available: ' + ', '.join(pols) + ')')

        self.product_name = os.path.basename(product_path).replace('.zip', '')
        self.satellite = self.text('satellite')
        self.beam = self.root.find('.//r:pulseRepetitionFrequency', self.ns).attrib.get('beam', '')
        self.pass_direction = self.text('passDirection')
        self.look_direction = self.text('antennaPointing')

        # Image size and ordering
        self.lines = int(self.text('numberOfLines'))
        self.pixels = int(self.text('numberOfSamplesPerLine'))
        self.line_order_increasing = self.text('lineTimeOrdering') == 'Increasing'
        self.pixel_order_increasing = self.text('pixelTimeOrdering') == 'Increasing'

        # Azimuth timing (seconds since midnight of the acquisition date)
        first = self.parse_time(self.text('zeroDopplerTimeFirstLine'))
        last = self.parse_time(self.text('zeroDopplerTimeLastLine'))
        self.az_step = abs((last - first).total_seconds()) / (self.lines - 1)
        self.start_datetime = min(first, last)
        self.date = self.start_datetime.strftime('%Y-%m-%d')
        self.midnight = datetime.datetime.strptime(self.date, '%Y-%m-%d')
        self.az_first_time = (self.start_datetime - self.midnight).total_seconds()

        # Range timing (two way, time of the near range pixel)
        self.ra_first_time = float(self.text('slantRangeTimeToFirstRangeSample'))
        self.range_spacing = float(self.text('sampledPixelSpacing'))
        self.ra_step = 2 * self.range_spacing / SOL

        # Radar parameters
        self.center_frequency = float(self.text('radarCenterFrequency'))
        self.wavelength = SOL / self.center_frequency
        self.prf = float(self.text('pulseRepetitionFrequency'))
        self.range_bandwidth = float(self.text('totalProcessedRangeBandwidth'))
        self.azimuth_bandwidth = float(self.text('totalProcessedAzimuthBandwidth'))
        self.azimuth_pixel_spacing = float(self.text('sampledLineSpacing'))

        # Orbit (state vectors)
        vectors = self.root.findall('.//r:stateVector', self.ns)
        self.orbit_time = np.array([(self.parse_time(v.find('r:timeStamp', self.ns).text) - self.midnight).total_seconds()
                                    for v in vectors])
        self.orbit_position = np.array([[float(v.find('r:' + c + 'Position', self.ns).text) for c in 'xyz']
                                        for v in vectors])
        self.orbit_velocity = np.array([[float(v.find('r:' + c + 'Velocity', self.ns).text) for c in 'xyz']
                                        for v in vectors])
        self.orbit_type = self.text('orbitDataSource')

        # Doppler centroid and Doppler rate (FM rate) polynomials in two way range time
        self.dc_coefficients = [float(c) for c in self.text('dopplerCentroidCoefficients').split()]
        self.dc_reference_time = float(self.text('dopplerCentroidReferenceTime'))
        self.fm_coefficients = [float(c) for c in self.text('dopplerRateValuesCoefficients').split()]
        self.fm_reference_time = float(self.text('dopplerRateReferenceTime'))

        # Calibration constant from the beta0 look up table
        self.beta0 = 1.0
        if lut is not None:
            gains = np.array(lut.find('.//gains').text.split(), dtype=float)
            if np.ptp(gains) > 1e-6 * np.mean(gains):
                logging.warning('Beta0 calibration table of %s varies in range, using the mean value.',
                                self.product_name)
            self.beta0 = float(np.mean(gains))

        # Geolocation tie points, converted to RIPPL line/pixel (increasing time)
        points = self.root.findall('.//r:imageTiePoint', self.ns)
        tie_lines = np.array([float(p.find('r:imageCoordinate/r:line', self.ns).text) for p in points])
        tie_pixels = np.array([float(p.find('r:imageCoordinate/r:pixel', self.ns).text) for p in points])
        self.tie_lat = np.array([float(p.find('r:geodeticCoordinate/r:latitude', self.ns).text) for p in points])
        self.tie_lon = np.array([float(p.find('r:geodeticCoordinate/r:longitude', self.ns).text) for p in points])
        self.tie_height = np.array([float(p.find('r:geodeticCoordinate/r:height', self.ns).text) for p in points])
        self.tie_lines = tie_lines if self.line_order_increasing else self.lines - 1 - tie_lines
        self.tie_pixels = tie_pixels if self.pixel_order_increasing else self.pixels - 1 - tie_pixels
        hull = np.array(Polygon(np.stack([self.tie_lon, self.tie_lat], -1)).convex_hull.exterior.coords) \
            if len(points) > 2 else None
        self.footprint = Polygon(hull) if hull is not None else None

    def text(self, tag):
        element = self.root.find('.//r:' + tag, self.ns)
        return element.text.strip() if element is not None and element.text else ''

    @staticmethod
    def parse_time(value):
        value = value.strip().rstrip('Z')
        return datetime.datetime.strptime(value[:26], TIME_FORMAT)

    @property
    def data_file(self):
        """ GDAL path of the imagery file (inside the zip file if needed) """
        name = 'imagery_' + self.polarisation + '.tif'
        if self.product_path.endswith('.zip'):
            return '/vsizip/' + self.product_path + '/' + self.base + '/' + name
        return os.path.join(self.product_path, name)

    def time_string(self, seconds_of_day):
        return (self.midnight + datetime.timedelta(seconds=float(seconds_of_day))).strftime(TIME_FORMAT)

    # ------------------------------------------------------------------------------------------------------------------
    # Geolocation
    # ------------------------------------------------------------------------------------------------------------------

    def line_pixel_to_lonlat(self, lines, pixels):
        """ Interpolate the geolocation tie points (lines/pixels with increasing time) """
        interp_lat = LinearNDInterpolator(np.stack([self.tie_lines, self.tie_pixels], -1), self.tie_lat)
        interp_lon = LinearNDInterpolator(np.stack([self.tie_lines, self.tie_pixels], -1), self.tie_lon)
        points = np.stack([np.asarray(lines, float), np.asarray(pixels, float)], -1)
        return interp_lon(points), interp_lat(points)

    def shape_line_pixel_window(self, shape, buffer_pixels=200):
        """
        Window [first_line, last_line, first_pixel, last_pixel] (increasing time) of the image covering a shape. The tie
        points are given at the ellipsoid / a reference height, so a buffer is added for terrain height differences.
        """
        boundary = shape.exterior
        n = max(int(boundary.length / 0.002), 4)
        points = np.array([boundary.interpolate(i / n, normalized=True).coords[0] for i in range(n)])
        lonlat = np.stack([self.tie_lon, self.tie_lat], -1)
        lines = LinearNDInterpolator(lonlat, self.tie_lines)(points)
        pixels = LinearNDInterpolator(lonlat, self.tie_pixels)(points)
        valid = ~np.isnan(lines) & ~np.isnan(pixels)
        if not np.any(valid):
            if self.footprint is not None and not shape.intersects(self.footprint):
                raise ValueError('Area of interest does not overlap with ' + self.product_name)
            return [0, self.lines - 1, 0, self.pixels - 1]
        return [max(int(np.floor(np.min(lines[valid]))) - buffer_pixels, 0),
                min(int(np.ceil(np.max(lines[valid]))) + buffer_pixels, self.lines - 1),
                max(int(np.floor(np.min(pixels[valid]))) - buffer_pixels, 0),
                min(int(np.ceil(np.max(pixels[valid]))) + buffer_pixels, self.pixels - 1)]

    def heading(self, lat, lon):
        mid_time = self.az_first_time + self.lines / 2 * self.az_step
        v = np.array([np.interp(mid_time, self.orbit_time, self.orbit_velocity[:, i]) for i in range(3)])
        phi, lam = np.deg2rad(lat), np.deg2rad(lon)
        north = np.array([-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)])
        east = np.array([-np.sin(lam), np.cos(lam), 0])
        return float(np.rad2deg(np.arctan2(np.dot(v, east), np.dot(v, north))))

    # ------------------------------------------------------------------------------------------------------------------
    # Conversion to RIPPL metadata
    # ------------------------------------------------------------------------------------------------------------------

    def create_readfile(self, window=None):
        """
        Readfile of a window [first_line, last_line, first_pixel, last_pixel] (lines/pixels with increasing time). The
        window position is stored in 'First_line/First_pixel (w.r.t. tiff_image)', in increasing time order. The data
        reader converts this to the ordering of the imagery file.
        """
        if window is None:
            window = [0, self.lines - 1, 0, self.pixels - 1]
        first_line, last_line, first_pixel, last_pixel = [int(w) for w in window]
        lines = last_line - first_line + 1
        pixels = last_pixel - first_pixel + 1

        corner_lon, corner_lat = self.line_pixel_to_lonlat([first_line, first_line, last_line, last_line],
                                                           [first_pixel, last_pixel, last_pixel, first_pixel])
        center_lon, center_lat = self.line_pixel_to_lonlat([first_line + lines // 2], [first_pixel + pixels // 2])
        center_lon, center_lat = float(center_lon[0]), float(center_lat[0])
        first_time_str = self.time_string(self.az_first_time + first_line * self.az_step)
        range_time_ms = (self.ra_first_time + first_pixel * self.ra_step) * 1000
        mid_time_str = self.time_string(self.az_first_time + self.lines / 2 * self.az_step)
        dc = (self.dc_coefficients + [0.0, 0.0, 0.0])[:3]
        fm = (self.fm_coefficients + [0.0, 0.0, 0.0])[:3]

        readfile = collections.OrderedDict([
            ('Volume_file', os.path.basename(self.product_path)),
            ('Volume_ID', self.product_name),
            ('Volume_identifier', 'blank'),
            ('Volume_set_identifier', 'blank'),
            ('SAR_processor', self.satellite),
            ('Swath', 1),
            ('Pass', self.pass_direction),
            ('Look_direction', self.look_direction),
            ('Image_mode', self.beam),
            ('Polarisation', self.polarisation),
            ('Product type specifier', 'SLC'),
            ('Number_of_lines_swath', self.lines),
            ('Number_of_pixels_swath', self.pixels),
            ('Range_pixel_spacing', self.range_spacing),
            ('Azimuth_pixel_spacing', self.azimuth_pixel_spacing),
            ('Number_of_bursts', 1),
            ('Burst_number_index', 1),
            ('Radar_frequency (Hz)', self.center_frequency),
            ('Scene_identification', self.product_name),
            ('Sensor_platform_mission_identifer', self.satellite),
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
            ('DC_reference_azimuth_time', mid_time_str),
            ('DC_reference_range_time', self.dc_reference_time),
            ('Xtrack_f_DC_constant (Hz, early edge)', dc[0]),
            ('Xtrack_f_DC_linear (Hz/s, early edge)', dc[1]),
            ('Xtrack_f_DC_quadratic (Hz/s/s, early edge)', dc[2]),
            ('FM_reference_azimuth_time', mid_time_str),
            ('FM_reference_range_time', self.fm_reference_time),
            ('FM_polynomial_constant_coeff (Hz, early edge)', fm[0]),
            ('FM_polynomial_linear_coeff (Hz/s, early edge)', fm[1]),
            ('FM_polynomial_quadratic_coeff (Hz/s/s, early edge)', fm[2]),
            ('Doppler_demodulation', True),
            ('Calibration_beta0_constant', self.beta0),
            ('Datafile', self.data_file),
            ('Line_time_ordering', 'Increasing' if self.line_order_increasing else 'Decreasing'),
            ('Pixel_time_ordering', 'Increasing' if self.pixel_order_increasing else 'Decreasing'),
            ('Dataformat', 'tiff'),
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

    def create_orbit(self):
        orbit = Orbit()
        # Downlinked orbits are used as 'precise' for RADARSAT-2, as these are the best orbits in the product.
        orbit.create_orbit(t=[float(t) for t in self.orbit_time],
                           x=[float(x) for x in self.orbit_position[:, 0]],
                           y=[float(y) for y in self.orbit_position[:, 1]],
                           z=[float(z) for z in self.orbit_position[:, 2]],
                           v_x=[float(v) for v in self.orbit_velocity[:, 0]],
                           v_y=[float(v) for v in self.orbit_velocity[:, 1]],
                           v_z=[float(v) for v in self.orbit_velocity[:, 2]],
                           a_x=[], a_y=[], a_z=[],
                           date=self.date, satellite=self.satellite, type='precise')
        return orbit

    def create_slice(self, shape, buffer=0.0, buffer_pixels=200):
        """
        Create the RIPPL metadata (readfile, orbit and crop) of the part of the image that covers shape.

        :param shapely.geometry.Polygon shape: area of interest (lon/lat)
        :param float buffer: extra buffer in degrees (use for secondary images)
        :param int buffer_pixels: extra buffer in pixels, for terrain height differences w.r.t. the tie points
        :return: ImageProcessingData of the slice and the window [first_line, last_line, first_pixel, last_pixel]
        """
        aoi = shape.buffer(buffer) if buffer else shape
        window = self.shape_line_pixel_window(aoi, buffer_pixels=buffer_pixels)
        readfile = self.create_readfile(window)

        coordinates = CoordinateSystem()
        coordinates.load_readfile(readfile)
        coordinates.create_radar_coordinates([1, 1], [1, 1])
        coordinates.slice = True
        coordinates.first_line = 0
        coordinates.first_pixel = 0
        coordinates.shape = [window[1] - window[0] + 1, window[3] - window[2] + 1]
        crop = ProcessData('', 'crop', coordinates, polarisation=self.polarisation)
        # RADARSAT-2 SLC data are 16 bit integers, the same as Sentinel-1
        crop.add_process_image('crop', 'complex_int', coordinates.shape)

        slice = ImageProcessingData('')
        slice.add_readfile(readfile)
        slice.add_orbit(self.create_orbit())
        slice.create_header()
        slice.add_process(crop)
        return slice, window
