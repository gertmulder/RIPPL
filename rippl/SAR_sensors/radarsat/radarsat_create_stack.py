'''
Create a RIPPL data stack from RADARSAT-2 SLC products in the radar database.

Only the part of the images that covers the area of interest is written to the stack. Every date gets one slice named
after the track and beam (slice_tTTT_<beam>). Secondary images are cropped with an extra buffer, so they cover the
reference area completely after coregistration.

Database structure (see radarsat_image_download.py):
    <radar_database>/radarsat2/rs2_<asc|dsc>_tTTT/slc_<pol>/<YYYYMMDD>/RS2_..._<YYYYMMDD>_<HHMMSS>_<pol>_SLC.zip
'''

import datetime
import glob
import logging
import os
from multiprocessing import get_context

from shapely.geometry import Polygon

from rippl.SAR_sensors.radarsat.radarsat_image_download import DownloadRadarsat
from rippl.SAR_sensors.radarsat.radarsat_read_metadata import RadarsatSlcMetadata
from rippl.SAR_sensors.radarsat.radarsat_read_data import write_radarsat_slice
from rippl.meta_data.stack import Stack
from rippl.user_settings import UserSettings


class RadarsatStack(Stack):

    def __init__(self, data_stack_folder='', data_stack_name=''):

        self.settings = UserSettings()
        self.settings.load_settings()

        if not data_stack_folder:
            if not data_stack_name:
                raise NotADirectoryError('The data_stack name is empty, so directory cannot be created!')
            data_stack_folder = os.path.join(self.settings.settings['paths']['radar_data_stacks'],
                                             self.settings.settings['path_names']['SAR']['RADARSAT-2'],
                                             data_stack_name)
        if not os.path.exists(data_stack_folder):
            os.makedirs(data_stack_folder)

        Stack.__init__(self, data_stack_folder)

    def download_radarsat_data(self, start_date='', end_date='', date='', dates='', time_window='', start_dates='',
                               end_dates='', track='', polarisation='', orbit_direction='', shapefile='',
                               radar_database_folder='', n_processes=1):
        """ Search and download RADARSAT-2 SLC data from the Satellietdataportaal (account needed). """
        if not isinstance(shapefile, Polygon):
            raise TypeError('shapefile should be a shapely Polygon!')
        download = DownloadRadarsat(start_date=start_date, end_date=end_date, start_dates=start_dates,
                                    end_dates=end_dates, date=date, dates=dates, time_window=time_window,
                                    shape=shapefile, track=track, polarisation=polarisation,
                                    orbit_direction=orbit_direction, n_processes=n_processes)
        download.radarsat_search_SDP()
        download.summarize_search_results(plot=False, plot_cartopy=False)
        download.radarsat_download_FTP(database_folder=radar_database_folder)
        return download

    @staticmethod
    def find_radarsat_images(database_folder, track, polarisation, start_dates, end_dates, orbit_direction=''):
        """ Find the RADARSAT-2 SLC products in the database for one track within the date windows. """
        direction = {'ascending': 'asc', 'descending': 'dsc'}.get(
            DownloadRadarsat.normalize_orbit_direction(orbit_direction), '*')
        pattern = os.path.join(database_folder, 'rs2_' + direction + '_t' + str(track).zfill(3), 'slc_*', '*',
                               'RS2_*_SLC.zip')
        images = []
        for path in sorted(glob.glob(pattern)):
            name = os.path.basename(path)
            if '_' + polarisation not in name:
                continue
            date_str = [p for p in name.split('_') if len(p) == 8 and p.isdigit()][0]
            date = datetime.datetime.strptime(date_str, '%Y%m%d')
            if any(s <= date <= e for s, e in zip(start_dates, end_dates)):
                images.append(path)
        return images

    def create_radarsat_stack(self, shapefile=None, track_no=None, start_date='', end_date='', date='', dates='',
                              time_window='', start_dates='', end_dates='', reference_date='', polarisation='HH',
                              orbit_direction='', secondary_buffer=0.02, database_folder='', cores=2):
        """
        Create a data stack from downloaded RADARSAT-2 SLC products.

        :param Polygon shapefile: area of interest
        :param int track_no: RADARSAT-2 relative orbit (track)
        :param datetime reference_date: date of the reference image
        :param polarisation: polarisation(s), e.g. 'HH'
        :param float secondary_buffer: extra crop around the area of interest for secondary images (degrees)
        """
        if isinstance(polarisation, str):
            polarisation = [polarisation]
        if not isinstance(shapefile, Polygon):
            raise TypeError('shapefile should be a shapely Polygon!')
        if not track_no:
            raise ValueError('track_no is missing!')
        if not database_folder:
            database_folder = os.path.join(self.settings.settings['paths']['radar_database'],
                                           self.settings.settings['path_names']['SAR']['RADARSAT-2'])

        start_dates, end_dates = DownloadRadarsat._parse_date_windows(
            start_date=start_date, end_date=end_date, start_dates=start_dates, end_dates=end_dates, date=date,
            dates=dates, time_window=time_window)
        if isinstance(reference_date, datetime.datetime):
            reference_date = reference_date.strftime('%Y-%m-%d')

        self.read_reference_slice_list()
        for pol in polarisation:
            images = self.find_radarsat_images(database_folder, track_no, pol, start_dates, end_dates,
                                               orbit_direction)
            if not images:
                logging.info('No RADARSAT-2 images found in ' + database_folder + '. Aborting')
                return
            logging.info('Selected images:')
            for image in images:
                logging.info('    ' + os.path.basename(image))

            slice_dat = []
            for path in images:
                meta = RadarsatSlcMetadata(path, polarisation=pol)
                slice_id = 'slice_t' + str(track_no).zfill(3) + '_' + meta.beam
                if not reference_date:
                    reference_date = meta.date
                is_reference = meta.date == reference_date
                slice, window = meta.create_slice(shapefile, buffer=0 if is_reference else secondary_buffer)
                logging.info('%s %s: lines %s-%s, pixels %s-%s of the image', meta.date, pol, *window)

                if is_reference and slice_id not in self.reference_slice_id:
                    readfile = slice.readfiles['original']
                    self.reference_slice_id.append(slice_id)
                    self.reference_slice_date.append(meta.date)
                    self.reference_slice_datetime.append(readfile.json_dict['Orig_first_pixel_azimuth_time (UTC)'])
                    self.reference_slice_azimuth_seconds.append(readfile.orig_az_first_pix_time)
                    self.reference_slice_range_seconds.append(readfile.orig_ra_first_pix_time)
                slice_dat.append([self.data_stack_folder, slice, slice_id, meta.date])

            if reference_date not in [d[3] for d in slice_dat] and not self.reference_slice_id:
                raise ValueError('Reference date ' + reference_date + ' is not one of the selected images.')

            jobs = [d + [[no, len(slice_dat)]] for no, d in enumerate(slice_dat)]
            if cores > 1 and len(jobs) > 1:
                with get_context('spawn').Pool(processes=min(cores, len(jobs)), maxtasksperchild=1) as pool:
                    pool.map(write_radarsat_slice, jobs)
            else:
                for job in jobs:
                    write_radarsat_slice(job)

        self.write_reference_slice_list()
