'''
Create a RIPPL data stack from NISAR RSLC products in the radar database.

A NISAR frame covers about 240 x 240 km, so only the part covering the area of interest is written to the stack. Every
date gets one slice named after the track and frame (slice_tTTT_fFFF). Secondary images are cropped with an extra
buffer, so they cover the reference area completely after coregistration.

Folder structure of the stack (same as for Sentinel-1):
    <stack>/<YYYYMMDD>/<YYYYMMDD>_slice_tTTT_fFFF/<YYYYMMDD>_slice_tTTT_fFFF.json
                                                 /<YYYYMMDD>_slice_tTTT_fFFF_crop_HH@radar_<YYYYMMDD>.raw
'''

import datetime
import glob
import logging
import os
from multiprocessing import get_context

from shapely.geometry import Polygon

from rippl.SAR_sensors.nisar.nisar_image_download import DownloadNisar
from rippl.SAR_sensors.nisar.nisar_read_metadata import NisarRslcMetadata
from rippl.SAR_sensors.nisar.nisar_read_data import write_nisar_slice
from rippl.meta_data.stack import Stack
from rippl.user_settings import UserSettings


class NisarStack(Stack):

    def __init__(self, data_stack_folder='', data_stack_name=''):

        self.settings = UserSettings()
        self.settings.load_settings()

        if not data_stack_folder:
            if not data_stack_name:
                raise NotADirectoryError('The data_stack name is empty, so directory cannot be created!')
            data_stack_folder = os.path.join(self.settings.settings['paths']['radar_data_stacks'],
                                             self.settings.settings['path_names']['SAR']['NISAR'], data_stack_name)
        if not os.path.exists(data_stack_folder):
            os.makedirs(data_stack_folder)

        Stack.__init__(self, data_stack_folder)

    def download_nisar_data(self, start_date='', end_date='', date='', dates='', time_window='', start_dates='',
                            end_dates='', track='', frame='', polarisation='', orbit_direction='', range_bandwidth='',
                            production_configuration='', shapefile='', radar_database_folder='', n_processes=2):
        """ Search and download NISAR RSLC data from ASF. The orbits are part of the products. """

        if not isinstance(shapefile, Polygon):
            raise TypeError('shapefile should be a shapely Polygon!')

        download = DownloadNisar(start_date=start_date, end_date=end_date, start_dates=start_dates,
                                 end_dates=end_dates, date=date, dates=dates, time_window=time_window,
                                 shape=shapefile, track=track, frame=frame, polarisation=polarisation,
                                 orbit_direction=orbit_direction, range_bandwidth=range_bandwidth,
                                 production_configuration=production_configuration, n_processes=n_processes)
        download.nisar_search_ASF()
        download.summarize_search_results(plot=False, plot_cartopy=False)
        download.nisar_download_ASF(database_folder=radar_database_folder)
        return download

    def find_nisar_images(self, database_folder, track, frame, start_dates, end_dates):
        """ Find the RSLC products in the database for one track/frame within the date windows. """
        pattern = os.path.join(database_folder, 'nisar_*_t' + str(track).zfill(3), 'RSLC_*', '*', 'NISAR_*_RSLC_*.h5')
        images = []
        for path in sorted(glob.glob(pattern)):
            parts = os.path.basename(path).split('_')
            if int(parts[5]) != int(track) or (frame and int(parts[7]) != int(frame)):
                continue
            start = datetime.datetime.strptime(parts[11], '%Y%m%dT%H%M%S')
            if any(s <= start <= e for s, e in zip(start_dates, end_dates)):
                images.append(path)
        return images

    def create_nisar_stack(self, shapefile=None, track_no=None, frame_no=None, start_date='', end_date='', date='',
                           dates='', time_window='', start_dates='', end_dates='', reference_date='',
                           polarisation='HH', frequency='A', secondary_buffer=0.05, min_height=None, max_height=None,
                           database_folder='', cores=2):
        """
        Create a data stack from downloaded NISAR RSLC products.

        :param Polygon shapefile: area of interest
        :param int track_no: NISAR track
        :param int frame_no: NISAR frame
        :param datetime reference_date: date of the reference image
        :param polarisation: polarisation(s), e.g. 'HH' or ['HH', 'HV']
        :param str frequency: 'A' (main band) or 'B' (5 MHz side band)
        :param float secondary_buffer: extra crop around the area of interest for secondary images (degrees)
        :param float min_height: expected minimum terrain height (m). Together with max_height this gives a tighter crop.
        :param float max_height: expected maximum terrain height (m)
        """

        if isinstance(polarisation, str):
            polarisation = [polarisation]
        if not isinstance(shapefile, Polygon):
            raise TypeError('shapefile should be a shapely Polygon!')
        if not track_no:
            raise ValueError('track_no is missing!')
        if not database_folder:
            database_folder = os.path.join(self.settings.settings['paths']['radar_database'],
                                           self.settings.settings['path_names']['SAR']['NISAR'])

        start_dates, end_dates = DownloadNisar._parse_date_windows(
            start_date=start_date, end_date=end_date, start_dates=start_dates, end_dates=end_dates, date=date,
            dates=dates, time_window=time_window)
        if isinstance(reference_date, datetime.datetime):
            reference_date = reference_date.strftime('%Y-%m-%d')

        images = self.find_nisar_images(database_folder, track_no, frame_no, start_dates, end_dates)
        if not images:
            logging.info('No NISAR images found in ' + database_folder + '. Aborting')
            return
        logging.info('Selected images:')
        for image in images:
            logging.info('    ' + os.path.basename(image))

        # The reference slice information is shared by all polarisations.
        existing_reference = self.read_reference_slice_list()
        slice_id = 'slice_t' + str(track_no).zfill(3) + '_f' + str(frame_no).zfill(3)

        for pol in polarisation:
            slice_dat = []
            for path in images:
                meta = NisarRslcMetadata(path, polarisation=pol, frequency=frequency)
                if not reference_date:
                    reference_date = meta.date
                is_reference = meta.date == reference_date
                slice, window = meta.create_slice(shapefile, buffer=0 if is_reference else secondary_buffer,
                                                  min_height=min_height, max_height=max_height)
                logging.info('%s %s: lines %s-%s, pixels %s-%s of the frame', meta.date, pol, *window)

                if is_reference and slice_id not in self.reference_slice_id:
                    readfile = slice.readfiles['original']
                    self.reference_slice_id.append(slice_id)
                    self.reference_slice_date.append(meta.date)
                    self.reference_slice_datetime.append(readfile.json_dict['Orig_first_pixel_azimuth_time (UTC)'])
                    self.reference_slice_azimuth_seconds.append(readfile.orig_az_first_pix_time)
                    self.reference_slice_range_seconds.append(readfile.orig_ra_first_pix_time)
                slice_dat.append([self.data_stack_folder, slice, slice_id, meta.date])

            if reference_date not in [d[3] for d in slice_dat] and not existing_reference:
                raise ValueError('Reference date ' + reference_date + ' is not one of the selected images.')

            jobs = [d + [[no, len(slice_dat)]] for no, d in enumerate(slice_dat)]
            if cores > 1 and len(jobs) > 1:
                with get_context('spawn').Pool(processes=min(cores, len(jobs)), maxtasksperchild=1) as pool:
                    pool.map(write_nisar_slice, jobs)
            else:
                for job in jobs:
                    write_nisar_slice(job)

        self.write_reference_slice_list()

