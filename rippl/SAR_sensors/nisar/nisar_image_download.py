# Search and download NISAR L-band RSLC (Range Doppler Single Look Complex) products from ASF.
import datetime
import logging
import os

import requests
import shapely.geometry

from rippl.SAR_sensors.sar_image_download import DownloadSar, stream_response_to_file, run_parallel_downloads

"""
# Test
import datetime
from rippl.SAR_sensors.nisar.nisar_image_download import DownloadNisar

# Area around Kilauea, Hawaii
shape = [[-155.4, 19.2], [-154.8, 19.2], [-154.8, 19.6], [-155.4, 19.6], [-155.4, 19.2]]
start = datetime.datetime(year=2026, month=11, day=1)
end = datetime.datetime(year=2026, month=11, day=28)

self = DownloadNisar(start_date=start, end_date=end, shape=shape, orbit_direction='ASC', track=151, n_processes=2)
self.nisar_search_ASF()
self.summarize_search_results()
self.nisar_download_ASF()
"""

EDL_HOST = 'urs.earthdata.nasa.gov'

# The same acquisition can be published in several collections. Keep the most mature version.
COLLECTION_PRIORITY = ['NISAR_L1_RSLC_V1', 'NISAR_L1_RSLC_PROVISIONAL_V1', 'NISAR_L1_RSLC_BETA_V1', 'NISAR_UR_L1']


class EarthdataSession(requests.Session):
    """ Session that keeps the EarthData credentials when it is redirected to the EarthData login, and drops them
    for all other hosts (e.g. the S3 bucket the data is finally served from). """

    def rebuild_auth(self, prepared_request, response):
        if requests.utils.urlparse(prepared_request.url).hostname != EDL_HOST:
            prepared_request.headers.pop('Authorization', None)


class NisarASFDownloader(object):
    """ Download one NISAR product from the ASF Earthdata cloud. """

    def __init__(self, username, password):
        self.username = username
        self.password = password

    def __call__(self, download_data):
        [product_name, url, size_bytes, file_path, pos] = download_data

        session = EarthdataSession()
        session.auth = (self.username, self.password)
        response = session.get(url, stream=True, timeout=120)
        response.raise_for_status()
        stream_response_to_file(response, file_path, position=pos or 1)

        if size_bytes and os.path.getsize(file_path) != size_bytes:
            os.remove(file_path)
            raise IOError('Download of ' + product_name + ' is incomplete. Please run the download again.')


class DownloadNisar(DownloadSar):
    """
    Search and download NISAR RSLC data from ASF. An EarthData account is needed for the download.

    Extra search options compared to the other sensors:
    frame                       > NISAR frame number (track/frame are fixed over the mission)
    production_configuration    > 'PR' (standard production), 'UR' (urgent response) or '' for both. If both are used
                                  duplicate acquisitions are removed, keeping the most mature (validated) product.
    polarisation                > e.g. 'HH' or 'HV'. Selects products that have this polarisation in the main band.
    range_bandwidth             > e.g. '20+5' or '40+5' (MHz, main + side band). One acquisition can be delivered as
                                  products with different bandwidths, use this to select only one of them.
    """

    sensor_name = 'NISAR'

    def __init__(self, start_date='', end_date='', start_dates='', end_dates='', date='', dates='', time_window='',
                 shape='', track='', frame='', polarisation='', orbit_direction='', production_configuration='',
                 range_bandwidth='',
                 max_num_products=1000, n_processes=1):

        super().__init__(
            start_date=start_date, end_date=end_date, start_dates=start_dates, end_dates=end_dates,
            date=date, dates=dates, time_window=time_window, shape=shape, track=track,
            polarisation=polarisation, orbit_direction=orbit_direction, product='RSLC',
            max_num_products=max_num_products, n_processes=n_processes)

        self.frame = str(frame) if frame != '' and frame is not None else ''
        if production_configuration not in ['PR', 'UR', '']:
            raise ValueError('production_configuration should be PR, UR or left empty')
        self.production_configuration = production_configuration
        self.range_bandwidth = range_bandwidth

        self.frames = []
        self.collections = []
        self.urls = []
        self.range_bandwidths = []

    def reset_search_results(self):
        super().reset_search_results()
        self.collections = []
        self.urls = []
        self.range_bandwidths = []

    def search_params_ASF(self, start, end):
        params = {
            'dataset': 'NISAR',
            'processingLevel': self.product,
            'intersectsWith': 'POLYGON(' + self.shape_string + ')',
            'start': start.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'end': end.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'maxResults': self.max_num_products,
            'output': 'geojson',
        }
        if self.orbit_direction:
            params['flightDirection'] = self.orbit_direction.upper()
        if self.track:
            params['relativeOrbit'] = self.track
        if self.frame:
            params['frame'] = self.frame
        if self.production_configuration:
            params['productionConfiguration'] = self.production_configuration
        return params

    def nisar_search_ASF(self):
        """ Search for NISAR RSLC products. (The ASF search itself does not need a login.) """

        self.reset_search_results()

        features = []
        for start, end in zip(self.start_dates, self.end_dates):
            try:
                r = requests.get('https://api.daac.asf.alaska.edu/services/search/param',
                                 params=self.search_params_ASF(start, end), timeout=120)
                r.raise_for_status()
            except Exception as e:
                raise ConnectionError('Not possible to connect to ASF server. ' + str(e))
            features.extend(r.json().get('features', []))

        for feature in self.remove_duplicates(features):
            p = feature['properties']
            main_pols = p.get('mainBandPolarization') or []
            bandwidth = ','.join(p.get('rangeBandwidth') or [])
            if self.polarisation and self.polarisation not in main_pols:
                continue
            if self.range_bandwidth and self.range_bandwidth != bandwidth:
                continue

            self.products.append(feature)
            self.product_names.append(p['sceneName'])
            self.footprints.append(shapely.geometry.shape(feature['geometry']))
            self.tracks.append(int(p['pathNumber']))
            self.frames.append(int(p['frameNumber']))
            self.orbit_directions.append(p['flightDirection'])
            self.ids.append(p['fileID'])
            self.urls.append(p['url'])
            self.collections.append(p.get('collectionName', ''))
            self.range_bandwidths.append(bandwidth)
            self.polarisations.append(''.join(main_pols))
            self.dates.append(datetime.datetime.strptime(p['startTime'][:19], '%Y-%m-%dT%H:%M:%S'))
            size = (p.get('bytes') or {}).get(p.get('fileName'), {}).get('bytes')
            self.sizes.append(int(size) if size else None)

        if len(self.dates) == 0:
            logging.info('No NISAR images found!')

    @staticmethod
    def remove_duplicates(features):
        """ Keep one product per acquisition (track, frame, start time, range bandwidth), preferring the most mature
        collection. One acquisition can be split in products with a different range bandwidth (e.g. 20+5 and 40+5
        MHz), these are different products and both are kept. """
        def priority(feature):
            collection = feature['properties'].get('collectionName', '')
            return COLLECTION_PRIORITY.index(collection) if collection in COLLECTION_PRIORITY else \
                len(COLLECTION_PRIORITY)

        best = {}
        for feature in features:
            p = feature['properties']
            key = (p['pathNumber'], p['frameNumber'], p['startTime'][:19], tuple(p.get('rangeBandwidth') or []))
            if key not in best or priority(feature) < priority(best[key]):
                best[key] = feature
        return sorted(best.values(), key=lambda f: f['properties']['startTime'])

    def nisar_download_ASF(self, database_folder='', username='', password=''):
        """ Download the products found by nisar_search_ASF. Files that are already complete are skipped. """

        if not username or not password:
            username, password = self.get_account_credentials('EarthData', username, password)
        if not database_folder:
            database_folder = self.get_radar_database_folder('NISAR')
        os.makedirs(database_folder, exist_ok=True)

        if not self.products:
            raise FileNotFoundError('No images found!')

        download_dat = []
        pos = 0
        for product_name, url, date, track, polarisation, direction, size in zip(
                self.product_names, self.urls, self.dates, self.tracks, self.polarisations, self.orbit_directions,
                self.sizes):
            file_path = DownloadNisar.find_database_folder(database_folder, product_name, date, track,
                                                           polarisation, direction)
            if os.path.exists(file_path) and (not size or os.path.getsize(file_path) == size):
                continue
            download_dat.append([product_name, url, size, file_path, pos])
            pos += 1

        total_gb = sum(d[2] or 0 for d in download_dat) / 1024 ** 3
        logging.info('Downloading %s NISAR product(s), %.1f GB in total', len(download_dat), total_gb)
        run_parallel_downloads(NisarASFDownloader(username, password), download_dat, n_processes=self.n_processes)

    def _format_product_label(self, index: int) -> str:
        size = self.sizes[index]
        size_str = ' (%.1f GB)' % (size / 1024 ** 3) if size else ''
        return '%s [frame %s, %s MHz, %s]%s' % (self.product_names[index], self.frames[index],
                                                self.range_bandwidths[index], self.collections[index], size_str)

    @staticmethod
    def find_database_folder(database_folder, product_name, date, track, polarisation, direction):
        # <database>/nisar_<asc|dsc>_tXXX/RSLC_<pol>/<YYYYMMDD>/<product>.h5
        return DownloadSar.ensure_database_path(
            database_folder=database_folder,
            sensor_prefix='nisar',
            date=date,
            track=track,
            polarisation=polarisation,
            direction=direction,
            type_name='RSLC',
            product_name=product_name,
            extension='.h5')
