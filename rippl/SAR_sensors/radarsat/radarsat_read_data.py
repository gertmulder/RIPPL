# Read the SLC data of a RADARSAT-2 product (GeoTIFF with 2 int16 bands, real and imaginary) and write a slice of a
# RIPPL data stack.
import logging
import os

import numpy as np
from osgeo import gdal

from rippl.meta_data.image_processing_data import ImageProcessingData


def radarsat_read_data(data_file, first_line, first_pixel, size, lines_total, pixels_total, line_increasing=True,
                       pixel_increasing=True):
    """
    Read a window in RIPPL line/pixel coordinates (increasing azimuth/range time) from the imagery file and return it
    as complex int16 pairs. If the file is stored with decreasing times the window is mirrored and the data flipped.
    """
    gdal.UseExceptions()
    file_line = first_line if line_increasing else lines_total - first_line - size[0]
    file_pixel = first_pixel if pixel_increasing else pixels_total - first_pixel - size[1]

    dataset = gdal.Open(data_file, gdal.GA_ReadOnly)
    data = np.zeros(size, dtype=np.dtype([('re', np.int16), ('im', np.int16)]))
    if dataset.RasterCount >= 2:
        data['re'] = dataset.GetRasterBand(1).ReadAsArray(int(file_pixel), int(file_line), int(size[1]), int(size[0]))
        data['im'] = dataset.GetRasterBand(2).ReadAsArray(int(file_pixel), int(file_line), int(size[1]), int(size[0]))
    else:
        # Single band complex int16 (CInt16)
        values = dataset.GetRasterBand(1).ReadAsArray(int(file_pixel), int(file_line), int(size[1]), int(size[0]))
        data['re'] = np.real(values)
        data['im'] = np.imag(values)
    del dataset

    if not line_increasing:
        data = data[::-1, :]
    if not pixel_increasing:
        data = data[:, ::-1]
    return data


def write_radarsat_slice(input):
    """
    Write one RADARSAT-2 slice (metadata and cropped data) to the data stack.
    Input: [stack_folder, slice, slice_id, date, [no, n]]
    """
    stack_folder, slice, slice_id, date, [no, n] = input
    folder_date = date[:4] + date[5:7] + date[8:]
    logging.info('Loading from original RADARSAT-2 SLC, image ' + str(no + 1) + ' out of ' + str(n))

    folder = os.path.join(stack_folder, folder_date, folder_date + '_' + slice_id)
    pol = slice.readfiles['original'].json_dict['Polarisation']
    crop_key = [key for key in slice.processes['crop'].keys() if pol in key][0]
    crop_coor = slice.processes['crop'][crop_key].coordinates

    slice_json = os.path.join(folder, folder_date + '_' + slice_id + '.json')
    if not os.path.exists(folder):
        os.makedirs(folder)

    if os.path.exists(slice_json):
        new_slice = ImageProcessingData(os.path.dirname(slice_json))
        if pol not in new_slice.readfiles['original'].json_dict['Polarisation'].split(','):
            new_slice.readfiles['original'].json_dict['Polarisation'] += (',' + pol)
        new_slice.add_process(slice.processes['crop'][crop_key])
    else:
        new_slice = slice

    crop_image = new_slice.processes['crop'][crop_key].images['crop']
    crop_image.folder = folder
    crop_image.create_file_name()
    crop_image.json_dict['file_name'] = crop_image.file_name
    slice_file = crop_image.file_path

    if os.path.exists(slice_json) and os.path.exists(slice_file):
        logging.info('Image already loaded. Skipping image ' + slice_id + ' with polarisation ' + pol + ' at ' + date)
        return

    readfile = slice.readfiles['original'].json_dict
    lines, pixels = crop_coor.shape
    # Array row/column 0 of the crop is line first_line/pixel first_pixel (0-based, increasing time)
    first_line = int(readfile['First_line (w.r.t. tiff_image)']) + crop_coor.first_line
    first_pixel = int(readfile['First_pixel (w.r.t. tiff_image)']) + crop_coor.first_pixel
    data = radarsat_read_data(readfile['Datafile'], first_line, first_pixel, [lines, pixels],
                              readfile['Number_of_lines_swath'], readfile['Number_of_pixels_swath'],
                              readfile['Line_time_ordering'] == 'Increasing',
                              readfile['Pixel_time_ordering'] == 'Increasing')

    data_file = np.memmap(slice_file, dtype=np.dtype([('re', np.int16), ('im', np.int16)]), shape=(lines, pixels),
                          mode='w+')
    data_file[:, :] = data
    data_file.flush()

    new_slice.save_json(json_path=slice_json)
    logging.info('Finished initialization of ' + slice_id + ' with polarisation ' + pol + ' at ' + date)
