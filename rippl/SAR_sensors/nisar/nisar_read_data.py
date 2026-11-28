# Read the SLC data of a NISAR RSLC product (HDF5) and write a slice of a RIPPL data stack.
import logging
import os

import h5py
import numpy as np

from rippl.meta_data.image_data import ImageData
from rippl.meta_data.image_processing_data import ImageProcessingData


def nisar_read_data(h5_path, dataset_path, first_line, first_pixel, size, block_lines=2048):
    """ Read a window [first_line:first_line+size[0], first_pixel:first_pixel+size[1]] as complex64. """
    data = np.zeros(size, dtype=np.complex64)
    with h5py.File(h5_path, 'r') as f:
        dataset = f[dataset_path]
        # Read in blocks of lines to limit the memory use of the HDF5 decompression.
        for start in range(0, size[0], block_lines):
            end = min(start + block_lines, size[0])
            data[start:end, :] = dataset[first_line + start:first_line + end, first_pixel:first_pixel + size[1]]
    return data


def write_nisar_slice(input):
    """
    Write one NISAR slice (metadata and cropped data) to the data stack. Same input as write_sentinel_burst:
    [stack_folder, slice, slice_id, date, [no, n]]
    """

    stack_folder, slice, slice_id, date, [no, n] = input
    folder_date = date[:4] + date[5:7] + date[8:]
    logging.info('Loading from original NISAR RSLC, image ' + str(no + 1) + ' out of ' + str(n))

    folder = os.path.join(stack_folder, folder_date, folder_date + '_' + slice_id)
    pol = slice.readfiles['original'].json_dict['Polarisation']
    crop_key = [key for key in slice.processes['crop'].keys() if pol in key][0]
    crop_coor = slice.processes['crop'][crop_key].coordinates

    slice_json = os.path.join(folder, folder_date + '_' + slice_id + '.json')
    if not os.path.exists(folder):
        os.makedirs(folder)

    if os.path.exists(slice_json):
        # The slice already exists, possibly for a different polarisation.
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
    # Position of the crop in the HDF5 dataset: offset of the readfile window plus the offset of the crop within it.
    # Array row/column 0 of the crop is line first_line/pixel first_pixel (RIPPL radar coordinates are 0-based).
    first_line = int(readfile['First_line (w.r.t. tiff_image)']) + crop_coor.first_line
    first_pixel = int(readfile['First_pixel (w.r.t. tiff_image)']) + crop_coor.first_pixel
    data = nisar_read_data(readfile['Datafile'], readfile['Dataset'], first_line, first_pixel, [lines, pixels])

    data_file = np.memmap(slice_file, dtype=np.dtype([('re', np.float16), ('im', np.float16)]), shape=(lines, pixels),
                          mode='w+')
    data_file[:, :] = ImageData.complex2complex_short(data)
    data_file.flush()

    new_slice.save_json(json_path=slice_json)
    logging.info('Finished initialization of ' + slice_id + ' with polarisation ' + pol + ' at ' + date)
