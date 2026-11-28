'''
Offset tracking (speckle tracking / amplitude cross correlation) between a secondary and the reference image.

The geometric coregistration (orbits + DEM) is used as a first guess for the position of the secondary image. For every
processing block a regular grid of windows is placed in the reference image and the shift of the secondary image with
respect to the geometric first guess is measured by cross correlation of the amplitudes.

Remaining offsets after geometric coregistration can be caused by:
- Ionospheric delays, which cause range and azimuth shifts. These are much larger for L-band (NISAR) than for C-band
  (Sentinel-1), as the delay scales with the wavelength squared.
- Timing errors of the products or orbit errors.
- Ground motion, e.g. large deformation due to earthquakes, landslides or glaciers.

The results are not written as an image, but as a list of windows per processing block in the .json file of the
secondary image, under process_settings > offsets > block_<first_line>_<first_pixel>. Every window is stored as:
    [reference_line, reference_pixel, predicted_line, predicted_pixel, shift_line, shift_pixel, correlation, snr]
with the reference line/pixel the center of the window in the reference grid, the predicted line/pixel the position
in the secondary grid from the geometric coregistration and the shift the measured position minus the predicted one.

These offsets are used to fit a (polynomial) offset model, see InSAR_Processing.fit_offset_model, which is applied in
the geometric coregistration.
'''

import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import uniform_filter

from rippl.meta_data.process import Process
from rippl.meta_data.image_processing_data import ImageProcessingData
from rippl.orbit_geometry.coordinate_system import CoordinateSystem


class OffsetTracking(Process):

    def __init__(self, data_id='', polarisation='', in_coor=[], out_coor=[], window_size=(64, 64), search_range=(8, 8),
                 window_spacing=(256, 256), oversample=2, peak_oversample=16, min_correlation=0.1,
                 secondary_slc='secondary_slc', reference_slc='reference_slc', overwrite=False):
        """
        :param str polarisation: Polarisation used for the cross correlation
        :param CoordinateSystem in_coor: Coordinate system of the secondary image
        :param CoordinateSystem out_coor: Coordinate system of the reference image
        :param tuple window_size: Size of the correlation windows (lines, pixels)
        :param tuple search_range: Maximum shift that is searched w.r.t. the geometric first guess (lines, pixels)
        :param tuple window_spacing: Distance between the window centers (lines, pixels)
        :param int oversample: Oversampling factor of the complex data before the amplitude is computed. This prevents
                    aliasing of the amplitude, which has twice the bandwidth of the complex data.
        :param int peak_oversample: Oversampling of the correlation surface around the peak for sub-pixel accuracy
        :param float min_correlation: Windows with a lower correlation peak are not stored
        """

        # Output data information. This step has no output images, the results are stored in the .json file.
        self.output_info = dict()
        self.output_info['process_name'] = 'offset_tracking'
        self.output_info['image_type'] = 'secondary_slc'
        self.output_info['polarisation'] = polarisation
        self.output_info['data_id'] = data_id
        self.output_info['coor_type'] = 'out_coor'
        self.output_info['file_names'] = []
        self.output_info['data_types'] = []

        # Input data information
        self.input_info = dict()
        self.input_info['image_types'] = ['secondary_slc', 'reference_slc', 'secondary_slc', 'secondary_slc']
        self.input_info['process_names'] = ['crop', 'crop', 'geometric_coregistration', 'geometric_coregistration']
        self.input_info['file_names'] = ['crop', 'crop', 'coreg_lines', 'coreg_pixels']
        self.input_info['polarisations'] = [polarisation, polarisation, '', '']
        self.input_info['data_ids'] = [data_id, data_id, data_id, data_id]
        self.input_info['coor_types'] = ['in_coor', 'out_coor', 'out_coor', 'out_coor']
        self.input_info['in_coor_types'] = ['', '', '', '']
        self.input_info['aliases_processing'] = ['secondary', 'reference', 'coreg_lines', 'coreg_pixels']

        # Coordinate systems
        self.coordinate_systems = dict()
        self.coordinate_systems['out_coor'] = out_coor
        self.coordinate_systems['in_coor'] = in_coor

        # image data processing
        self.processing_images = dict()
        self.processing_images['secondary_slc'] = secondary_slc
        self.processing_images['reference_slc'] = reference_slc

        # Finally define whether we overwrite or not
        self.overwrite = overwrite
        self.settings = dict()
        self.settings['window_size'] = [int(w) for w in window_size]
        self.settings['search_range'] = [int(s) for s in search_range]
        self.settings['window_spacing'] = [int(s) for s in window_spacing]
        self.settings['oversample'] = int(oversample)
        self.settings['peak_oversample'] = int(peak_oversample)
        self.settings['min_correlation'] = float(min_correlation)
        # The secondary chunk should contain the search area around all windows.
        self.settings['in_coor'] = dict()
        self.settings['in_coor']['buffer'] = int(max(window_size) // 2 + max(search_range) + 10)
        self.settings['offsets'] = dict()

    def process_calculations(self):
        """
        Measure the shifts of a grid of windows in this processing block.
        """

        out_chunk = self.coordinate_systems['out_coor_chunk']
        in_chunk = self.coordinate_systems['in_coor_chunk']
        reference = self['reference']
        secondary = self['secondary']
        win = self.settings['window_size']
        search = self.settings['search_range']
        spacing = self.settings['window_spacing']

        # Window centers on a regular grid in absolute reference lines/pixels, so the grid is the same for all chunks.
        first_line, first_pixel = int(out_chunk.first_line), int(out_chunk.first_pixel)
        rows = self.grid_positions(first_line, reference.shape[0], spacing[0], win[0])
        cols = self.grid_positions(first_pixel, reference.shape[1], spacing[1], win[1])

        offsets = []
        for row in rows:
            for col in cols:
                ref_window = reference[row - win[0] // 2:row + win[0] // 2, col - win[1] // 2:col + win[1] // 2]
                if ref_window.shape != tuple(win) or np.mean(ref_window == 0) > 0.1:
                    continue

                # First guess from the geometric coregistration, in array coordinates of the secondary chunk.
                pred_line = float(self['coreg_lines'][row, col])
                pred_pixel = float(self['coreg_pixels'][row, col])
                if not np.isfinite(pred_line) or not np.isfinite(pred_pixel):
                    continue
                sec_row = int(np.round(pred_line - in_chunk.first_line))
                sec_col = int(np.round(pred_pixel - in_chunk.first_pixel))
                l0, l1 = sec_row - win[0] // 2 - search[0], sec_row + win[0] // 2 + search[0]
                p0, p1 = sec_col - win[1] // 2 - search[1], sec_col + win[1] // 2 + search[1]
                if l0 < 0 or p0 < 0 or l1 > secondary.shape[0] or p1 > secondary.shape[1]:
                    continue
                sec_window = secondary[l0:l1, p0:p1]
                if np.mean(sec_window == 0) > 0.1:
                    continue

                result = self.cross_correlate(ref_window, sec_window, search, self.settings['oversample'],
                                              self.settings['peak_oversample'])
                if result is None:
                    continue
                d_line, d_pixel, correlation, snr = result
                if correlation < self.settings['min_correlation']:
                    continue

                # Measured position minus the geometric prediction. The integer rounding of the prediction is included.
                shift_line = (sec_row + d_line) - (pred_line - in_chunk.first_line)
                shift_pixel = (sec_col + d_pixel) - (pred_pixel - in_chunk.first_pixel)
                offsets.append([first_line + row, first_pixel + col, pred_line, pred_pixel,
                                float(shift_line), float(shift_pixel), float(correlation), float(snr)])

        # Store the results of this block in the .json file of the secondary image.
        block_key = 'block_' + str(first_line) + '_' + str(first_pixel)
        self.process.settings.setdefault('offsets', dict())[block_key] = offsets

    @staticmethod
    def grid_positions(first, size, spacing, window):
        """ Window centers (array positions) of a regular grid with absolute positions that are multiples of spacing. """
        absolute = np.arange(int(np.ceil(first / spacing)) * spacing, first + size, spacing)
        positions = absolute - first
        return [int(p) for p in positions if p - window // 2 >= 0 and p + window // 2 <= size]

    @staticmethod
    def oversample_window(data, factor):
        """
        Oversample complex data with zero padding of the spectrum. The spectrum is first centered at zero frequency,
        using the phase of the lag-one autocorrelation, so it also works for data with a large Doppler centroid (NISAR)
        or a Doppler varying in time (Sentinel-1 TOPS) within the small window.
        """
        if factor <= 1:
            return data
        n0, n1 = data.shape
        f_az = np.angle(np.sum(data[1:, :] * np.conj(data[:-1, :]))) / (2 * np.pi)
        f_ra = np.angle(np.sum(data[:, 1:] * np.conj(data[:, :-1]))) / (2 * np.pi)
        demod = data * np.exp(-2j * np.pi * (f_az * np.arange(n0)[:, None] + f_ra * np.arange(n1)[None, :]))

        spectrum = np.fft.fftshift(np.fft.fft2(demod))
        padded = np.zeros((n0 * factor, n1 * factor), dtype=np.complex64)
        s0, s1 = (n0 * factor) // 2 - n0 // 2, (n1 * factor) // 2 - n1 // 2
        padded[s0:s0 + n0, s1:s1 + n1] = spectrum
        return np.fft.ifft2(np.fft.ifftshift(padded)) * factor ** 2

    @staticmethod
    def cross_correlate(ref_window, sec_window, search, oversample=2, peak_oversample=16):
        """
        Normalized cross correlation of the amplitudes. Returns the position of the reference window within the
        secondary window (relative to the center, so 0 means no shift), the correlation peak and the SNR.
        """
        a = np.abs(OffsetTracking.oversample_window(ref_window.astype(np.complex64), oversample))
        b = np.abs(OffsetTracking.oversample_window(sec_window.astype(np.complex64), oversample))
        a = a - np.mean(a)

        # Normalized cross correlation for all possible positions of a in b
        corr = fftconvolve(b, a[::-1, ::-1], mode='valid')
        n = a.size
        b_mean = uniform_filter(b, a.shape, mode='constant')
        b_sq = uniform_filter(b ** 2, a.shape, mode='constant')
        h0, h1 = a.shape[0] // 2, a.shape[1] // 2
        b_mean = b_mean[h0:h0 + corr.shape[0], h1:h1 + corr.shape[1]]
        b_sq = b_sq[h0:h0 + corr.shape[0], h1:h1 + corr.shape[1]]
        b_std = np.sqrt(np.maximum(b_sq - b_mean ** 2, 1e-20))
        ncc = corr / (n * b_std * np.std(a) + 1e-20)

        i, j = np.unravel_index(np.argmax(ncc), ncc.shape)
        if i == 0 or j == 0 or i == ncc.shape[0] - 1 or j == ncc.shape[1] - 1:
            return None     # Peak at the edge of the search area
        peak = ncc[i, j]
        snr = peak / (np.mean(np.abs(ncc)) + 1e-20)

        # Sub-pixel peak: oversample the correlation surface around the peak with FFT interpolation.
        k = 3
        if i - k >= 0 and j - k >= 0 and i + k + 1 <= ncc.shape[0] and j + k + 1 <= ncc.shape[1]:
            sub = ncc[i - k:i + k + 1, j - k:j + k + 1]
            m = sub.shape[0]
            spectrum = np.fft.fftshift(np.fft.fft2(sub))
            pad = np.zeros((m * peak_oversample, m * peak_oversample), dtype=complex)
            # Zero frequency is at index m // 2 of the shifted spectrum and at M // 2 of the padded one.
            s = (m * peak_oversample) // 2 - m // 2
            pad[s:s + m, s:s + m] = spectrum
            fine = np.real(np.fft.ifft2(np.fft.ifftshift(pad)))
            fi, fj = np.unravel_index(np.argmax(fine), fine.shape)
            di, dj = i - k + fi / peak_oversample, j - k + fj / peak_oversample
        else:
            di, dj = float(i), float(j)

        # Position in oversampled pixels w.r.t. a zero shift (center of the search area), back to original pixels
        d_line = (di - search[0] * oversample) / oversample
        d_pixel = (dj - search[1] * oversample) / oversample
        return d_line, d_pixel, float(peak), float(snr)


class OffsetModel(object):
    """
    Polynomial model of the offsets (shift in lines and pixels) as function of the reference line and pixel.

    The model is stored as a dict in the readfile of the secondary image ('Offset_model'), so it can be used by the
    geometric coregistration:
        {'degree': 1, 'line_center': .., 'line_scale': .., 'pixel_center': .., 'pixel_scale': ..,
         'shift_line_coefficients': [...], 'shift_pixel_coefficients': [...], 'number_of_windows': .., ...}
    """

    @staticmethod
    def design_matrix(lines, pixels, degree, model):
        x = (np.asarray(lines, dtype=float) - model['line_center']) / model['line_scale']
        y = (np.asarray(pixels, dtype=float) - model['pixel_center']) / model['pixel_scale']
        terms = [x ** i * y ** (d - i) for d in range(degree + 1) for i in range(d, -1, -1)]
        return np.stack([np.ravel(t) for t in terms], axis=-1)

    @staticmethod
    def fit(offsets, degree=1, min_correlation=0.2, min_snr=0.0, outlier_threshold=3.0, max_iterations=5,
            min_std=0.03):
        """
        Robust least squares fit of a polynomial through the window shifts.

        :param list offsets: list of windows [ref_line, ref_pixel, pred_line, pred_pixel, shift_line, shift_pixel,
                    correlation, snr], as stored by OffsetTracking
        :param int degree: degree of the polynomial (0 = constant shift, 1 = plane, 2 = quadratic)
        :param float outlier_threshold: windows with a residual larger than this number of times the (robust) standard
                    deviation are removed
        :param float min_std: lower limit of the standard deviation used for the outlier detection (pixels), about the
                    precision of the cross correlation. This prevents rejecting good windows if most shifts are equal.
        :return: model dict, or None if there are not enough windows
        """
        data = np.array(offsets, dtype=float).reshape(-1, 8)
        data = data[(data[:, 6] >= min_correlation) & (data[:, 7] >= min_snr)]
        n_terms = (degree + 1) * (degree + 2) // 2
        if data.shape[0] < max(3 * n_terms, 5):
            return None

        lines, pixels = data[:, 0], data[:, 1]
        model = {'degree': int(degree),
                 'line_center': float(np.mean(lines)), 'line_scale': float(max(np.ptp(lines) / 2, 1)),
                 'pixel_center': float(np.mean(pixels)), 'pixel_scale': float(max(np.ptp(pixels) / 2, 1))}
        A = OffsetModel.design_matrix(lines, pixels, degree, model)
        valid = np.ones(data.shape[0], dtype=bool)

        for iteration in range(max_iterations):
            coeff_line = np.linalg.lstsq(A[valid], data[valid, 4], rcond=None)[0]
            coeff_pixel = np.linalg.lstsq(A[valid], data[valid, 5], rcond=None)[0]
            res_line = data[:, 4] - A @ coeff_line
            res_pixel = data[:, 5] - A @ coeff_pixel
            # Robust standard deviation from the median absolute deviation
            std_line = max(1.4826 * np.median(np.abs(res_line[valid] - np.median(res_line[valid]))), min_std)
            std_pixel = max(1.4826 * np.median(np.abs(res_pixel[valid] - np.median(res_pixel[valid]))), min_std)
            # Compare with the median residual, so a fit pulled away by strong outliers does not reject the good windows
            new_valid = (np.abs(res_line - np.median(res_line[valid])) < outlier_threshold * std_line) & \
                        (np.abs(res_pixel - np.median(res_pixel[valid])) < outlier_threshold * std_pixel)
            if np.sum(new_valid) < max(3 * n_terms, 5) or np.array_equal(new_valid, valid):
                break
            valid = new_valid

        model['shift_line_coefficients'] = [float(c) for c in coeff_line]
        model['shift_pixel_coefficients'] = [float(c) for c in coeff_pixel]
        model['number_of_windows'] = int(data.shape[0])
        model['number_of_used_windows'] = int(np.sum(valid))
        model['residual_std_line'] = float(np.std(res_line[valid]))
        model['residual_std_pixel'] = float(np.std(res_pixel[valid]))
        model['mean_shift_line'] = float(np.mean(data[valid, 4]))
        model['mean_shift_pixel'] = float(np.mean(data[valid, 5]))
        return model

    @staticmethod
    def evaluate(model, lines, pixels):
        """ Shift in lines and pixels at the given reference lines/pixels (same shape as the input). """
        lines, pixels = np.asarray(lines, dtype=float), np.asarray(pixels, dtype=float)
        A = OffsetModel.design_matrix(lines, pixels, model['degree'], model)
        shape = np.broadcast(lines, pixels).shape
        return (A @ np.array(model['shift_line_coefficients'])).reshape(shape), \
               (A @ np.array(model['shift_pixel_coefficients'])).reshape(shape)
