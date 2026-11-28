'''
Goldstein phase filter for interferograms (Goldstein and Werner, 1998, Geophysical Research Letters 25(21)).

The interferogram is divided in overlapping windows. For every window the spectrum Z is multiplied with its own
smoothed amplitude spectrum to the power alpha:

    H = (S(|Z|) / max(S(|Z|))) ^ alpha,     Z_filtered = H * Z

with S a smoothing (boxcar) of the amplitude spectrum. Dominant fringe frequencies are amplified compared to the noise,
which gives clearer fringes and makes unwrapping more reliable. alpha = 0 means no filtering, alpha = 1 is strong
filtering. The filtered windows are combined using weighted overlap-add with a triangular (Bartlett) weight function,
which prevents edges between the windows.

Optionally the filter strength adapts to the coherence (Baran et al., 2003): alpha = 1 - coherence, so incoherent
areas are filtered stronger than coherent areas.

The filtered phase should only be used for visualisation and unwrapping, not for further quantitative analysis, as the
filter changes the phase noise statistics.
'''

import numpy as np
from scipy.ndimage import uniform_filter

from rippl.meta_data.process import Process
from rippl.meta_data.image_processing_data import ImageProcessingData
from rippl.orbit_geometry.coordinate_system import CoordinateSystem


class GoldsteinFilter(Process):

    def __init__(self, data_id='', polarisation='', out_coor=[], alpha=0.5, window_size=32, step=8,
                 spectrum_smoothing=3, coherence_adaptive=False, ifg='ifg', overwrite=False):
        """
        :param str polarisation: Polarisation of the interferogram
        :param CoordinateSystem out_coor: Coordinate system of the (multilooked) interferogram
        :param float alpha: Filter strength between 0 (no filter) and 1 (strong filter)
        :param int window_size: Size of the filter windows in pixels (power of 2 is fastest)
        :param int step: Distance between the windows. Smaller steps give smoother results, window_size / 4 is common.
        :param int spectrum_smoothing: Size of the boxcar filter applied to the amplitude spectrum
        :param bool coherence_adaptive: Use alpha = 1 - mean coherence of the window instead of a fixed alpha
        :param ImageProcessingData ifg: Interferogram
        """

        self.output_info = dict()
        self.output_info['process_name'] = 'goldstein_filter'
        self.output_info['image_type'] = 'ifg'
        self.output_info['polarisation'] = polarisation
        self.output_info['data_id'] = data_id
        self.output_info['coor_type'] = 'out_coor'
        self.output_info['file_names'] = ['interferogram_filtered']
        self.output_info['data_types'] = ['complex_real4']

        self.input_info = dict()
        self.input_info['image_types'] = ['ifg']
        self.input_info['process_names'] = ['interferogram']
        self.input_info['file_names'] = ['interferogram']
        self.input_info['polarisations'] = [polarisation]
        self.input_info['data_ids'] = [data_id]
        self.input_info['coor_types'] = ['out_coor']
        self.input_info['in_coor_types'] = ['']
        self.input_info['aliases_processing'] = ['interferogram']
        if coherence_adaptive:
            self.input_info['image_types'].append('ifg')
            self.input_info['process_names'].append('coherence')
            self.input_info['file_names'].append('coherence')
            self.input_info['polarisations'].append(polarisation)
            self.input_info['data_ids'].append(data_id)
            self.input_info['coor_types'].append('out_coor')
            self.input_info['in_coor_types'].append('')
            self.input_info['aliases_processing'].append('coherence')

        self.coordinate_systems = dict()
        self.coordinate_systems['out_coor'] = out_coor

        self.processing_images = dict()
        self.processing_images['ifg'] = ifg

        self.overwrite = overwrite
        self.settings = dict()
        self.settings['alpha'] = float(alpha)
        self.settings['window_size'] = int(window_size)
        self.settings['step'] = int(step)
        self.settings['spectrum_smoothing'] = int(spectrum_smoothing)
        self.settings['coherence_adaptive'] = bool(coherence_adaptive)

    def process_calculations(self):
        coherence = self['coherence'] if self.settings['coherence_adaptive'] else None
        self['interferogram_filtered'] = self.goldstein(
            self['interferogram'], alpha=self.settings['alpha'], window_size=self.settings['window_size'],
            step=self.settings['step'], spectrum_smoothing=self.settings['spectrum_smoothing'],
            coherence=coherence).astype(np.complex64)

    @staticmethod
    def goldstein(ifg, alpha=0.5, window_size=32, step=8, spectrum_smoothing=3, coherence=None, batch_rows=64):
        """
        Apply the Goldstein filter to a complex interferogram.

        :param np.ndarray ifg: complex interferogram (pixels without data should be 0)
        :param float alpha: filter strength, used if coherence is None
        :param np.ndarray coherence: coherence with the same shape as ifg. If given alpha = 1 - mean window coherence
        :return: filtered complex interferogram. The amplitude is the filtered amplitude, normalized so that the
                    amplitude of the input is preserved on average.
        """
        ifg = np.asarray(ifg, dtype=np.complex64)
        n0, n1 = ifg.shape
        w, half = window_size, window_size // 2

        # Pad the image so every pixel is covered by the same number of windows, also at the borders.
        pad = w
        padded = np.zeros((n0 + 2 * pad, n1 + 2 * pad), dtype=np.complex64)
        padded[pad:pad + n0, pad:pad + n1] = ifg
        if coherence is not None:
            coh_padded = np.zeros(padded.shape, dtype=np.float32)
            coh_padded[pad:pad + n0, pad:pad + n1] = np.nan_to_num(coherence)

        # Triangular weights for overlap-add
        tri = 1 - np.abs(np.arange(w) - (w - 1) / 2) / (w / 2)
        weight = np.outer(tri, tri).astype(np.float32)

        out = np.zeros(padded.shape, dtype=np.complex64)
        weight_sum = np.zeros(padded.shape, dtype=np.float32)
        starts_0 = np.arange(0, padded.shape[0] - w + 1, step)
        starts_1 = np.arange(0, padded.shape[1] - w + 1, step)

        # Process a number of window rows at a time to limit the memory use.
        for b in range(0, len(starts_0), batch_rows):
            rows = starts_0[b:b + batch_rows]
            windows = np.stack([np.stack([padded[r:r + w, c:c + w] for c in starts_1]) for r in rows])
            valid = np.any(windows != 0, axis=(2, 3))

            spectrum = np.fft.fft2(windows)
            amplitude = np.abs(spectrum)
            if spectrum_smoothing > 1:
                # Smooth the amplitude spectrum (wrapping around, the spectrum is periodic)
                amplitude = uniform_filter(amplitude, size=(1, 1, spectrum_smoothing, spectrum_smoothing),
                                           mode='wrap')
            amplitude /= (np.max(amplitude, axis=(2, 3), keepdims=True) + 1e-20)

            if coherence is not None:
                coh_windows = np.stack([np.stack([coh_padded[r:r + w, c:c + w] for c in starts_1]) for r in rows])
                window_alpha = np.clip(1 - np.mean(coh_windows, axis=(2, 3)), 0, 1)[:, :, None, None]
            else:
                window_alpha = alpha
            filtered = np.fft.ifft2(spectrum * amplitude ** window_alpha).astype(np.complex64)

            for i, r in enumerate(rows):
                for j, c in enumerate(starts_1):
                    if valid[i, j]:
                        out[r:r + w, c:c + w] += filtered[i, j] * weight
                        weight_sum[r:r + w, c:c + w] += weight

        out = out[pad:pad + n0, pad:pad + n1] / np.maximum(weight_sum[pad:pad + n0, pad:pad + n1], 1e-20)
        out[ifg == 0] = 0

        # Keep the amplitude level of the input interferogram
        scale = np.mean(np.abs(ifg[ifg != 0])) / (np.mean(np.abs(out[ifg != 0])) + 1e-20) if np.any(ifg != 0) else 1
        return out * scale
