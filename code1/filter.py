"""Adaptive denoising along time (axis 0), independently for each CSI bin."""

import numpy as np
import pywt
from scipy.ndimage import median_filter, uniform_filter1d


def med_exp_filter(signal_series, med_window=5, alpha=0.8):
    signal = np.ascontiguousarray(signal_series, dtype=float)
    size = med_window if signal.ndim == 1 else (med_window, 1)
    output = median_filter(signal, size=size, mode="nearest")
    for i in range(1, len(output)):
        output[i] = alpha * output[i] + (1 - alpha) * output[i - 1]
    return output


def wavelet_filter(signal_series, wavelet_base="db2", level=2):
    """Mallat decomposition and per-channel VisuShrink soft thresholding."""
    wavelet = pywt.Wavelet(wavelet_base)
    level = min(level, pywt.dwt_max_level(len(signal_series), wavelet.dec_len))
    if level == 0:
        return signal_series.copy()
    coeffs = pywt.wavedec(signal_series, wavelet, level=level, axis=0)
    sigma = np.median(np.abs(coeffs[-1]), axis=0) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(signal_series)))
    # A zero threshold passes the detail coefficients through without division.
    for i, detail in enumerate(coeffs[1:], 1):
        coeffs[i] = np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0)
    reconstructed = pywt.waverec(coeffs, wavelet, axis=0)[:len(signal_series)]
    return np.where(threshold == 0, signal_series, reconstructed)


def wiener_filter(signal_series, window):
    local_mean = uniform_filter1d(signal_series, window, axis=0, mode="nearest")
    local_square_mean = uniform_filter1d(signal_series ** 2, window, axis=0, mode="nearest")
    local_var = np.maximum(local_square_mean - local_mean ** 2, 0)
    noise_var = local_var.mean(axis=0)
    gain = np.divide(
        np.maximum(local_var - noise_var, 0), local_var,
        out=np.zeros_like(local_var), where=local_var > 0,
    )
    return local_mean + gain * (signal_series - local_mean)


def optimal_multi_modal_filter(amp_data, noise_analysis_results):
    """Batch carriers with the same adaptive median width for the amplitude cascade."""
    snr = np.asarray(noise_analysis_results.get("snr_array", np.zeros(amp_data.shape[1])))
    pulse = np.asarray(noise_analysis_results.get("pulse_ratio", np.zeros(amp_data.shape[1])))
    widths = np.select([pulse > 0.005, pulse > 0.002], [7, 5], default=3)
    alpha = np.select([snr < 10, snr < 20], [0.1, 0.5], default=0.8)
    smoothed = np.empty_like(amp_data, dtype=float)
    for width in np.unique(widths):
        columns = widths == width
        smoothed[:, columns] = med_exp_filter(amp_data[:, columns], int(width), alpha[columns])
    params = {
        "med_window": widths.tolist(), "alpha": alpha.tolist(),
        "wavelet_base": "db2", "wavelet_level": 2, "wiener_window": 5,
    }
    denoised = wavelet_filter(smoothed, params["wavelet_base"], params["wavelet_level"])
    return wiener_filter(denoised, params["wiener_window"]), params


def filter_phase_data(phase_data, unwrap=True):
    """Interpolate missing samples for filtering only and preserve their missing mask."""
    valid = np.isfinite(phase_data)
    filled = np.zeros(phase_data.shape)
    complete = valid.all(axis=0)
    if complete.any():
        series = phase_data[:, complete]
        filled[:, complete] = np.unwrap(series, axis=0) if unwrap else series
    samples = np.arange(len(phase_data))
    for column in np.flatnonzero(~complete & valid.any(axis=0)):
        rows = valid[:, column]
        series = phase_data[rows, column]
        filled[:, column] = np.interp(samples, samples[rows], np.unwrap(series) if unwrap else series)
    smoothed = median_filter(filled, size=(5, 1), mode="nearest")
    return np.where(valid, wavelet_filter(smoothed, level=1), np.nan)
