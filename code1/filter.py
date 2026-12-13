import numpy as np
import pywt
from scipy.ndimage import median_filter, uniform_filter1d
from utils import logger, calculate_snr, unwrap_phase

def med_exp_filter(signal_series, med_window=5, alpha=0.8):
    """
    Adaptive Median-Exponential Filter.
    :param signal_series: 1D numpy array of the raw signal.
    :param med_window: Kernel size for the median filter (must be odd).
    :param alpha: Smoothing factor (higher means more trust in current observation).
    """
    signal_series = np.ascontiguousarray(signal_series, dtype=float)
    med_filtered = median_filter(signal_series, size=med_window, mode="nearest")
    exp_filtered = np.zeros_like(med_filtered)
    exp_filtered[0] = med_filtered[0]
    
    for i in range(1, len(exp_filtered)):
        exp_filtered[i] = alpha * med_filtered[i] + (1 - alpha) * exp_filtered[i-1]
        
    return exp_filtered

def wavelet_filter(signal_series, wavelet_base="db2", level=2):
    """
    Discrete Wavelet Transform (DWT) denoising using VisuShrink soft thresholding.
    Decomposition level reduced to 2 to prevent over-filtering of high-frequency moisture signatures.
    """
    wavelet = pywt.Wavelet(wavelet_base)
    level = min(level, pywt.dwt_max_level(len(signal_series), wavelet.dec_len))
    if level == 0:
        return signal_series.copy()
    coeffs = pywt.wavedec(signal_series, wavelet, level=level)
    
    # Robust noise variance estimation based on the Median Absolute Deviation (MAD) of the highest frequency detail
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(signal_series)))
    if threshold == 0:
        return signal_series.copy()
    
    # Apply soft thresholding to detail coefficients
    coeffs[1:] = [pywt.threshold(c, threshold, mode='soft') for c in coeffs[1:]]
    
    return pywt.waverec(coeffs, wavelet)[:len(signal_series)]


def wiener_filter(signal_series, window):
    local_mean = uniform_filter1d(signal_series, window, mode="nearest")
    local_square_mean = uniform_filter1d(signal_series ** 2, window, mode="nearest")
    local_var = np.maximum(local_square_mean - local_mean ** 2, 0)
    noise_var = local_var.mean()
    gain = np.divide(
        np.maximum(local_var - noise_var, 0), local_var,
        out=np.zeros_like(local_var), where=local_var > 0,
    )
    return local_mean + gain * (signal_series - local_mean)

def optimal_multi_modal_filter(amp_data, noise_analysis_results):
    """
    Dynamically routes amplitude signals through the multi-modal denoising pipeline.
    """
    logger.info("Initializing adaptive multi-modal amplitude filtering pipeline.")
    
    snr_array = noise_analysis_results.get("snr_array", np.zeros(amp_data.shape[1]))
    pulse_ratio = noise_analysis_results.get("pulse_ratio", np.zeros(amp_data.shape[1]))
    
    filtered_amp = np.empty_like(amp_data, dtype=float)
    filter_params = {
        'med_window': [],
        'alpha': [],
        'wavelet_base': 'db2',
        'wavelet_level': 2,
        'wiener_window': 5
    }
    
    for col_idx in range(amp_data.shape[1]):
        amp_series = amp_data[:, col_idx]
        snr = snr_array[col_idx]
        pulse_rate = pulse_ratio[col_idx]
        
        # Dynamic window scaling based on impulse corruption severity
        med_window = 7 if pulse_rate > 0.005 else 5 if pulse_rate > 0.002 else 3
        
        # Logically corrected Alpha mapping: 
        # Low SNR -> Trust history (Low Alpha); High SNR -> Trust current observation (High Alpha)
        alpha = 0.1 if snr < 10 else 0.5 if snr < 20 else 0.8
        
        # Cascaded Pipeline Execution
        med_exp = med_exp_filter(amp_series, med_window, alpha)
        wavelet_denoised = wavelet_filter(med_exp, level=filter_params['wavelet_level'])
        wiener_filtered = wiener_filter(wavelet_denoised, filter_params['wiener_window'])
        
        filtered_amp[:, col_idx] = wiener_filtered
        
        filter_params['med_window'].append(med_window)
        filter_params['alpha'].append(alpha)
    
    filtered_snr = [calculate_snr(filtered_amp[:, col]) for col in range(filtered_amp.shape[1])]
    
    logger.info(f"Mean amplitude stability proxy: {np.mean(snr_array):.2f} dB before and {np.mean(filtered_snr):.2f} dB after filtering.")
    logger.info(f"Systematics configuration overview -> Mean Med-Window: {np.mean(filter_params['med_window']):.2f}, Mean Alpha: {np.mean(filter_params['alpha']):.2f}")
    
    return filtered_amp, filter_params

def filter_phase_data(phase_data, unwrap=True):
    """
    Equitable phase data filtering pipeline incorporating unwrapping and lightweight wavelet denoising.
    """
    logger.info("Initializing phase data processing pipeline.")
    filtered_phase = np.full(phase_data.shape, np.nan)
    sample_indices = np.arange(len(phase_data))
    
    for col_idx in range(phase_data.shape[1]):
        valid = np.isfinite(phase_data[:, col_idx])
        if not valid.any():
            continue
        phase_series = phase_data[valid, col_idx]
        
        # 1. Address physical constraints (folding limits)
        if unwrap:
            phase_series = unwrap_phase(phase_series)
        phase_series = np.interp(sample_indices, sample_indices[valid], phase_series)
            
        # 2. Suppress localized phase jitters while preserving cumulative dielectric shifts
        med_smoothed = median_filter(phase_series, size=5, mode="nearest")
        
        # 3. Apply lightweight wavelet thresholding for thermal noise suppression (symmetry with amplitude processing)
        wavelet_smoothed = wavelet_filter(med_smoothed, level=1)
        
        filtered_phase[valid, col_idx] = wavelet_smoothed[valid]
    
    logger.info("Phase signal unrolling and denoising successfully completed.")
    return filtered_phase
