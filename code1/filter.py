import numpy as np
import pywt
from scipy.signal import medfilt, wiener
from utils import logger, calculate_snr, unwrap_phase

def med_exp_filter(signal_series, med_window=5, alpha=0.8):
    """
    Adaptive Median-Exponential Filter.
    :param signal_series: 1D numpy array of the raw signal.
    :param med_window: Kernel size for the median filter (must be odd).
    :param alpha: Smoothing factor (higher means more trust in current observation).
    """
    med_filtered = medfilt(signal_series, kernel_size=med_window)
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
    coeffs = pywt.wavedec(signal_series, wavelet_base, level=level)
    
    # Robust noise variance estimation based on the Median Absolute Deviation (MAD) of the highest frequency detail
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(signal_series)))
    
    # Apply soft thresholding to detail coefficients
    coeffs[1:] = [pywt.threshold(c, threshold, mode='soft') for c in coeffs[1:]]
    
    wavelet_filtered = pywt.waverec(coeffs, wavelet_base)
    
    # Handle length mismatch caused by DWT padding
    if len(wavelet_filtered) > len(signal_series):
        wavelet_filtered = wavelet_filtered[:len(signal_series)]
    elif len(wavelet_filtered) < len(signal_series):
        wavelet_filtered = np.pad(wavelet_filtered, (0, len(signal_series)-len(wavelet_filtered)), 'edge')
        
    return wavelet_filtered

def optimal_multi_modal_filter(amp_data, noise_analysis_results):
    """
    Dynamically routes amplitude signals through the multi-modal denoising pipeline.
    """
    logger.info("Initializing adaptive multi-modal amplitude filtering pipeline.")
    
    snr_array = noise_analysis_results.get("snr_array", np.zeros(amp_data.shape[1]))
    pulse_ratio = noise_analysis_results.get("pulse_ratio", np.zeros(amp_data.shape[1]))
    
    filtered_amp = np.zeros_like(amp_data)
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
        wiener_filtered = wiener(wavelet_denoised, mysize=filter_params['wiener_window'])
        
        filtered_amp[:, col_idx] = wiener_filtered
        
        filter_params['med_window'].append(med_window)
        filter_params['alpha'].append(alpha)
    
    filtered_snr = [calculate_snr(filtered_amp[:, col]) for col in range(filtered_amp.shape[1])]
    
    logger.info(f"Amplitude filtering completed. Global average SNR improved from {np.mean(snr_array):.2f} dB to {np.mean(filtered_snr):.2f} dB.")
    logger.info(f"Systematics configuration overview -> Mean Med-Window: {np.mean(filter_params['med_window']):.2f}, Mean Alpha: {np.mean(filter_params['alpha']):.2f}")
    
    return filtered_amp, filter_params

def filter_phase_data(phase_data, unwrap=True):
    """
    Equitable phase data filtering pipeline incorporating unwrapping and lightweight wavelet denoising.
    """
    logger.info("Initializing phase data processing pipeline.")
    filtered_phase = np.zeros_like(phase_data)
    
    for col_idx in range(phase_data.shape[1]):
        phase_series = phase_data[:, col_idx]
        
        # 1. Address physical constraints (folding limits)
        if unwrap:
            phase_series = unwrap_phase(phase_series)
            
        # 2. Suppress localized phase jitters while preserving cumulative dielectric shifts
        med_smoothed = medfilt(phase_series, kernel_size=5)
        
        # 3. Apply lightweight wavelet thresholding for thermal noise suppression (symmetry with amplitude processing)
        wavelet_smoothed = wavelet_filter(med_smoothed, level=1)
        
        filtered_phase[:, col_idx] = wavelet_smoothed
    
    logger.info("Phase signal unrolling and denoising successfully completed.")
    return filtered_phase