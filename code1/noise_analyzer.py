# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from utils import logger, calculate_snr

def detect_pulse_noise(amp_data, threshold=3.0):
    amp_mean = np.mean(amp_data, axis=0)
    amp_std = np.std(amp_data, axis=0)
    pulse_mask = (amp_data > amp_mean + threshold * amp_std) | (amp_data < amp_mean - threshold * amp_std)
    pulse_ratio = np.sum(pulse_mask, axis=0) / amp_data.shape[0]
    return pulse_mask, pulse_ratio

def calculate_carrier_sensitivity(amp_data, moisture_labels):
    logger.info("🔍 Calculating subcarrier sensitivity...")
    
    if np.min(moisture_labels) == np.max(moisture_labels):
        valid_mask = np.std(amp_data, axis=0) > 0
        weights = np.zeros(amp_data.shape[1])
        weights[valid_mask] = 1.0 
        valid_count = np.sum(valid_mask)
        return weights / valid_count if valid_count > 0 else np.ones_like(weights)/len(weights)

    moisture_bins = np.linspace(np.min(moisture_labels), np.max(moisture_labels), 5)
    moisture_discrete = pd.cut(moisture_labels, bins=moisture_bins, labels=False, duplicates='drop')
    
    sensitivity = []
    for col_idx in range(amp_data.shape[1]):
        amp_col = amp_data[:, col_idx]
        valid_idx = ~np.isnan(amp_col) & ~np.isnan(moisture_discrete)
        if np.sum(valid_idx) < 2:
            sensitivity.append(0.0)
            continue
        corr = np.corrcoef(amp_col[valid_idx], moisture_discrete[valid_idx])[0, 1]
        sensitivity.append(np.abs(corr) if not np.isnan(corr) else 0.0)
    
    weights = np.array(sensitivity)
    return weights / np.sum(weights) if np.sum(weights) > 0 else np.ones_like(weights)/len(weights)

def analyze_noise_profile(amp_data, moisture_labels):
    try:
        pulse_mask, pulse_ratio = detect_pulse_noise(amp_data)
        sensitivity_weights = calculate_carrier_sensitivity(amp_data, moisture_labels)
        
        kurt = kurtosis(amp_data, axis=0)
        snr_array = np.array([calculate_snr(amp_data[:, i]) for i in range(amp_data.shape[1])])
        
        return {
            'pulse_ratio': pulse_ratio,
            'sensitivity_weights': sensitivity_weights,
            'snr_array': snr_array,
            'avg_snr': np.mean(snr_array)
        }
    except Exception as e:
        logger.error(f"❌ Noise analysis failed: {str(e)}")
        raise e