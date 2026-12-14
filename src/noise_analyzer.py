import numpy as np


def detect_pulse_noise(amp_data, threshold=3.0):
    deviation = np.abs(amp_data - np.mean(amp_data, axis=0))
    pulse_mask = deviation > threshold * np.std(amp_data, axis=0)
    return pulse_mask, pulse_mask.mean(axis=0)


def calculate_carrier_sensitivity(amp_data, moisture_labels):
    """Normalize absolute Pearson correlations for training captures."""
    centered_amp = amp_data - np.mean(amp_data, axis=0)
    centered_labels = moisture_labels - np.mean(moisture_labels)
    denominator = np.linalg.norm(centered_amp, axis=0) * np.linalg.norm(centered_labels)
    sensitivity = np.divide(
        np.abs(centered_amp.T @ centered_labels), denominator,
        out=np.zeros(amp_data.shape[1]), where=denominator > 0,
    )
    total = sensitivity.sum()
    return sensitivity / total if total > 0 else np.full_like(sensitivity, 1 / sensitivity.size)


def analyze_noise_profile(amp_data, moisture_labels=None):
    _, pulse_ratio = detect_pulse_noise(amp_data)
    mean = np.abs(amp_data.mean(axis=0))
    std = amp_data.std(axis=0)
    snr_array = np.minimum(80, np.round(20 * np.log10((mean + 1e-10) / (std + 1e-10)), 2))
    profile = {
        "pulse_ratio": pulse_ratio,
        "snr_array": snr_array,
        "avg_snr": np.mean(snr_array),
    }
    if moisture_labels is not None:
        profile["sensitivity_weights"] = calculate_carrier_sensitivity(amp_data, moisture_labels)
    return profile
