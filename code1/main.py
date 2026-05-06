import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from config import PCAP_DATA_DIR, NEXMON_PARAMS
from pcap_parser import NexmonParser
from filter import optimal_multi_modal_filter
from noise_analyzer import analyze_noise_profile
from ml_pipeline import train_and_evaluate_model

def save_thesis_figures(fig_type, **kwargs):
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['figure.dpi'] = 300
    
    if fig_type == "signal":
        raw, filt = kwargs['raw'], kwargs['filt']
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        snr_raw = 10 * np.log10(np.mean(raw)**2 / (np.std(raw)**2 + 1e-9))
        snr_filt = 10 * np.log10(np.mean(filt)**2 / (np.std(filt)**2 + 1e-9))
        
        ax1.plot(raw, color='gray', linewidth=0.8)
        ax1.set_title(f"a) Raw CSI Amplitude (Hardware Deadlock) - SNR: {snr_raw:.2f} dB")
        ax1.grid(True, linestyle='--', alpha=0.5)
        
        ax2.plot(filt, color='blue', linewidth=1)
        ax2.set_title(f"b) Filtered CSI Amplitude (Restored Physics) - SNR: {snr_filt:.2f} dB")
        ax2.set_xlabel("Temporal Frame Index")
        ax2.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig('Figure_6_2_Signal_Verification.png')
        print("Generated: Figure 6.2 Comparison of Signal Physical Characteristics")

    elif fig_type == "masking":
        stds = kwargs['stds']
        plt.figure(figsize=(10, 5))
        plt.bar(range(len(stds)), stds, color='green', alpha=0.6)
        plt.axhline(y=1e-6, color='r', linestyle='--', label='Threshold $10^{-6}$')
        plt.yscale('log')
        plt.title(f"Feature Masking: {len(stds)} -> {np.sum(stds > 1e-6)} Active Subcarriers")
        plt.ylabel("Standard Deviation ($\sigma$)")
        plt.xlabel("Subcarrier Index")
        plt.legend()
        plt.tight_layout()
        plt.savefig('Figure_6_4_Feature_Masking.png')
        print("Generated: Figure 6.4 Feature Masking Validation")

def main():
    print("Launch the integrated system")
    parser = NexmonParser(chip=NEXMON_PARAMS['chip'], bw=NEXMON_PARAMS['bw'])
    
    all_filtered_data = []
    all_labels = []
    
    plot_sample_raw = None
    plot_sample_filt = None
    
    print("Currently parsing and filtering each file individually...")
    for file_name in os.listdir(PCAP_DATA_DIR):
        if not file_name.endswith('.pcap'): continue
        
        level = int(file_name.split('_')[0].replace('v', ''))
        label = float(level * 10.0)
        pcap_path = os.path.join(PCAP_DATA_DIR, file_name)
        raw_amp = parser.extract_csi(pcap_path)
        
        if raw_amp.shape[0] == 0: continue
        
        dummy_labels = np.full(raw_amp.shape[0], label)
        noise_results = analyze_noise_profile(raw_amp, dummy_labels)
        
        filtered_amp, _ = optimal_multi_modal_filter(raw_amp, noise_results)
        
        if plot_sample_raw is None:
            target_col = 32  
            plot_sample_raw = raw_amp[:, target_col]
            plot_sample_filt = filtered_amp[:, target_col]
        
        all_filtered_data.append(filtered_amp)
        all_labels.append(dummy_labels)
        print(f"   {file_name} Cleaning complete")
    
    X_train = np.vstack(all_filtered_data)
    y_train = np.concatenate(all_labels)
    
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    
    if plot_sample_raw is not None:
        save_thesis_figures("signal", raw=plot_sample_raw, filt=plot_sample_filt)
    
    stds = np.std(X_train, axis=0)
    save_thesis_figures("masking", stds=stds)
    
    print("\nStarting to train the model...")
    train_and_evaluate_model(X_train, y_train)
    
    print("\nProcess completed successfully! Images have been saved in the current directory.")

if __name__ == "__main__":
    main()