import os
import numpy as np
import csiread

class NexmonParser:
    def __init__(self, chip='43455c0', bw=80):
        self.chip = chip
        self.bw = bw

    def extract_csi(self, pcap_file):
        """Directly parse pcap and extract amplitude matrix"""
        csi_reader = csiread.Nexmon(pcap_file, chip=self.chip, bw=self.bw)
        csi_reader.read()
        return np.abs(csi_reader.csi)

    def batch_process(self, data_path):
        """Iterate through 50 files and tag them based on their filenames"""
        all_data, all_labels = [], []
        for file_name in os.listdir(data_path):
            if file_name.endswith('.pcap'):
                level = int(file_name.split('_')[0].replace('v', ''))
                label = float(level * 10.0)  
                amp = self.extract_csi(os.path.join(data_path, file_name))
                if amp.shape[0] == 0: continue
                all_data.append(amp)
                all_labels.append(np.full(amp.shape[0], label))
        return np.vstack(all_data), np.concatenate(all_labels)