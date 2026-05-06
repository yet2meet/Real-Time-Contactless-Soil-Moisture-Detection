import os
BASE_DIR = r"D:\colleage\FYP\soil_moisture_csi_filter\code1"
PCAP_DATA_DIR = r"D:\colleage\FYP\soil_moisture_csi_filter\pi_share"
MODEL_PATH = os.path.join(BASE_DIR, 'humidity_model.pkl')
SCALER_X_PATH = os.path.join(BASE_DIR, 'scaler_X.pkl')
SCALER_Y_PATH = os.path.join(BASE_DIR, 'scaler_y.pkl')
NEXMON_PARAMS = {'chip': '43455c0', 'bw': 80}