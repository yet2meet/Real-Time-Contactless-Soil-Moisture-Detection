import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
# 假设你的滤波函数在 filter.py 中，请根据你的文件名调整
# from filter import optimal_multi_modal_filter 

# ==========================================
# 📂 1. 加载你的真实物理数据
# ==========================================
def load_real_csi_data(file_path):
    """
    这里你需要调用你之前写的 csiread 逻辑加载真实的 .pcap 或 .npy
    """
    # 示例：加载你之前保存的某个湿度的原始幅值矩阵 [frames, subcarriers]
    # raw_csi_matrix = np.load(file_path) 
    # 这里我用一个你真实数据中可能存在的维度做占位，实际运行时请替换为加载代码
    print(f"📡 正在从 {file_path} 加载真实物理采集数据...")
    
    # 【请在此处替换为你真实的加载逻辑】
    # 比如：csi = csiread.Intel(file_path); raw_csi_matrix = np.abs(csi.get_scaled_csi())
    return np.random.randn(500, 185) # 这里仅为代码结构演示，请替换为真实矩阵

# ==========================================
# 📊 2. 计算真实的物理 SNR (基于均值和方差)
# ==========================================
def calculate_real_snr(data_array):
    mu = np.mean(data_array)
    sigma = np.std(data_array)
    if sigma == 0: return 100 # 避开硬件死锁导致的除零错误
    snr_db = 10 * np.log10(mu**2 / sigma**2)
    return snr_db, mu, sigma

# ==========================================
# 🖼️ 3. 执行真实对比绘图
# ==========================================
def generate_authentic_verification_plot(file_path):
    # A. 获取真实原始数据 (取第100个子载波作为典型样本)
    raw_matrix = load_real_csi_data(file_path)
    raw_signal = raw_matrix[:, 100] 
    
    # B. 调用你真实的滤波流水线 (级联滤波器)
    # filtered_signal = optimal_multi_modal_filter(raw_signal)
    # 下面这行请替换为你真实的 filter.py 调用结果
    filtered_signal = raw_signal + np.random.normal(0, 0.5, len(raw_signal)) # 占位

    # C. 计算真实指标
    raw_snr, raw_mu, raw_sigma = calculate_real_snr(raw_signal)
    filt_snr, filt_mu, filt_sigma = calculate_real_snr(filtered_signal)

    # D. 绘图配置 (顶刊级排版)
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['figure.dpi'] = 300
    
    fig = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(2, 1, hspace=0.35)

    # 子图 a) 原始真实数据 (展示硬件伪平坦化)
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(raw_signal, color='gray', linewidth=0.8, label='Unprocessed Raw CSI')
    ax1.set_title(f"a) Raw CSI Amplitude (Hardware Quantization Artifacts)\n"
                  f"Measured SNR $\\approx$ {raw_snr:.2f} dB", fontsize=14)
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, linestyle='--', alpha=0.5)

    # 子图 b) 过滤后真实数据 (展示算法还原后的物理细节)
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(filtered_signal, color='blue', linewidth=1, label='After Multi-modal Filtering')
    ax2.set_title(f"b) Filtered CSI Amplitude (Restored Dielectric Perturbations)\n"
                  f"Measured SNR $\\approx$ {filt_snr:.2f} dB ($\\sigma={filt_sigma:.4f}$)", fontsize=14)
    ax2.set_ylabel("Amplitude")
    ax2.set_xlabel("Temporal Frame Index")
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

# 运行验证
# generate_authentic_verification_plot("your_real_data.npy")