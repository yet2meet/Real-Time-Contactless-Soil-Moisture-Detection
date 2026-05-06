# -*- coding: utf-8 -*-
"""
工具函数库：日志+SNR计算+数据保存+绘图+性能指标+异常值处理
"""
import logging
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# ===================== 日志初始化 =====================
def init_logger(log_path):
    log_dir = os.path.dirname(log_path)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger('CSI_Filter')
    return logger

# 全局日志对象
logger = init_logger(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../logs/filter_log.txt"))

# ===================== SNR计算 =====================
def calculate_snr(signal_series):
    """计算信号信噪比（SNR，dB）"""
    signal_clean = signal_series[~np.isnan(signal_series)] if isinstance(signal_series, np.ndarray) else signal_series.dropna()
    if len(signal_clean) == 0:
        return 0.0
    
    signal_mean = np.mean(signal_clean)
    noise_std = np.std(signal_clean)
    
    snr_value = 20 * np.log10((np.abs(signal_mean) + 1e-10) / (noise_std + 1e-10))
    
    # 限制一个物理上的最大合理信噪比上限（比如 80 dB），防止数值爆炸
    if snr_value > 80.0:
        return 80.0
        
    return round(snr_value, 2)

# ===================== 数据保存 =====================
def save_processed_data(df, save_path):
    """保存滤波后的数据到CSV"""
    save_dir = os.path.dirname(save_path)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    df.to_csv(save_path, index=False, encoding='utf-8')
    logger.info(f"✅ The filtered data has been saved to:{save_path}")
    return True

# ===================== 滤波对比绘图 =====================
def plot_filter_performance(raw_amp, filtered_amp, plot_path, show_all_carriers=True):
    """
    绘制滤波前后幅度对比图（支持单/多子载波）
    :param raw_amp: 原始幅度数据（numpy数组，行：样本，列：子载波）
    :param filtered_amp: 滤波后幅度数据（numpy数组）
    :param plot_path: 图片保存路径
    :param show_all_carriers: 是否绘制所有子载波（True=全局波形，False=单子载波示例）
    """
    plot_dir = os.path.dirname(plot_path)
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)
    
    # 中文显示配置
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    if show_all_carriers:
        # 绘制所有子载波的全局波形（和参考图风格一致）
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        num_carriers = raw_amp.shape[1]
        # 生成渐变色谱（52种颜色）
        cmap = plt.get_cmap('viridis', num_carriers)
        
        # 1. 原始波形图（所有子载波）
        ax1.set_title('所有子载波原始幅度波形（含噪声）', fontsize=14)
        ax1.set_ylabel('幅度值', fontsize=12)
        ax1.grid(True, alpha=0.3)
        for col_idx in range(num_carriers):
            ax1.plot(raw_amp[:500, col_idx], color=cmap(col_idx), alpha=0.6, linewidth=0.8)
        # 添加颜色条
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=num_carriers-1))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax1, orientation='vertical', pad=0.01)
        cbar.set_label('子载波索引', fontsize=12)
        
        # 2. 滤波后波形图（所有子载波）
        ax2.set_title('所有子载波滤波后幅度波形（去噪）', fontsize=14)
        ax2.set_xlabel('样本索引', fontsize=12)
        ax2.set_ylabel('幅度值', fontsize=12)
        ax2.grid(True, alpha=0.3)
        for col_idx in range(num_carriers):
            ax2.plot(filtered_amp[:500, col_idx], color=cmap(col_idx), alpha=0.6, linewidth=0.8)
        # 添加颜色条
        cbar2 = fig.colorbar(sm, ax=ax2, orientation='vertical', pad=0.01)
        cbar2.set_label('子载波索引', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✅ The comparison chart of global subcarrier filters has been saved to:{plot_path}")
    else:
        # 原始单载波展示（兼容旧逻辑）
        target_col = 32 
        
        plt.figure(figsize=(12, 6))
        
        # 绘制原始含噪声波形
        plt.subplot(1, 2, 1)
        plt.plot(raw_amp[:500, target_col], color='red', alpha=0.7, label='原始幅度')
        plt.title(f'子载波{target_col} - 滤波前（含噪声）')
        plt.xlabel('样本索引')
        plt.ylabel('幅度值')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 绘制滤波后波形
        plt.subplot(1, 2, 2)
        plt.plot(filtered_amp[:500, target_col], color='blue', alpha=0.9, label='滤波后幅度')
        plt.title(f'子载波{target_col} - 滤波后（去噪并保留物理特征）')
        plt.xlabel('样本索引')
        plt.ylabel('幅度值')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
# ===================== 滤波性能指标计算（兼容metric_type） =====================
def calculate_filter_metrics(raw_data, filtered_data, amplitude_cols, metric_type="amp"):
    """
    计算滤波性能指标（SNR提升/MSE/MAE）
    :param raw_data: 原始数据（numpy数组）
    :param filtered_data: 滤波后数据（numpy数组）
    :param amplitude_cols: 列数（numpy数组传shape[1]）
    :param metric_type: 指标类型（amp/phase）
    :return: 性能指标字典
    """
    metrics = {}
    col_indices = range(raw_data.shape[1]) if isinstance(amplitude_cols, int) else amplitude_cols
    
    # 计算SNR
    raw_snr_list = [calculate_snr(raw_data[:, col]) for col in col_indices]
    filtered_snr_list = [calculate_snr(filtered_data[:, col]) for col in col_indices]
    
    metrics['avg_raw_snr'] = round(np.mean(raw_snr_list), 2)
    metrics['avg_filtered_snr'] = round(np.mean(filtered_snr_list), 2)
    metrics['snr_improvement'] = round(metrics['avg_filtered_snr'] - metrics['avg_raw_snr'], 2)
    
    # 计算MSE/MAE
    mse_list, mae_list = [], []
    for col in col_indices:
        valid_idx = ~np.isnan(raw_data[:, col]) & ~np.isnan(filtered_data[:, col])
        if np.sum(valid_idx) < 2:
            mse_list.append(0.0)
            mae_list.append(0.0)
            continue
        mse = np.mean((raw_data[valid_idx, col] - filtered_data[valid_idx, col])**2)
        mae = np.mean(np.abs(raw_data[valid_idx, col] - filtered_data[valid_idx, col]))
        mse_list.append(mse)
        mae_list.append(mae)
    
    metrics['avg_mse'] = round(np.mean(mse_list), 6)
    metrics['avg_mae'] = round(np.mean(mae_list), 6)
    
    # 日志输出
    logger.info(f"\n===== {metric_type.upper()}滤波性能指标 =====")
    logger.info(f"原始平均SNR：{metrics['avg_raw_snr']} dB")
    logger.info(f"滤波后平均SNR：{metrics['avg_filtered_snr']} dB")
    logger.info(f"SNR提升：{metrics['snr_improvement']} dB")
    logger.info(f"平均MSE：{metrics['avg_mse']}")
    logger.info(f"平均MAE：{metrics['avg_mae']}")
    
    return metrics

# ===================== 辅助工具函数 =====================
def validate_csi_data(df):
    """校验CSI数据完整性"""
    required_cols = [col for col in df.columns if 'amp_' in col or 'phase_' in col or 'moisture' in col or 'timestamp' in col]
    if len(required_cols) < 3:
        logger.error("❌ 数据缺少核心列（amp/phase/moisture/timestamp）")
        return False
    return True

def remove_outliers_3sigma(series, threshold=3.0):
    """3σ剔除异常值"""
    mean = np.mean(series)
    std = np.std(series)
    lower = mean - threshold * std
    upper = mean + threshold * std
    return series[(series >= lower) & (series <= upper)]

def unwrap_phase(phase_series):
    """相位解缠绕"""
    return np.unwrap(phase_series)