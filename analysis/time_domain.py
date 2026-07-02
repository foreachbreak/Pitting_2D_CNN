"""
时域特征提取模块
"""

import numpy as np
import pandas as pd
from scipy import stats


def compute_time_domain_features(signal, channel_name="channel"):
    """
    计算时域特征

    Parameters:
    -----------
    signal : array-like
        输入信号
    channel_name : str
        通道名称

    Returns:
    --------
    dict : 特征字典
    """
    signal = np.array(signal).flatten()
    n = len(signal)

    mean_val = np.mean(signal)
    std_val = np.std(signal)
    max_val = np.max(signal)
    min_val = np.min(signal)
    peak_val = np.abs(signal).max()
    rms_val = np.sqrt(np.mean(signal ** 2))
    peak_to_peak = max_val - min_val

    skewness_val = stats.skew(signal)
    kurtosis_val = stats.kurtosis(signal)

    shape_factor = rms_val / (np.abs(mean_val) + 1e-10)
    crest_factor = peak_val / (rms_val + 1e-10)
    impulse_factor = peak_val / (np.abs(mean_val) + 1e-10)
    clearance_factor = peak_val / (np.mean(np.sqrt(np.abs(signal))) ** 2 + 1e-10)

    features = {
        f"{channel_name}_均值": mean_val,
        f"{channel_name}_标准差": std_val,
        f"{channel_name}_峰值": peak_val,
        f"{channel_name}_峰峰值": peak_to_peak,
        f"{channel_name}_有效值RMS": rms_val,
        f"{channel_name}_偏度": skewness_val,
        f"{channel_name}_峰度": kurtosis_val,
        f"{channel_name}_波形指标": shape_factor,
        f"{channel_name}_峰值指标": crest_factor,
        f"{channel_name}_脉冲指标": impulse_factor,
        f"{channel_name}_裕度指标": clearance_factor
    }

    return features


def extract_time_domain_features(df, channels, channel_prefix="motor_vibration"):
    """
    从DataFrame中提取多通道时域特征

    Parameters:
    -----------
    df : pandas.DataFrame
        输入数据
    channels : list
        通道列表
    channel_prefix : str
        通道前缀

    Returns:
    --------
    pandas.DataFrame : 特征DataFrame
    """
    all_features = []

    for channel in channels:
        if channel in df.columns:
            signal = df[channel].values
            features = compute_time_domain_features(signal, channel)
            all_features.append(features)

    return pd.DataFrame(all_features)


def compute_segment_features(signal, segment_length=12800, channel_name="channel"):
    """
    计算分段时域特征（每段1秒）

    Parameters:
    -----------
    signal : array-like
        输入信号
    segment_length : int
        段长度（默认1秒=12800采样点）
    channel_name : str
        通道名称

    Returns:
    --------
    dict : 分段特征统计
    """
    signal = np.array(signal).flatten()
    n_segments = len(signal) // segment_length

    segment_means = []
    segment_stds = []
    segment_rms = []
    segment_peaks = []

    for i in range(n_segments):
        segment = signal[i * segment_length:(i + 1) * segment_length]
        segment_means.append(np.mean(segment))
        segment_stds.append(np.std(segment))
        segment_rms.append(np.sqrt(np.mean(segment ** 2)))
        segment_peaks.append(np.max(np.abs(segment)))

    features = {
        f"{channel_name}_段均值_mean": np.mean(segment_means),
        f"{channel_name}_段均值_std": np.std(segment_means),
        f"{channel_name}_段标准差_mean": np.mean(segment_stds),
        f"{channel_name}_段标准差_std": np.std(segment_stds),
        f"{channel_name}_段RMS_mean": np.mean(segment_rms),
        f"{channel_name}_段RMS_std": np.std(segment_rms),
        f"{channel_name}_段峰值_mean": np.mean(segment_peaks),
        f"{channel_name}_段峰值_std": np.std(segment_peaks),
    }

    return features
