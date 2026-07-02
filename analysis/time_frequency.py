"""
时频域分析模块
"""

import numpy as np
import pandas as pd
from scipy import signal as sig
import pywt


def compute_stft(signal, fs=12800, nperseg=1024, noverlap=768):
    """
    计算短时傅里叶变换(STFT)

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率
    nperseg : int
        窗口长度
    noverlap : int
        重叠点数

    Returns:
    --------
    tuple : (频率, 时间, STFT幅度)
    """
    f, t, Zxx = sig.stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
    amplitude = np.abs(Zxx)
    return f, t, amplitude


def compute_cwt(signal, wavelet='morl', scales=None, fs=12800):
    """
    计算连续小波变换(CWT)

    Parameters:
    -----------
    signal : array-like
        输入信号
    wavelet : str
        小波基
    scales : array
        小波尺度
    fs : float
        采样频率

    Returns:
    --------
    tuple : (尺度, 小波系数)
    """
    if scales is None:
        scales = np.linspace(1, 128, 128)

    coefficients, frequencies = pywt.cwt(signal, scales, wavelet, 1/fs)
    return scales, frequencies, np.abs(coefficients)


def compute_stft_energy_distribution(signal, fs=12800, nperseg=1024, noverlap=768):
    """
    计算STFT能量分布统计

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率
    nperseg : int
        窗口长度
    noverlap : int
        重叠点数

    Returns:
    --------
    dict : 能量分布统计
    """
    f, t, amplitude = compute_stft(signal, fs, nperseg, noverlap)

    total_energy = np.sum(amplitude ** 2)

    low_mask = f < 500
    mid_mask = (f >= 500) & (f < 2000)
    high_mask = f >= 2000

    low_energy = np.sum(amplitude[low_mask, :] ** 2)
    mid_energy = np.sum(amplitude[mid_mask, :] ** 2)
    high_energy = np.sum(amplitude[high_mask, :] ** 2)

    features = {
        'stft_low_band_energy': low_energy,
        'stft_mid_band_energy': mid_energy,
        'stft_high_band_energy': high_energy,
        'stft_low_band_ratio': low_energy / (total_energy + 1e-10),
        'stft_mid_band_ratio': mid_energy / (total_energy + 1e-10),
        'stft_high_band_ratio': high_energy / (total_energy + 1e-10),
        'stft_total_energy': total_energy,
        'stft_time_variance': np.var(np.sum(amplitude ** 2, axis=0)),
        'stft_freq_variance': np.var(np.sum(amplitude ** 2, axis=1)),
    }

    return features


def extract_time_frequency_features(signal, fs=12800, channel_name="channel"):
    """
    提取时频域特征

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率
    channel_name : str
        通道名称

    Returns:
    --------
    dict : 时频域特征
    """
    stft_features = compute_stft_energy_distribution(signal, fs)

    features = {
        f"{channel_name}_{k}": v for k, v in stft_features.items()
    }

    return features


def extract_time_frequency_features_multichannel(df, channels, fs=12800):
    """
    从多通道数据中提取时频域特征

    Parameters:
    -----------
    df : pandas.DataFrame
        输入数据
    channels : list
        通道列表
    fs : float
        采样频率

    Returns:
    --------
    pandas.DataFrame : 时频域特征DataFrame
    """
    all_features = []

    for channel in channels:
        if channel in df.columns:
            signal = df[channel].values
            features = extract_time_frequency_features(signal, fs, channel)
            all_features.append(features)

    return pd.DataFrame(all_features)


def get_stft_for_visualization(signal, fs=12800, nperseg=1024, noverlap=768):
    """
    获取STFT数据用于可视化

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率
    nperseg : int
        窗口长度
    noverlap : int
        重叠点数

    Returns:
    --------
    tuple : (频率, 时间, STFT幅度dB)
    """
    f, t, amplitude = compute_stft(signal, fs, nperseg, noverlap)

    amplitude_db = 20 * np.log10(amplitude + 1e-10)

    return f, t, amplitude_db


def get_cwt_for_visualization(signal, wavelet='morl', scales=None, fs=12800):
    """
    获取CWT数据用于可视化

    Parameters:
    -----------
    signal : array-like
        输入信号
    wavelet : str
        小波基
    scales : array
        小波尺度
    fs : float
        采样频率

    Returns:
    --------
    tuple : (尺度, 频率, 小波系数dB)
    """
    if scales is None:
        scales = np.linspace(1, 128, 128)

    scales_arr, frequencies, coefficients = compute_cwt(signal, wavelet, scales, fs)

    coefficients_db = 20 * np.log10(np.abs(coefficients) + 1e-10)

    return scales_arr, frequencies, coefficients_db
