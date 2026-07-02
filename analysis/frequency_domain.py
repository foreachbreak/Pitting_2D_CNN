"""
频域特征提取模块
"""

import numpy as np
import pandas as pd
from scipy import signal as sig
from scipy.fft import fft, fftfreq


def compute_fft_spectrum(signal, fs=12800):
    """
    计算FFT频谱

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率

    Returns:
    --------
    tuple : (频率, 幅度)
    """
    n = len(signal)
    yf = fft(signal)
    xf = fftfreq(n, 1 / fs)[:n // 2]
    amplitude = 2.0 / n * np.abs(yf[:n // 2])

    return xf, amplitude


def compute_frequency_domain_features(signal, fs=12800, channel_name="channel"):
    """
    计算频域特征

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
    dict : 特征字典
    """
    signal = np.array(signal).flatten()
    n = len(signal)

    xf, amplitude = compute_fft_spectrum(signal, fs)

    freq_mean = np.mean(amplitude)
    freq_std = np.std(amplitude)
    freq_max = np.max(amplitude)
    peak_freq_idx = np.argmax(amplitude)
    peak_freq = xf[peak_freq_idx]

    fc = np.sum(xf * amplitude) / (np.sum(amplitude) + 1e-10)
    rmsf = np.sqrt(np.sum((xf ** 2) * amplitude) / (np.sum(amplitude) + 1e-10))
    vf = np.sum(((xf - fc) ** 2) * amplitude) / (np.sum(amplitude) + 1e-10)

    features = {
        f"{channel_name}_频谱均值": freq_mean,
        f"{channel_name}_频谱标准差": freq_std,
        f"{channel_name}_频谱最大值": freq_max,
        f"{channel_name}_峰值频率": peak_freq,
        f"{channel_name}_重心频率FC": fc,
        f"{channel_name}_均方根频率RMSF": rmsf,
        f"{channel_name}_频率方差VF": vf,
    }

    return features


def compute_band_energy(signal, fs=12800, band=None, channel_name="channel"):
    """
    计算频带能量

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率
    band : tuple
        频带范围 (low, high)
    channel_name : str
        通道名称

    Returns:
    --------
    float : 频带能量
    """
    if band is None:
        band = (0, fs / 2)

    signal = np.array(signal).flatten()
    xf, amplitude = compute_fft_spectrum(signal, fs)

    low, high = band
    idx = np.where((xf >= low) & (xf <= high))[0]
    energy = np.sum(amplitude[idx] ** 2)

    return energy


def compute_band_energy_features(signal, fs=12800, channel_name="channel"):
    """
    计算多频带能量特征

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
    dict : 频带能量特征
    """
    signal = np.array(signal).flatten()
    xf, amplitude = compute_fft_spectrum(signal, fs)

    total_energy = np.sum(amplitude ** 2)

    low_band = (0, 500)
    mid_band = (500, 2000)
    high_band = (2000, 6400)

    low_idx = np.where((xf >= low_band[0]) & (xf <= low_band[1]))[0]
    mid_idx = np.where((xf >= mid_band[0]) & (xf <= mid_band[1]))[0]
    high_idx = np.where((xf >= high_band[0]) & (xf <= high_band[1]))[0]

    low_energy = np.sum(amplitude[low_idx] ** 2)
    mid_energy = np.sum(amplitude[mid_idx] ** 2)
    high_energy = np.sum(amplitude[high_idx] ** 2)

    features = {
        f"{channel_name}_低频带能量": low_energy,
        f"{channel_name}_中频带能量": mid_energy,
        f"{channel_name}_高频带能量": high_energy,
        f"{channel_name}_低频带能量占比": low_energy / (total_energy + 1e-10),
        f"{channel_name}_中频带能量占比": mid_energy / (total_energy + 1e-10),
        f"{channel_name}_高频带能量占比": high_energy / (total_energy + 1e-10),
    }

    return features


def extract_frequency_domain_features(df, channels, fs=12800):
    """
    从DataFrame中提取多通道频域特征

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
    pandas.DataFrame : 特征DataFrame
    """
    all_features = []

    for channel in channels:
        if channel in df.columns:
            signal = df[channel].values
            features = compute_frequency_domain_features(signal, fs, channel)
            band_features = compute_band_energy_features(signal, fs, channel)
            features.update(band_features)
            all_features.append(features)

    return pd.DataFrame(all_features)


def compute_spectral_centroid(signal, fs=12800):
    """
    计算频谱重心

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率

    Returns:
    --------
    float : 频谱重心
    """
    xf, amplitude = compute_fft_spectrum(signal, fs)
    centroid = np.sum(xf * amplitude) / (np.sum(amplitude) + 1e-10)
    return centroid


def compute_spectral_rolloff(signal, fs=12800, rolloff_percent=0.85):
    """
    计算频谱滚降点

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率
    rolloff_percent : float
        滚降百分比

    Returns:
    --------
    float : 滚降频率
    """
    xf, amplitude = compute_fft_spectrum(signal, fs)
    cumsum = np.cumsum(amplitude ** 2)
    total = cumsum[-1]
    threshold = rolloff_percent * total
    rolloff_idx = np.where(cumsum >= threshold)[0][0]
    return xf[rolloff_idx]


def compute_spectral_bandwidth(signal, fs=12800):
    """
    计算频谱带宽

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率

    Returns:
    --------
    float : 频谱带宽
    """
    xf, amplitude = compute_fft_spectrum(signal, fs)
    centroid = compute_spectral_centroid(signal, fs)
    bandwidth = np.sqrt(np.sum(((xf - centroid) ** 2) * amplitude) / (np.sum(amplitude) + 1e-10))
    return bandwidth
