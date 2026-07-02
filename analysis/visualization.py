"""
可视化模块
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import font_manager
import seaborn as sns
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

matplotlib.use('Agg')


def setup_chinese_font():
    """
    设置中文字体
    """
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    try:
        font_path = "C:\\Windows\\Fonts\\SimHei.ttf"
        font_prop = font_manager.FontProperties(fname=font_path)
        font_manager.fontManager.addfont(font_path)
        plt.rcParams['font.sans-serif'] = ['SimHei']
    except:
        pass


def get_font_config():
    """
    获取字体配置
    """
    return {
        'title_size': 24,
        'label_size': 18,
        'legend_size': 16,
        'tick_size': 14
    }


def setup_axes_style(ax, title=None, xlabel=None, ylabel=None):
    """
    设置坐标轴样式

    Parameters:
    -----------
    ax : matplotlib.axes.Axes
        坐标轴对象
    title : str, optional
        标题
    xlabel : str, optional
        x轴标签
    ylabel : str, optional
        y轴标签
    """
    font_cfg = get_font_config()

    if title:
        ax.set_title(title, fontsize=font_cfg['title_size'], fontweight='bold', pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=font_cfg['label_size'])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=font_cfg['label_size'])

    ax.tick_params(axis='both', labelsize=font_cfg['tick_size'])
    ax.grid(True, alpha=0.3, linestyle='--')


def plot_time_domain_waveform(signal, fs=12800, title=None, xlabel="时间 (s)", ylabel="幅值", save_path=None):
    """
    绘制时域波形图

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率
    title : str
        标题
    xlabel : str
        x轴标签
    ylabel : str
        y轴标签
    save_path : str or Path, optional
        保存路径
    """
    setup_chinese_font()

    signal = np.array(signal).flatten()
    n = len(signal)
    t = np.arange(n) / fs

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(t, signal, linewidth=0.8, color='steelblue')
    setup_axes_style(ax, title, xlabel, ylabel)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


def plot_frequency_spectrum(signal, fs=12800, title=None, xlabel="频率 (Hz)", ylabel="幅度", save_path=None, use_log=False):
    """
    绘制频谱图

    Parameters:
    -----------
    signal : array-like
        输入信号
    fs : float
        采样频率
    title : str
        标题
    xlabel : str
        x轴标签
    ylabel : str
        y轴标签
    save_path : str or Path, optional
        保存路径
    use_log : bool
        是否使用对数坐标
    """
    setup_chinese_font()

    from scipy.fft import fft, fftfreq

    signal = np.array(signal).flatten()
    n = len(signal)
    yf = fft(signal)
    xf = fftfreq(n, 1 / fs)[:n // 2]
    amplitude = 2.0 / n * np.abs(yf[:n // 2])

    fig, ax = plt.subplots(figsize=(14, 6))

    if use_log:
        ax.semilogy(xf, amplitude, linewidth=0.8, color='darkorange')
    else:
        ax.plot(xf, amplitude, linewidth=0.8, color='darkorange')

    setup_axes_style(ax, title, xlabel, ylabel)

    ax.set_xlim([0, fs / 2])

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


def plot_stft_spectrogram(signal, fs=12800, nperseg=1024, noverlap=768, title=None,
                          xlabel="时间 (s)", ylabel="频率 (Hz)", save_path=None):
    """
    绘制STFT时频图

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
    title : str
        标题
    xlabel : str
        x轴标签
    ylabel : str
        y轴标签
    save_path : str or Path, optional
        保存路径
    """
    setup_chinese_font()

    from scipy import signal as sig

    signal = np.array(signal).flatten()
    f, t, Zxx = sig.stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
    amplitude = np.abs(Zxx)
    amplitude_db = 20 * np.log10(amplitude + 1e-10)

    fig, ax = plt.subplots(figsize=(14, 6))

    im = ax.pcolormesh(t, f, amplitude_db, shading='gouraud', cmap='jet')
    ax.set_ylabel(ylabel, fontsize=get_font_config()['label_size'])
    ax.set_xlabel(xlabel, fontsize=get_font_config()['label_size'])
    if title:
        ax.set_title(title, fontsize=get_font_config()['title_size'], fontweight='bold')
    ax.tick_params(axis='both', labelsize=get_font_config()['tick_size'])
    ax.set_ylim([0, fs / 2])

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('幅度 (dB)', fontsize=get_font_config()['label_size'])

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


def plot_multi_channel_comparison(data_dict, channels, fs=12800, domain='time', save_path=None):
    """
    绘制多通道对比图

    Parameters:
    -----------
    data_dict : dict
        数据字典 {name: signal}
    channels : list
        通道列表
    fs : float
        采样频率
    domain : str
        域类型 ('time' or 'freq')
    save_path : str or Path, optional
        保存路径
    """
    setup_chinese_font()

    n_channels = len(channels)
    fig, axes = plt.subplots(n_channels, 1, figsize=(16, 4 * n_channels))

    if n_channels == 1:
        axes = [axes]

    colors = plt.cm.tab10(np.linspace(0, 1, len(data_dict)))

    for idx, channel in enumerate(channels):
        ax = axes[idx]

        for i, (name, signal) in enumerate(data_dict.items()):
            if channel in signal.columns:
                data = signal[channel].values
                t = np.arange(len(data)) / fs

                if domain == 'time':
                    ax.plot(t, data, linewidth=0.6, alpha=0.8, label=name, color=colors[i])
                elif domain == 'freq':
                    from scipy.fft import fft, fftfreq
                    n = len(data)
                    yf = fft(data)
                    xf = fftfreq(n, 1 / fs)[:n // 2]
                    amplitude = 2.0 / n * np.abs(yf[:n // 2])
                    ax.plot(xf, amplitude, linewidth=0.6, alpha=0.8, label=name, color=colors[i])

        setup_axes_style(ax, f"{channel} {domain=='time' and '时域' or '频域'}波形",
                        domain == 'time' and '时间 (s)' or '频率 (Hz)', '幅值')
        ax.legend(fontsize=get_font_config()['legend_size'])

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


def plot_feature_bar_chart(features_df, title=None, xlabel=None, ylabel=None, save_path=None):
    """
    绘制特征柱状图

    Parameters:
    -----------
    features_df : pandas.DataFrame
        特征DataFrame
    title : str
        标题
    xlabel : str
        x轴标签
    ylabel : str
        y轴标签
    save_path : str or Path, optional
        保存路径
    """
    setup_chinese_font()

    fig, ax = plt.subplots(figsize=(14, 8))

    features_df.plot(kind='bar', ax=ax, width=0.8)

    setup_axes_style(ax, title, xlabel, ylabel)

    ax.legend(fontsize=get_font_config()['legend_size'], loc='upper right')

    plt.xticks(rotation=45, ha='right')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


def plot_feature_heatmap(features_df, title=None, xlabel=None, ylabel=None, save_path=None):
    """
    绘制特征热力图

    Parameters:
    -----------
    features_df : pandas.DataFrame
        特征DataFrame
    title : str
        标题
    xlabel : str
        x轴标签
    ylabel : str
        y轴标签
    save_path : str or Path, optional
        保存路径
    """
    setup_chinese_font()

    fig, ax = plt.subplots(figsize=(16, 10))

    sns.heatmap(features_df, annot=True, fmt='.4f', cmap='RdYlBu_r',
                ax=ax, cbar_kws={'label': '特征值'},
                annot_kws={'fontsize': 10})

    setup_axes_style(ax, title, xlabel, ylabel)

    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


def plot_fault_type_comparison(batch_features, fault_types, feature_name, save_path=None):
    """
    绘制故障类型对比图

    Parameters:
    -----------
    batch_features : dict
        批量特征字典
    fault_types : list
        故障类型列表
    feature_name : str
        特征名称
    save_path : str or Path, optional
        保存路径
    """
    setup_chinese_font()

    data = []
    labels = []

    for fault_type in fault_types:
        for key, features in batch_features.items():
            if fault_type in key and feature_name in features.columns:
                data.append(features[feature_name].values)
                labels.append(key)

    if not data:
        return

    data = np.array(data)

    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(len(labels))
    width = 0.8

    for i in range(data.shape[1]):
        ax.bar(x + i * 0.1, data[:, i], width=0.1, label=f'通道{i+1}')

    setup_axes_style(ax, f'{feature_name} 故障类型对比', '样本', feature_name)
    ax.set_xticks(x + 0.2)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.legend(fontsize=get_font_config()['legend_size'])

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


def save_features_to_excel(features_dict, save_path):
    """
    保存特征到Excel

    Parameters:
    -----------
    features_dict : dict
        特征字典
    save_path : str or Path
        保存路径
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
        for name, df in features_dict.items():
            sheet_name = name[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)


def create_summary_figure(all_features, save_path=None):
    """
    创建综合汇总图

    Parameters:
    -----------
    all_features : dict
        所有特征字典
    save_path : str or Path, optional
        保存路径
    """
    setup_chinese_font()

    fault_types = list(set([k.split('_')[0] for k in all_features.keys()]))

    n_faults = len(fault_types)
    fig, axes = plt.subplots(n_faults, 3, figsize=(20, 6 * n_faults))

    if n_faults == 1:
        axes = axes.reshape(1, -1)

    for i, fault_type in enumerate(fault_types):
        for j, (domain, domain_name) in enumerate([('time', '时域'), ('freq', '频域'), ('tf', '时频')]):
            ax = axes[i, j]

            ax.text(0.5, 0.5, f'{fault_type}\n{domain_name}特征',
                   ha='center', va='center', fontsize=16,
                   transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()
