"""
信号分析图表 - 时域波形、FFT、阶次、包络谱、边带谱
"""
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy import signal as sig
from scipy.fft import fft, fftfreq

matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

FONT_TITLE = 24
FONT_LABEL = 18
FONT_LEGEND = 16
FONT_TICK = 14

def setup_chinese_font():
    try:
        font_path = "C:\\Windows\\Fonts\\SimHei.ttf"
        font_prop = matplotlib.font_manager.FontProperties(fname=font_path)
        matplotlib.font_manager.fontManager.addfont(font_path)
        plt.rcParams['font.sans-serif'] = ['SimHei']
    except:
        pass

def compute_hilbert_envelope(signal):
    from scipy.signal import hilbert
    analytic_signal = hilbert(signal)
    envelope = np.abs(analytic_signal)
    return envelope

def plot_time_domain(ax, signal, fs, title):
    t = np.arange(len(signal)) / fs
    ax.plot(t, signal, linewidth=0.5, color='steelblue')
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
    ax.set_xlabel('时间 (s)', fontsize=FONT_LABEL)
    ax.set_ylabel('幅值', fontsize=FONT_LABEL)
    ax.tick_params(axis='both', labelsize=FONT_TICK)
    ax.grid(True, alpha=0.3)

def plot_fft(ax, signal, fs, title):
    n = len(signal)
    yf = fft(signal)
    xf = fftfreq(n, 1/fs)[:n//2]
    amplitude = 2.0/n * np.abs(yf[:n//2])

    ax.plot(xf, amplitude, linewidth=0.8, color='darkorange')
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
    ax.set_xlabel('频率 (Hz)', fontsize=FONT_LABEL)
    ax.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax.set_xlim([0, fs/2])
    ax.tick_params(axis='both', labelsize=FONT_TICK)
    ax.grid(True, alpha=0.3)

def plot_orderSpectrum(ax, signal, rpm, title):
    samples_per_rev = int(60 * fs / rpm) if rpm > 0 else 1
    n_orders = 10
    order_bins = np.linspace(0, n_orders, 500)

    if len(signal) < samples_per_rev:
        ax.set_title(title, fontsize=FONT_TITLE)
        return

    resampled = sig.resample(signal[:len(signal)//samples_per_rev * samples_per_rev],
                             len(signal)//samples_per_rev * 100)

    from scipy.fft import fft, fftfreq
    n = len(resampled)
    yf = fft(resampled)
    xf = fftfreq(n, 1/100)[:n//2]
    amplitude = np.abs(yf[:n//2])

    order = xf * 60 / rpm if rpm > 0 else xf

    ax.plot(order, amplitude, linewidth=0.8, color='purple')
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
    ax.set_xlabel('阶次', fontsize=FONT_LABEL)
    ax.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax.set_xlim([0, n_orders])
    ax.tick_params(axis='both', labelsize=FONT_TICK)
    ax.grid(True, alpha=0.3)

def plot_envelope_spectrum(ax, signal, fs, title):
    analytic_signal = sig.hilbert(signal)
    envelope = np.abs(analytic_signal)

    n = len(envelope)
    yf = fft(envelope)
    xf = fftfreq(n, 1/fs)[:n//2]
    amplitude = 2.0/n * np.abs(yf[:n//2])

    ax.plot(xf, amplitude, linewidth=0.8, color='red')
    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
    ax.set_xlabel('频率 (Hz)', fontsize=FONT_LABEL)
    ax.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax.set_xlim([0, 2000])
    ax.tick_params(axis='both', labelsize=FONT_TICK)
    ax.grid(True, alpha=0.3)

def plot_sideband_spectrum(ax, signal, fs, carrier_freq, title):
    from scipy.signal import hilbert
    analytic_signal = hilbert(signal)
    envelope = np.abs(analytic_signal)

    n = len(envelope)
    yf = fft(envelope)
    xf = fftfreq(n, 1/fs)[:n//2]
    amplitude = 2.0/n * np.abs(yf[:n//2])

    bandwidth = 500
    low = max(0, carrier_freq - bandwidth)
    high = min(fs/2, carrier_freq + bandwidth)
    idx = np.where((xf >= low) & (xf <= high))[0]

    ax.plot(xf[idx], amplitude[idx], linewidth=0.8, color='green')
    ax.axvline(x=carrier_freq, color='red', linestyle='--', linewidth=1, label=f'载波 {carrier_freq}Hz')

    num_sidebands = 5
    for i in range(1, num_sidebands + 1):
        ax.axvline(x=carrier_freq + i*50, color='gray', linestyle=':', alpha=0.5)
        ax.axvline(x=carrier_freq - i*50, color='gray', linestyle=':', alpha=0.5)

    ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
    ax.set_xlabel('频率 (Hz)', fontsize=FONT_LABEL)
    ax.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax.tick_params(axis='both', labelsize=FONT_TICK)
    ax.legend(fontsize=FONT_LEGEND)
    ax.grid(True, alpha=0.3)

def analyze_single_file(filepath, output_dir, channel='motor_vibration_x'):
    setup_chinese_font()

    df = pd.read_csv(filepath)
    fname = Path(filepath).name

    meta = {'fault_type': 'unknown', 'severity': 'N', 'mode': 'unknown'}
    if 'health' in fname:
        meta['fault_type'] = 'health'
    elif 'gear_pitting' in fname:
        meta['fault_type'] = 'gear_pitting'
    elif 'gear_wear' in fname:
        meta['fault_type'] = 'gear_wear'

    signal = df[channel].values[:fs*10]

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    fault_label = {'health': '健康', 'gear_pitting': '点蚀', 'gear_wear': '磨损'}.get(meta['fault_type'], meta['fault_type'])
    title_suffix = f"{fault_label}"

    plot_time_domain(axes[0, 0], signal, fs, f'{channel} 时域波形 - {title_suffix}')
    plot_fft(axes[0, 1], signal, fs, f'{channel} FFT频谱 - {title_suffix}')

    rpm_approx = 1000
    plot_orderSpectrum(axes[1, 0], signal, rpm_approx, f'{channel} 阶次谱 - {title_suffix}')
    plot_envelope_spectrum(axes[1, 1], signal, fs, f'{channel} 包络谱 - {title_suffix}')

    plt.tight_layout()
    save_path = output_dir / f"{Path(filepath).stem}_{channel}_signal_analysis.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    return save_path

def create_summary_comparison(results_dir, output_dir):
    setup_chinese_font()

    csv_path = results_dir / "random_samples_features.csv"
    if not csv_path.exists():
        print("未找到CSV文件")
        return

    df = pd.read_csv(csv_path)

    sample_files = []
    for fault in ['health', 'gear_pitting', 'gear_wear']:
        subset = df[df['fault_type'] == fault]
        if len(subset) > 0:
            sample_files.append((fault, subset.iloc[0]['filename']))

    fig, axes = plt.subplots(len(sample_files), 2, figsize=(18, 6*len(sample_files)))

    if len(sample_files) == 1:
        axes = axes.reshape(1, -1)

    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")

    for i, (fault, fname) in enumerate(sample_files):
        filepath = data_root / fname
        if not filepath.exists():
            continue

        df_data = pd.read_csv(filepath)
        signal = df_data['motor_vibration_x'].values[:fs*10]

        plot_time_domain(axes[i, 0], signal, fs, f'{fault} 时域波形')
        plot_fft(axes[i, 1], signal, fs, f'{fault} FFT频谱')

    plt.tight_layout()
    save_path = output_dir / "fault_type_signal_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    return save_path

if __name__ == "__main__":
    from data_loader import get_matching_files
    from config import DATA_ROOT, SAMPLING_FREQ as fs

    results_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\quick_analysis_20260505_123111")
    output_dir = results_dir / "signal_figures"
    output_dir.mkdir(exist_ok=True)

    print("="*60)
    print("生成信号分析图表...")
    print("="*60)
    print(f"输出目录: {output_dir}")
    print()

    data_root = Path(DATA_ROOT)
    files = get_matching_files(data_root, ['health', 'gear_pitting', 'gear_wear'], ['L', 'M', 'H'], ['speed_circulation', 'torque_circulation'])

    selected = []
    for fault in ['health', 'gear_pitting', 'gear_wear']:
        fault_files = [f for f in files if fault in f]
        if fault_files:
            selected.append(fault_files[0])

    print(f"选择 {len(selected)} 个代表性文件...")

    for i, filepath in enumerate(selected):
        print(f"[{i+1}/{len(selected)}] 处理: {Path(filepath).name}")
        save_path = analyze_single_file(filepath, output_dir, 'motor_vibration_x')
        print(f"  已保存: {save_path}")

    print()
    print("生成故障类型对比图...")
    summary_path = create_summary_comparison(results_dir, output_dir)
    print(f"已保存: {summary_path}")

    print()
    print("="*60)
    print("信号分析图表完成!")
    print(f"输出目录: {output_dir}")
    print("="*60)
