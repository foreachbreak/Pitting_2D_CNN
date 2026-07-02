"""
正确的齿轮箱信号分析 - GMF、谐波、边带
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.fft import fft, fftfreq
from scipy.signal import hilbert, find_peaks

matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

FONT_TITLE = 24
FONT_LABEL = 18
FONT_LEGEND = 16
FONT_TICK = 14

fs = 12800
NUM_TEETH = 36

def rpm_to_gmf(rpm):
    return NUM_TEETH * rpm / 60

def rpm_to_shaft_freq(rpm):
    return rpm / 60

def setup_font():
    try:
        font_path = "C:\\Windows\\Fonts\\SimHei.ttf"
        matplotlib.font_manager.FontProperties(fname=font_path)
        matplotlib.font_manager.fontManager.addfont(font_path)
        plt.rcParams['font.sans-serif'] = ['SimHei']
    except:
        pass

def find_peaks_in_spectrum(xf, amplitude, height_ratio=0.1):
    height_threshold = height_ratio * np.max(amplitude)
    peaks, _ = find_peaks(amplitude, height=height_threshold, distance=5)
    return [(xf[p], amplitude[p]) for p in peaks]

def plot_gear_analysis(filepath, channel='motor_vibration_x', segment_seconds=5):
    setup_font()
    df = pd.read_csv(filepath)
    fname = Path(filepath).name
    signal = df[channel].values[:fs*segment_seconds]

    import re
    rpm_match = re.search(r'(\d+)rpm', fname)
    rpm = int(rpm_match.group(1)) if rpm_match else 1000

    gmf = rpm_to_gmf(rpm)
    shaft_freq = rpm_to_shaft_freq(rpm)

    n = len(signal)
    t = np.arange(n) / fs
    yf = fft(signal)
    xf = fftfreq(n, 1/fs)[:n//2]
    amplitude = 2.0/n * np.abs(yf[:n//2])

    analytic = hilbert(signal)
    envelope = np.abs(analytic)
    n_env = len(envelope)
    yf_env = fft(envelope)
    xf_env = fftfreq(n_env, 1/fs)[:n_env//2]
    amp_env = 2.0/n_env * np.abs(yf_env[:n_env//2])

    fig = plt.figure(figsize=(20, 16))

    ax1 = fig.add_subplot(3, 2, 1)
    ax1.plot(t, signal, linewidth=0.5, color='steelblue')
    ax1.set_title(f'时域波形\n{fname}', fontsize=FONT_TITLE, fontweight='bold')
    ax1.set_xlabel('时间 (s)', fontsize=FONT_LABEL)
    ax1.set_ylabel('幅值', fontsize=FONT_LABEL)
    ax1.tick_params(labelsize=FONT_TICK)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(3, 2, 2)
    ax2.plot(t, envelope, linewidth=0.5, color='red')
    ax2.set_title('包络信号', fontsize=FONT_TITLE, fontweight='bold')
    ax2.set_xlabel('时间 (s)', fontsize=FONT_LABEL)
    ax2.set_ylabel('幅值', fontsize=FONT_LABEL)
    ax2.tick_params(labelsize=FONT_TICK)
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(3, 2, 3)
    ax3.plot(xf, amplitude, linewidth=0.8, color='darkorange')
    ax3.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.0f}Hz')
    for h in [1, 2, 3]:
        ax3.axvline(x=gmf*h, color='red', linestyle=':', linewidth=1.5, label=f'GMF×{h}={gmf*h:.0f}Hz' if h==1 else None)
    ax3.set_title(f'FFT频谱 (转速={rpm}rpm, GMF={gmf:.0f}Hz)', fontsize=FONT_TITLE, fontweight='bold')
    ax3.set_xlabel('频率 (Hz)', fontsize=FONT_LABEL)
    ax3.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax3.set_xlim([0, min(6400, fs/2)])
    ax3.tick_params(labelsize=FONT_TICK)
    ax3.legend(fontsize=FONT_LEGEND)
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(3, 2, 4)
    ax4.plot(xf_env, amp_env, linewidth=0.8, color='green')
    peaks = find_peaks_in_spectrum(xf_env, amp_env, height_ratio=0.05)
    for freq, amp in peaks[:10]:
        ax4.annotate(f'{freq:.0f}Hz', xy=(freq, amp), fontsize=10,
                    xytext=(5, 5), textcoords='offset points')
        ax4.axvline(x=freq, color='gray', linestyle=':', alpha=0.5)
    ax4.set_title('包络谱 (标注特征频率)', fontsize=FONT_TITLE, fontweight='bold')
    ax4.set_xlabel('频率 (Hz)', fontsize=FONT_LABEL)
    ax4.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax4.set_xlim([0, 2000])
    ax4.tick_params(labelsize=FONT_TICK)
    ax4.grid(True, alpha=0.3)

    freq_range = 500
    ax5 = fig.add_subplot(3, 2, 5)
    mask = (xf >= gmf - freq_range) & (xf <= gmf + freq_range)
    ax5.plot(xf[mask], amplitude[mask], linewidth=1, color='purple')
    ax5.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.0f}Hz')
    for i in [-2, -1, 1, 2]:
        side_freq = gmf + i * shaft_freq
        ax5.axvline(x=side_freq, color='blue', linestyle=':', linewidth=1.5,
                   label=f'边带 {i:+d} ({side_freq:.0f}Hz)' if i in [-2, 2] else None)
    ax5.set_title(f'GMF附近频谱 (±500Hz边带分析)', fontsize=FONT_TITLE, fontweight='bold')
    ax5.set_xlabel('频率 (Hz)', fontsize=FONT_LABEL)
    ax5.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax5.tick_params(labelsize=FONT_TICK)
    ax5.legend(fontsize=FONT_LEGEND//2)
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(3, 2, 6)
    low_mask = xf < 500
    ax6.plot(xf[low_mask], amplitude[low_mask], linewidth=0.8, color='brown')
    ax6.axvline(x=shaft_freq, color='green', linestyle='--', linewidth=2, label=f'轴频={shaft_freq:.1f}Hz')
    ax6.axvline(x=2*shaft_freq, color='orange', linestyle=':', linewidth=1.5, label=f'2×轴频={2*shaft_freq:.1f}Hz')
    ax6.set_title('低频段 (轴频与2倍频)', fontsize=FONT_TITLE, fontweight='bold')
    ax6.set_xlabel('频率 (Hz)', fontsize=FONT_LABEL)
    ax6.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax6.tick_params(labelsize=FONT_TICK)
    ax6.legend(fontsize=FONT_LEGEND)
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig

def main():
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    output_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis\signal_figures")

    print("="*70)
    print("正确齿轮箱信号分析 - GMF/谐波/边带标注")
    print("="*70)
    print(f"齿轮齿数: {NUM_TEETH}")
    print(f"采样频率: {fs} Hz")
    print()

    test_files = [
        ('health', 'health_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('gear_pitting', 'gear_pitting_H_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('gear_wear', 'gear_wear_H_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('health', 'health_speed_circulation_20Nm-2000rpm.csv', 2000),
        ('gear_pitting', 'gear_pitting_H_speed_circulation_20Nm-2000rpm.csv', 2000),
        ('gear_wear', 'gear_wear_H_speed_circulation_20Nm-2000rpm.csv', 2000),
    ]

    for fault_name, fname, rpm in test_files:
        filepath = data_root / fname
        if not filepath.exists():
            print(f"文件不存在: {fname}")
            continue

        print(f"分析: {fname} (rpm={rpm}, GMF={rpm_to_gmf(rpm):.0f}Hz)")

        fig = plot_gear_analysis(filepath, 'motor_vibration_x', segment_seconds=5)
        save_path = output_dir / f"GEAR_{Path(filepath).stem}.png"
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  已保存: {save_path.name}")

    print()
    print("="*70)
    print("分析完成!")
    print("="*70)

if __name__ == "__main__":
    main()
