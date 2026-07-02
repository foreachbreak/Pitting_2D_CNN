"""
正确齿轮箱信号分析 - 转频/GMF/谐波/边带/阶次谱
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.fft import fft, fftfreq
from scipy.signal import hilbert, find_peaks, resample

matplotlib.use('Agg')

fs = 12800
NUM_TEETH = 36

def rpm_to_hz(rpm):
    return rpm / 60.0

def rpm_to_gmf(rpm, teeth=NUM_TEETH):
    return teeth * rpm / 60.0

def setup_font():
    import matplotlib.font_manager as fm
    font_paths = [
        "C:\\Windows\\Fonts\\SimHei.ttf",
        "C:\\Windows\\Fonts\\msyh.ttc",
        "C:\\Windows\\Fonts\\simsun.ttc",
    ]
    for fp in font_paths:
        if Path(fp).exists():
            prop = fm.FontProperties(fname=fp)
            plt.rcParams['font.family'] = prop.get_name()
            plt.rcParams['axes.unicode_minus'] = False
            return prop
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False
    return None

def compute_order_spectrum(signal, rpm, samples_per_rev=128):
    shaft_freq = rpm_to_hz(rpm)
    n_blocks = len(signal) // samples_per_rev
    block_size = samples_per_rev
    n_fft = 512

    order_spectrum = np.zeros(n_fft // 2)

    for i in range(min(n_blocks, 100)):
        block = signal[i*block_size:(i+1)*block_size]
        if len(block) < block_size:
            continue
        resampled = resample(block, n_fft)
        yf = fft(resampled)
        amp = np.abs(yf[:n_fft//2])
        order_spectrum += amp

    order_spectrum = order_spectrum / (min(n_blocks, 100) + 1e-10)
    orders = np.linspace(0, 40, len(order_spectrum))
    return orders, order_spectrum

def find_peaks_in_spectrum(xf, amplitude, height_ratio=0.1, max_peaks=10):
    height_threshold = height_ratio * np.max(amplitude)
    peaks, _ = find_peaks(amplitude, height=height_threshold, distance=5)
    peaks = sorted(peaks, key=lambda p: amplitude[p], reverse=True)[:max_peaks]
    return [(xf[p], amplitude[p]) for p in peaks]

def plot_gear_analysis(filepath, channel='motor_vibration_x', segment_seconds=5):
    setup_font()
    df = pd.read_csv(filepath)
    fname = Path(filepath).name
    signal = df[channel].values[:fs*segment_seconds]

    import re
    rpm_match = re.search(r'(\d+)rpm', fname)
    rpm = int(rpm_match.group(1)) if rpm_match else 1000

    shaft_freq = rpm_to_hz(rpm)
    gmf = rpm_to_gmf(rpm)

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

    fig = plt.figure(figsize=(20, 20))

    title_fontsize = 14
    label_fontsize = 12
    legend_fontsize = 10

    ax1 = fig.add_subplot(4, 2, 1)
    ax1.plot(t, signal, linewidth=0.5, color='steelblue')
    ax1.set_title(f'Time Domain Waveform\n{fname}', fontsize=title_fontsize, fontweight='bold')
    ax1.set_xlabel('Time (s)', fontsize=label_fontsize)
    ax1.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax1.tick_params(labelsize=10)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(4, 2, 2)
    orders, order_amp = compute_order_spectrum(signal, rpm, samples_per_rev=128)
    ax2.plot(orders, order_amp, linewidth=0.8, color='purple')
    ax2.axvline(x=1, color='green', linestyle='--', linewidth=2, label=f'1x Shaft={shaft_freq:.1f}Hz')
    ax2.axvline(x=NUM_TEETH, color='red', linestyle='--', linewidth=2, label=f'{NUM_TEETH}x (GMF/Rev)')
    ax2.set_title(f'Order Spectrum (RPM={rpm}, Shaft={shaft_freq:.1f}Hz)', fontsize=title_fontsize, fontweight='bold')
    ax2.set_xlabel('Order', fontsize=label_fontsize)
    ax2.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax2.set_xlim([0, 40])
    ax2.tick_params(labelsize=10)
    ax2.legend(fontsize=legend_fontsize)
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(4, 2, 3)
    ax3.plot(xf, amplitude, linewidth=0.8, color='darkorange')
    ax3.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.0f}Hz')
    for h in [2, 3]:
        ax3.axvline(x=gmf*h, color='red', linestyle=':', linewidth=1.5, alpha=0.7)
    peaks = find_peaks_in_spectrum(xf, amplitude, height_ratio=0.05)
    for freq, amp in peaks[:5]:
        if freq > 50:
            ax3.annotate(f'{freq:.0f}', xy=(freq, amp), fontsize=9, xytext=(5, 5), textcoords='offset points')
    ax3.set_title('FFT Spectrum (GMF & Harmonics)', fontsize=title_fontsize, fontweight='bold')
    ax3.set_xlabel('Frequency (Hz)', fontsize=label_fontsize)
    ax3.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax3.set_xlim([0, min(4000, fs/2)])
    ax3.tick_params(labelsize=10)
    ax3.legend(fontsize=legend_fontsize)
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(4, 2, 4)
    mask = (xf_env >= 100) & (xf_env <= 2500)
    ax4.plot(xf_env[mask], amp_env[mask], linewidth=0.8, color='green')
    env_peaks = find_peaks_in_spectrum(xf_env[mask], amp_env[mask], height_ratio=0.1)
    for freq, amp in env_peaks[:8]:
        ax4.annotate(f'{freq:.0f}Hz', xy=(freq, amp), fontsize=9, xytext=(5, 5), textcoords='offset points')
        ax4.axvline(x=freq, color='gray', linestyle=':', alpha=0.5)
    ax4.set_title('Envelope Spectrum', fontsize=title_fontsize, fontweight='bold')
    ax4.set_xlabel('Frequency (Hz)', fontsize=label_fontsize)
    ax4.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax4.tick_params(labelsize=10)
    ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(4, 2, 5)
    freq_range = 600
    mask = (xf >= gmf - freq_range) & (xf <= gmf + freq_range)
    ax5.plot(xf[mask], amplitude[mask], linewidth=1, color='purple')
    ax5.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.0f}Hz')
    for i in range(-6, 7):
        if i == 0:
            continue
        side_freq = gmf + i * shaft_freq
        if gmf - freq_range <= side_freq <= gmf + freq_range:
            style = '-' if i in [-2, 2] else ':'
            alpha = 0.8 if i in [-2, 2] else 0.4
            ax5.axvline(x=side_freq, color='blue', linestyle=style, linewidth=1.5, alpha=alpha)
    ax5.set_title(f'GMF Sideband Analysis (±{freq_range}Hz)', fontsize=title_fontsize, fontweight='bold')
    ax5.set_xlabel('Frequency (Hz)', fontsize=label_fontsize)
    ax5.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax5.tick_params(labelsize=10)
    ax5.legend(fontsize=legend_fontsize)
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(4, 2, 6)
    low_mask = xf < 200
    ax6.plot(xf[low_mask], amplitude[low_mask], linewidth=1, color='brown')
    ax6.axvline(x=shaft_freq, color='green', linestyle='--', linewidth=2, label=f'1x={shaft_freq:.1f}Hz')
    ax6.axvline(x=2*shaft_freq, color='orange', linestyle='--', linewidth=2, label=f'2x={2*shaft_freq:.1f}Hz')
    ax6.axvline(x=3*shaft_freq, color='purple', linestyle=':', linewidth=1.5, label=f'3x={3*shaft_freq:.1f}Hz')
    ax6.set_title('Low Frequency (Shaft Frequency)', fontsize=title_fontsize, fontweight='bold')
    ax6.set_xlabel('Frequency (Hz)', fontsize=label_fontsize)
    ax6.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax6.tick_params(labelsize=10)
    ax6.legend(fontsize=legend_fontsize)
    ax6.grid(True, alpha=0.3)

    ax7 = fig.add_subplot(4, 2, 7)
    high_mask = (xf >= 2000) & (xf <= 4000)
    if np.any(high_mask):
        ax7.plot(xf[high_mask], amplitude[high_mask], linewidth=0.8, color='cyan')
        ax7.axvline(x=gmf*2, color='red', linestyle='--', linewidth=2, label=f'2xGMF={gmf*2:.0f}Hz')
        ax7.axvline(x=gmf*3, color='red', linestyle=':', linewidth=1.5, label=f'3xGMF={gmf*3:.0f}Hz')
    ax7.set_title('High Frequency (GMF x2/x3)', fontsize=title_fontsize, fontweight='bold')
    ax7.set_xlabel('Frequency (Hz)', fontsize=label_fontsize)
    ax7.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax7.tick_params(labelsize=10)
    ax7.legend(fontsize=legend_fontsize)
    ax7.grid(True, alpha=0.3)

    ax8 = fig.add_subplot(4, 2, 8)
    ax8.axis('off')
    info_text = f"""Analysis Parameters:
{'-'*40}
Gear Teeth: {NUM_TEETH}
Sampling Rate: {fs} Hz
RPM: {rpm}
Shaft Freq: {shaft_freq:.2f} Hz
GMF: {gmf:.1f} Hz
GMF x2: {gmf*2:.1f} Hz
GMF x3: {gmf*3:.1f} Hz
Sideband Spacing: ±{shaft_freq:.2f} Hz
{'-'*40}"""
    ax8.text(0.1, 0.9, info_text, transform=ax8.transAxes, fontsize=12,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    return fig

def main():
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    output_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis\signal_figures")

    print("="*70)
    print("Gearbox Signal Analysis - Shaft/GMF/Harmonic/Sideband/Order")
    print("="*70)
    print(f"Gear Teeth: {NUM_TEETH}")
    print(f"Sampling Rate: {fs} Hz")
    print()

    test_files = [
        ('health', 'health_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('gear_pitting_H', 'gear_pitting_H_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('gear_wear_H', 'gear_wear_H_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('health', 'health_speed_circulation_20Nm-2000rpm.csv', 2000),
        ('gear_pitting_H', 'gear_pitting_H_speed_circulation_20Nm-2000rpm.csv', 2000),
        ('gear_wear_H', 'gear_wear_H_speed_circulation_20Nm-2000rpm.csv', 2000),
    ]

    for fault_name, fname, rpm in test_files:
        filepath = data_root / fname
        if not filepath.exists():
            print(f"File not found: {fname}")
            continue

        print(f"\nAnalyzing: {fname}")
        print(f"  RPM: {rpm}")
        print(f"  Shaft Freq: {rpm_to_hz(rpm):.2f} Hz")
        print(f"  GMF: {rpm_to_gmf(rpm):.1f} Hz")

        fig = plot_gear_analysis(filepath, 'motor_vibration_x', segment_seconds=5)
        save_path = output_dir / f"PROPER_{Path(filepath).stem}.png"
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  Saved: {save_path.name}")

    print()
    print("="*70)
    print("Analysis Complete!")
    print("="*70)

if __name__ == "__main__":
    main()
