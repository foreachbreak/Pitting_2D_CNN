"""
正确齿轮箱信号分析 - 基于实际结构
输入轴(29齿) → 中间轴(95/36齿) → 输出轴(90齿)
故障齿轮: 中间轴上的36齿齿轮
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

INPUT_TEETH = 29
INTERMEDIATE_TEETH_LARGE = 95
INTERMEDIATE_TEETH_SMALL = 36  
OUTPUT_TEETH = 90

def input_rpm_to_intermediate_rpm(input_rpm):
    return input_rpm * INPUT_TEETH / INTERMEDIATE_TEETH_LARGE

def intermediate_rpm_to_gmf(intermediate_rpm):
    return intermediate_rpm * INTERMEDIATE_TEETH_SMALL / 60.0

def input_rpm_to_gmf(input_rpm):
    intermediate_rpm = input_rpm_to_intermediate_rpm(input_rpm)
    return intermediate_rpm_to_gmf(intermediate_rpm)

def input_rpm_to_intermediate_freq(input_rpm):
    return input_rpm_to_intermediate_rpm(input_rpm) / 60.0

def setup_font():
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

def compute_order_spectrum(signal, input_rpm, samples_per_rev=128):
    intermediate_rpm = input_rpm_to_intermediate_rpm(input_rpm)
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
    input_rpm = int(rpm_match.group(1)) if rpm_match else 1000

    intermediate_rpm = input_rpm_to_intermediate_rpm(input_rpm)
    gmf = intermediate_rpm_to_gmf(intermediate_rpm)
    intermediate_freq = intermediate_rpm / 60.0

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
    orders, order_amp = compute_order_spectrum(signal, input_rpm, samples_per_rev=128)
    ax2.plot(orders, order_amp, linewidth=0.8, color='purple')
    ax2.axvline(x=1, color='green', linestyle='--', linewidth=2, label=f'1x Interm={intermediate_freq:.2f}Hz')
    ax2.axvline(x=INTERMEDIATE_TEETH_SMALL, color='red', linestyle='--', linewidth=2, label=f'{INTERMEDIATE_TEETH_SMALL}x (GMF/Rev)')
    ax2.set_title(f'Order Spectrum (Input={input_rpm}rpm, Interm={intermediate_rpm:.1f}rpm)', fontsize=title_fontsize, fontweight='bold')
    ax2.set_xlabel('Order', fontsize=label_fontsize)
    ax2.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax2.set_xlim([0, 40])
    ax2.tick_params(labelsize=10)
    ax2.legend(fontsize=legend_fontsize)
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(4, 2, 3)
    ax3.plot(xf, amplitude, linewidth=0.8, color='darkorange')
    ax3.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.1f}Hz')
    for h in [2, 3]:
        ax3.axvline(x=gmf*h, color='red', linestyle=':', linewidth=1.5, alpha=0.7)
    peaks = find_peaks_in_spectrum(xf, amplitude, height_ratio=0.05)
    for freq, amp in peaks[:5]:
        if freq > 50:
            ax3.annotate(f'{freq:.0f}', xy=(freq, amp), fontsize=9, xytext=(5, 5), textcoords='offset points')
    ax3.set_title(f'FFT Spectrum (GMF={gmf:.1f}Hz)', fontsize=title_fontsize, fontweight='bold')
    ax3.set_xlabel('Frequency (Hz)', fontsize=label_fontsize)
    ax3.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax3.set_xlim([0, min(2000, fs/2)])
    ax3.tick_params(labelsize=10)
    ax3.legend(fontsize=legend_fontsize)
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(4, 2, 4)
    mask = (xf_env >= 100) & (xf_env <= 1500)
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
    freq_range = 200
    mask = (xf >= gmf - freq_range) & (xf <= gmf + freq_range)
    ax5.plot(xf[mask], amplitude[mask], linewidth=1, color='purple')
    ax5.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.1f}Hz')
    for i in range(-6, 7):
        if i == 0:
            continue
        side_freq = gmf + i * intermediate_freq
        if gmf - freq_range <= side_freq <= gmf + freq_range:
            style = '-' if i in [-2, 2] else ':'
            alpha = 0.8 if i in [-2, 2] else 0.4
            ax5.axvline(x=side_freq, color='blue', linestyle=style, linewidth=1.5, alpha=alpha)
    ax5.set_title(f'GMF Sideband Analysis (±{freq_range}Hz, spacing={intermediate_freq:.2f}Hz)', fontsize=title_fontsize, fontweight='bold')
    ax5.set_xlabel('Frequency (Hz)', fontsize=label_fontsize)
    ax5.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax5.tick_params(labelsize=10)
    ax5.legend(fontsize=legend_fontsize)
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(4, 2, 6)
    low_mask = xf < 100
    ax6.plot(xf[low_mask], amplitude[low_mask], linewidth=1, color='brown')
    input_freq = input_rpm / 60.0
    ax6.axvline(x=input_freq, color='green', linestyle='--', linewidth=2, label=f'Input={input_freq:.2f}Hz')
    ax6.axvline(x=intermediate_freq, color='orange', linestyle='--', linewidth=2, label=f'Interm={intermediate_freq:.2f}Hz')
    ax6.set_title('Low Frequency (Shaft Frequencies)', fontsize=title_fontsize, fontweight='bold')
    ax6.set_xlabel('Frequency (Hz)', fontsize=label_fontsize)
    ax6.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax6.tick_params(labelsize=10)
    ax6.legend(fontsize=legend_fontsize)
    ax6.grid(True, alpha=0.3)

    ax7 = fig.add_subplot(4, 2, 7)
    high_mask = (xf >= 300) & (xf <= 800)
    if np.any(high_mask):
        ax7.plot(xf[high_mask], amplitude[high_mask], linewidth=0.8, color='cyan')
        ax7.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.1f}Hz')
        ax7.axvline(x=gmf*2, color='red', linestyle=':', linewidth=1.5, label=f'2xGMF={gmf*2:.1f}Hz')
    ax7.set_title('GMF and 2xGMF Region', fontsize=title_fontsize, fontweight='bold')
    ax7.set_xlabel('Frequency (Hz)', fontsize=label_fontsize)
    ax7.set_ylabel('Amplitude', fontsize=label_fontsize)
    ax7.tick_params(labelsize=10)
    ax7.legend(fontsize=legend_fontsize)
    ax7.grid(True, alpha=0.3)

    ax8 = fig.add_subplot(4, 2, 8)
    ax8.axis('off')
    info_text = f"""Gearbox Configuration:
{'-'*45}
Input Shaft:    {INPUT_TEETH} teeth
Interm Shaft:   {INTERMEDIATE_TEETH_LARGE}/{INTERMEDIATE_TEETH_SMALL} teeth
Output Shaft:   {OUTPUT_TEETH} teeth
{'-'*45}
Input RPM:      {input_rpm} rpm
Interm RPM:     {intermediate_rpm:.1f} rpm
Interm Freq:    {intermediate_freq:.2f} Hz
GMF (36 teeth): {gmf:.1f} Hz
GMF x2:         {gmf*2:.1f} Hz
Sideband Spacing: ±{intermediate_freq:.2f} Hz
{'-'*45}"""
    ax8.text(0.1, 0.9, info_text, transform=ax8.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    return fig, input_rpm, gmf

def main():
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    output_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis\signal_figures")

    print("="*70)
    print("CORRECTED Gearbox Signal Analysis")
    print("Input(29T) -> Intermediate(95/36T) -> Output(90T)")
    print("Fault on 36-tooth gear on Intermediate Shaft")
    print("="*70)
    print(f"Sampling Rate: {fs} Hz")
    print()

    test_files = [
        ('health', 'health_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('gear_pitting_H', 'gear_pitting_H_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('gear_wear_H', 'gear_wear_H_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('health', 'health_speed_circulation_20Nm-2000rpm.csv', 2000),
        ('gear_pitting_H', 'gear_pitting_H_speed_circulation_20Nm-2000rpm.csv', 2000),
        ('gear_wear_H', 'gear_wear_H_speed_circulation_20Nm-2000rpm.csv', 2000),
        ('health', 'health_speed_circulation_10Nm-3000rpm.csv', 3000),
        ('gear_pitting_H', 'gear_pitting_H_speed_circulation_10Nm-3000rpm.csv', 3000),
        ('gear_wear_H', 'gear_wear_H_speed_circulation_10Nm-3000rpm.csv', 3000),
    ]

    for fault_name, fname, input_rpm in test_files:
        filepath = data_root / fname
        if not filepath.exists():
            print(f"File not found: {fname}")
            continue

        intermediate_rpm = input_rpm_to_intermediate_rpm(input_rpm)
        gmf = intermediate_rpm_to_gmf(intermediate_rpm)

        print(f"\nAnalyzing: {fname}")
        print(f"  Input RPM: {input_rpm}")
        print(f"  Intermediate RPM: {intermediate_rpm:.1f}")
        print(f"  GMF (36T gear): {gmf:.1f} Hz")

        fig, _, _ = plot_gear_analysis(filepath, 'motor_vibration_x', segment_seconds=5)
        save_path = output_dir / f"CORRECT_{Path(filepath).stem}.png"
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  Saved: {save_path.name}")

    print()
    print("="*70)
    print("Analysis Complete!")
    print("="*70)

if __name__ == "__main__":
    main()
