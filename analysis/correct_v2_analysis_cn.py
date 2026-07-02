"""
正确分析 - STFT时频分析 + 阶次谱 + 包络谱 - 中文版
变转速工况需要时频分析
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.fft import fft, fftfreq
from scipy.signal import hilbert, find_peaks, stft
from scipy.signal import resample

matplotlib.use('Agg')

INPUT_TEETH = 29
INTERMEDIATE_TEETH_LARGE = 95
INTERMEDIATE_TEETH_SMALL = 36
OUTPUT_TEETH = 90
fs = 12800

def setup_chinese_font():
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False

def estimate_instantaneous_rpm(speed_data, fs=12800):
    speed_binary = (speed_data > 2).astype(int)
    rising_edges = np.where(np.diff(speed_binary) > 0)[0]
    if len(rising_edges) < 2:
        return None, None
    periods = np.diff(rising_edges) / fs
    freq = 1 / periods
    rpm = freq * 60
    times = rising_edges[1:] / fs
    return times, rpm

def compute_order_normalized_spectrum(signal, fs=12800, samples_per_rev=256):
    n_fft = 512
    n_blocks = len(signal) // samples_per_rev
    order_spectrum = np.zeros(n_fft // 2)
    for i in range(min(n_blocks, 30)):
        block = signal[i*samples_per_rev:(i+1)*samples_per_rev]
        if len(block) < samples_per_rev:
            continue
        resampled_block = resample(block, n_fft)
        yf = fft(resampled_block)
        order_spectrum += np.abs(yf[:n_fft//2])
    order_spectrum = order_spectrum / (min(n_blocks, 30) + 1e-10)
    orders = np.linspace(0, 50, len(order_spectrum))
    return orders, order_spectrum

def plot_correct_analysis(filepath, channel='motor_vibration_x', segment_seconds=10):
    setup_chinese_font()
    df = pd.read_csv(filepath)
    fname = filepath.name

    signal = df[channel].values[:fs*segment_seconds]
    speed = df['speed'].values[:fs*segment_seconds]
    t = np.arange(len(signal)) / fs

    times, rpms = estimate_instantaneous_rpm(speed, fs)

    avg_rpm = np.mean(rpms) if rpms is not None else 0
    min_rpm = np.min(rpms) if rpms is not None else 0
    max_rpm = np.max(rpms) if rpms is not None else 0
    interm_rpm_avg = avg_rpm * INPUT_TEETH / INTERMEDIATE_TEETH_LARGE
    gmf_avg = interm_rpm_avg * INTERMEDIATE_TEETH_SMALL / 60.0
    gmf_min = (min_rpm * INPUT_TEETH / INTERMEDIATE_TEETH_LARGE) * INTERMEDIATE_TEETH_SMALL / 60.0
    gmf_max = (max_rpm * INPUT_TEETH / INTERMEDIATE_TEETH_LARGE) * INTERMEDIATE_TEETH_SMALL / 60.0
    interm_freq = interm_rpm_avg / 60.0

    print(f"  RPM range: {min_rpm:.0f}-{max_rpm:.0f}, Avg: {avg_rpm:.1f}")
    print(f"  GMF range: {gmf_min:.0f}-{gmf_max:.0f} Hz, Avg: {gmf_avg:.1f} Hz")

    fig = plt.figure(figsize=(24, 18))

    ax1 = fig.add_subplot(3, 3, 1)
    ax1.plot(t, signal, linewidth=0.3, color='steelblue')
    ax1.set_title(u'\u65f6\u57df\u6ce2\u5f62', fontsize=14, fontweight='bold')
    ax1.set_xlabel(u'\u65f6\u95f4 (s)', fontsize=12)
    ax1.set_ylabel(u'\u5e45\u503c', fontsize=12)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(3, 3, 2)
    if times is not None:
        ax2.plot(times, rpms, linewidth=1, color='green')
        ax2.axhline(y=avg_rpm, color='red', linestyle='--', linewidth=1.5, label=f'Avg={avg_rpm:.0f}rpm')
        ax2.set_title(u'\u77ed\u65f6\u8f6c\u901f (Speed Channel)', fontsize=14, fontweight='bold')
        ax2.set_xlabel(u'\u65f6\u95f4 (s)', fontsize=12)
        ax2.set_ylabel('RPM', fontsize=12)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=10)

    ax3 = fig.add_subplot(3, 3, 3)
    f_stft, t_stft, Zxx = stft(signal, fs, nperseg=1024, noverlap=768)
    Z_mag = np.abs(Zxx)
    ax3.pcolormesh(t_stft, f_stft, Z_mag, shading='gouraud', cmap='viridis')
    ax3.axhline(y=gmf_avg, color='red', linestyle='--', linewidth=2, label=f'Avg GMF={gmf_avg:.0f}Hz')
    ax3.set_title('STFT ' + u'\u65f6\u9891\u8c31\u8c31', fontsize=14, fontweight='bold')
    ax3.set_xlabel(u'\u65f6\u95f4 (s)', fontsize=12)
    ax3.set_ylabel(u'\u9891\u7387 (Hz)', fontsize=12)
    ax3.set_ylim([0, 2000])
    ax3.legend(fontsize=10, loc='upper right')

    ax4 = fig.add_subplot(3, 3, 4)
    orders, order_amp = compute_order_normalized_spectrum(signal, fs)
    ax4.plot(orders, order_amp, linewidth=0.8, color='purple')
    ax4.axvline(x=INTERMEDIATE_TEETH_SMALL, color='red', linestyle='--', linewidth=2, label=f'{INTERMEDIATE_TEETH_SMALL}x (GMF/Rev)')
    ax4.axvline(x=1, color='green', linestyle=':', linewidth=1.5, label='1x (Shaft)')
    ax4.set_title(u'\u9636\u6b21\u8c31', fontsize=14, fontweight='bold')
    ax4.set_xlabel(u'\u9636\u6b21', fontsize=12)
    ax4.set_ylabel(u'\u5e45\u503c', fontsize=12)
    ax4.set_xlim([0, 50])
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(3, 3, 5)
    analytic = hilbert(signal)
    envelope = np.abs(analytic)
    n_env = len(envelope)
    xf_env = fftfreq(n_env, 1/fs)[:n_env//2]
    amp_env = 2.0/n_env * np.abs(fft(envelope)[:n_env//2])
    mask_env = (xf_env >= 50) & (xf_env <= 1000)
    ax5.plot(xf_env[mask_env], amp_env[mask_env], linewidth=0.8, color='green')
    env_peaks, _ = find_peaks(amp_env[mask_env], height=0.01*np.max(amp_env), distance=5)
    env_peak_freqs = xf_env[mask_env][env_peaks]
    env_peak_amps = amp_env[mask_env][env_peaks]
    sorted_peaks = sorted(zip(env_peak_freqs, env_peak_amps), key=lambda x: x[1], reverse=True)[:8]
    for freq, amp in sorted_peaks:
        ax5.annotate(f'{freq:.0f}Hz', xy=(freq, amp), fontsize=9)
        ax5.axvline(x=freq, color='gray', linestyle=':', alpha=0.5)
    ax5.set_title(u'\u5305\u7ed2\u8c31', fontsize=14, fontweight='bold')
    ax5.set_xlabel(u'\u9891\u7387 (Hz)', fontsize=12)
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(3, 3, 6)
    n = len(signal)
    xf = fftfreq(n, 1/fs)[:n//2]
    amplitude = 2.0/n * np.abs(fft(signal)[:n//2])
    ax6.plot(xf, amplitude, linewidth=0.8, color='darkorange')
    peaks, _ = find_peaks(amplitude, height=0.02*np.max(amplitude), distance=10)
    peak_freqs = xf[peaks]
    peak_amps = amplitude[peaks]
    sorted_peaks = sorted(zip(peak_freqs, peak_amps), key=lambda x: x[1], reverse=True)[:10]
    for freq, amp in sorted_peaks:
        ax6.annotate(f'{freq:.0f}', xy=(freq, amp), fontsize=8)
    ax6.axvspan(gmf_min, gmf_max, alpha=0.3, color='red', label=f'GMF: {gmf_min:.0f}-{gmf_max:.0f}Hz')
    ax6.set_xlim([0, 2000])
    ax6.set_title('FFT ' + u'\u9891\u8c31', fontsize=14, fontweight='bold')
    ax6.set_xlabel(u'\u9891\u7387 (Hz)', fontsize=12)
    ax6.legend(fontsize=10)
    ax6.grid(True, alpha=0.3)

    ax7 = fig.add_subplot(3, 3, 7)
    f_stft, t_stft, Zxx = stft(signal, fs, nperseg=1024, noverlap=768)
    Z_mag = np.abs(Zxx)
    ax7.pcolormesh(t_stft, f_stft, Z_mag, shading='gouraud', cmap='viridis')
    ax7.axhline(y=gmf_avg, color='red', linestyle='--', linewidth=2, label=f'Avg GMF={gmf_avg:.0f}Hz')
    ax7.fill_between([0, t_stft.max()], gmf_min, gmf_max, alpha=0.3, color='red', label='GMF Range')
    ax7.set_title('STFT ' + u'\u65f6\u9891\u8c31 + GMF\u8303\u56f4', fontsize=14, fontweight='bold')
    ax7.set_xlabel(u'\u65f6\u95f4 (s)', fontsize=12)
    ax7.set_ylabel(u'\u9891\u7387 (Hz)', fontsize=12)
    ax7.set_ylim([0, 800])
    ax7.legend(fontsize=10)

    ax8 = fig.add_subplot(3, 3, 8)
    mask_low = xf < 100
    ax8.plot(xf[mask_low], amplitude[mask_low], linewidth=1, color='brown')
    ax8.axvline(x=interm_freq, color='red', linestyle='--', linewidth=2, label=f'Shaft={interm_freq:.2f}Hz')
    ax8.set_title(u'\u4f4e\u9891\u533a\u95f4 (\u8f74\u9891)', fontsize=14, fontweight='bold')
    ax8.set_xlabel(u'\u9891\u7387 (Hz)', fontsize=12)
    ax8.legend(fontsize=10)
    ax8.grid(True, alpha=0.3)

    ax9 = fig.add_subplot(3, 3, 9)
    ax9.axis('off')

    info = f"""Gearbox Configuration:
{'-'*45}
Input Shaft:        {INPUT_TEETH} teeth
Intermediate Gear:  {INTERMEDIATE_TEETH_LARGE}/{INTERMEDIATE_TEETH_SMALL} teeth
Output Shaft:       {OUTPUT_TEETH} teeth
{'-'*45}
Variable Speed Analysis:
  RPM Range:   {min_rpm:.0f} - {max_rpm:.0f} rpm
  Avg RPM:     {avg_rpm:.1f} rpm
  Shaft Freq:  {interm_freq:.2f} Hz
{'-'*45}
GMF (36T gear) - Varies with speed:
  GMF Range:   {gmf_min:.0f} - {gmf_max:.0f} Hz
  Avg GMF:     {gmf_avg:.1f} Hz
{'-'*45}
NOTE: VARIABLE SPEED operation
Use STFT for time-frequency analysis
{'-'*45}
File: {fname}
"""
    ax9.text(0.02, 0.98, info, transform=ax9.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    return fig, avg_rpm, gmf_avg

def main():
    from pathlib import Path

    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    output_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis\signal_figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    test_files = [
        'health_speed_circulation_10Nm-1000rpm.csv',
        'gear_pitting_H_speed_circulation_10Nm-1000rpm.csv',
        'gear_wear_H_speed_circulation_10Nm-1000rpm.csv',
        'health_speed_circulation_20Nm-2000rpm.csv',
        'gear_pitting_H_speed_circulation_20Nm-2000rpm.csv',
        'gear_wear_H_speed_circulation_20Nm-2000rpm.csv',
    ]

    print("="*70)
    print("CORRECT Analysis - STFT Time-Frequency + Order + Envelope")
    print("Variable Speed Operation - Do NOT use fixed GMF!")
    print("Gear: Input(29T) -> Intermediate(95/36T) -> Output(90T)")
    print("="*70)

    for fname in test_files:
        filepath = data_root / fname
        if not filepath.exists():
            print(f"\nFile not found: {fname}")
            continue

        print(f"\nAnalyzing: {fname}")
        fig, avg_rpm, gmf_avg = plot_correct_analysis(filepath, 'motor_vibration_x', segment_seconds=10)

        if fig:
            save_path = output_dir / f"CORRECT_V2_CN_{Path(filepath).stem}.png"
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            print(f"  Saved: {save_path.name}")

    print("\n" + "="*70)
    print("Analysis Complete!")
    print("="*70)

if __name__ == "__main__":
    main()
