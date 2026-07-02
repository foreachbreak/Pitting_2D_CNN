"""
完整齿轮箱信号分析 - 包含时域、频域、阶次谱、包络谱
齿轮结构: 输入(29T) → 中间轴(95/36T) → 输出(90T)
故障齿轮: 中间轴上的36齿齿轮
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.signal import hilbert, find_peaks
from scipy.signal import resample

INPUT_TEETH = 29
INTERMEDIATE_TEETH_LARGE = 95
INTERMEDIATE_TEETH_SMALL = 36
OUTPUT_TEETH = 90
fs = 12800

def estimate_rpm_from_speed_channel(speed_data):
    speed_binary = (speed_data > 2).astype(int)
    rising_edges = np.where(np.diff(speed_binary) > 0)[0]
    if len(rising_edges) < 10:
        return None
    periods = np.diff(rising_edges) / fs
    return np.mean(periods) ** -1 * 60

def input_rpm_to_intermediate_rpm(input_rpm):
    return input_rpm * INPUT_TEETH / INTERMEDIATE_TEETH_LARGE

def intermediate_rpm_to_gmf(intermediate_rpm):
    return intermediate_rpm * INTERMEDIATE_TEETH_SMALL / 60.0

def compute_order_spectrum(signal, input_rpm, samples_per_rev=128):
    intermediate_rpm = input_rpm_to_intermediate_rpm(input_rpm)
    shaft_freq = intermediate_rpm / 60.0
    n_blocks = len(signal) // samples_per_rev
    block_size = samples_per_rev
    n_fft = 512
    order_spectrum = np.zeros(n_fft // 2)
    
    for i in range(min(n_blocks, 50)):
        block = signal[i*block_size:(i+1)*block_size]
        if len(block) < block_size:
            continue
        resampled = resample(block, n_fft)
        yf = fft(resampled)
        amp = np.abs(yf[:n_fft//2])
        order_spectrum += amp
    
    order_spectrum = order_spectrum / (min(n_blocks, 50) + 1e-10)
    orders = np.linspace(0, 50, len(order_spectrum))
    return orders, order_spectrum

def plot_complete_analysis(filepath, channel='motor_vibration_x', segment_seconds=5):
    df = pd.read_csv(filepath)
    fname = filepath.name
    
    actual_rpm = estimate_rpm_from_speed_channel(df['speed'].values)
    if actual_rpm is None:
        print(f"  Cannot estimate RPM for {fname}")
        return False
    
    intermediate_rpm = input_rpm_to_intermediate_rpm(actual_rpm)
    gmf = intermediate_rpm_to_gmf(intermediate_rpm)
    intermediate_freq = intermediate_rpm / 60.0
    input_freq = actual_rpm / 60.0
    
    print(f"  RPM: {actual_rpm:.1f}, Interm: {intermediate_rpm:.1f}, GMF: {gmf:.1f}Hz")
    
    signal = df[channel].values[:fs*segment_seconds]
    n = len(signal)
    t = np.arange(n) / fs
    
    xf = fftfreq(n, 1/fs)[:n//2]
    amplitude = 2.0/n * np.abs(fft(signal)[:n//2])
    
    analytic = hilbert(signal)
    envelope = np.abs(analytic)
    n_env = len(envelope)
    xf_env = fftfreq(n_env, 1/fs)[:n_env//2]
    amp_env = 2.0/n_env * np.abs(fft(envelope)[:n_env//2])
    
    orders, order_amp = compute_order_spectrum(signal, actual_rpm)
    
    fig = plt.figure(figsize=(24, 16))
    
    ax1 = fig.add_subplot(3, 3, 1)
    ax1.plot(t, signal, linewidth=0.5, color='steelblue')
    ax1.set_title('Time Domain Waveform', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Amplitude', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    ax2 = fig.add_subplot(3, 3, 2)
    ax2.plot(orders, order_amp, linewidth=0.8, color='purple')
    ax2.axvline(x=1, color='green', linestyle='--', linewidth=2, label=f'1x Shaft={intermediate_freq:.2f}Hz')
    ax2.axvline(x=INTERMEDIATE_TEETH_SMALL, color='red', linestyle='--', linewidth=2, label=f'{INTERMEDIATE_TEETH_SMALL}x (GMF/Rev)')
    ax2.set_title('Order Spectrum', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Order', fontsize=12)
    ax2.set_ylabel('Amplitude', fontsize=12)
    ax2.set_xlim([0, 50])
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    ax3 = fig.add_subplot(3, 3, 3)
    mask_env = (xf_env >= 50) & (xf_env <= 800)
    ax3.plot(xf_env[mask_env], amp_env[mask_env], linewidth=0.8, color='green')
    env_peaks, _ = find_peaks(amp_env[mask_env], height=0.01*np.max(amp_env), distance=5)
    env_peak_freqs = xf_env[mask_env][env_peaks]
    env_peak_amps = amp_env[mask_env][env_peaks]
    sorted_env_peaks = sorted(zip(env_peak_freqs, env_peak_amps), key=lambda x: x[1], reverse=True)[:5]
    for freq, amp in sorted_env_peaks:
        ax3.annotate(f'{freq:.1f}Hz', xy=(freq, amp), fontsize=9)
        ax3.axvline(x=freq, color='gray', linestyle=':', alpha=0.5)
    ax3.set_title('Envelope Spectrum', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Frequency (Hz)', fontsize=12)
    ax3.set_ylabel('Amplitude', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    ax4 = fig.add_subplot(3, 3, 4)
    ax4.plot(xf, amplitude, linewidth=0.8, color='darkorange')
    ax4.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.1f}Hz')
    ax4.axvline(x=2*gmf, color='red', linestyle=':', linewidth=1.5, label=f'2xGMF')
    ax4.axvline(x=3*gmf, color='green', linestyle='--', linewidth=2, label=f'3xGMF={3*gmf:.1f}Hz')
    ax4.set_xlim([0, min(1500, fs/2)])
    ax4.set_title('FFT Spectrum (Full)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Frequency (Hz)', fontsize=12)
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    ax5 = fig.add_subplot(3, 3, 5)
    mask_gmf = (xf >= gmf-150) & (xf <= gmf+150)
    ax5.plot(xf[mask_gmf], amplitude[mask_gmf], linewidth=1, color='purple')
    ax5.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.1f}Hz')
    for i in range(-5, 6):
        if i == 0:
            continue
        side_freq = gmf + i * intermediate_freq
        if gmf-150 <= side_freq <= gmf+150:
            ax5.axvline(x=side_freq, color='blue', linestyle=':', alpha=0.5)
    ax5.set_title(f'GMF Sideband (+/-{intermediate_freq:.2f}Hz spacing)', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Frequency (Hz)', fontsize=12)
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)
    
    ax6 = fig.add_subplot(3, 3, 6)
    mask_low = xf < 100
    ax6.plot(xf[mask_low], amplitude[mask_low], linewidth=1, color='brown')
    ax6.axvline(x=input_freq, color='green', linestyle='--', linewidth=2, label=f'Input={input_freq:.2f}Hz')
    ax6.axvline(x=intermediate_freq, color='orange', linestyle='--', linewidth=2, label=f'Interm={intermediate_freq:.2f}Hz')
    ax6.axvline(x=2*intermediate_freq, color='purple', linestyle=':', linewidth=1.5, label=f'2x')
    ax6.set_title('Low Frequency (Shaft Freq)', fontsize=14, fontweight='bold')
    ax6.set_xlabel('Frequency (Hz)', fontsize=12)
    ax6.legend(fontsize=10)
    ax6.grid(True, alpha=0.3)
    
    ax7 = fig.add_subplot(3, 3, 7)
    mask_high = (xf >= 200) & (xf <= 600)
    if np.any(mask_high):
        ax7.plot(xf[mask_high], amplitude[mask_high], linewidth=0.8, color='cyan')
        ax7.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.1f}Hz')
    ax7.set_title('GMF Region (200-600Hz)', fontsize=14, fontweight='bold')
    ax7.set_xlabel('Frequency (Hz)', fontsize=12)
    ax7.legend(fontsize=10)
    ax7.grid(True, alpha=0.3)
    
    ax8 = fig.add_subplot(3, 3, 8)
    mask_high2 = (xf >= 600) & (xf <= 1200)
    if np.any(mask_high2):
        ax8.plot(xf[mask_high2], amplitude[mask_high2], linewidth=0.8, color='magenta')
        ax8.axvline(x=2*gmf, color='red', linestyle='--', linewidth=2, label=f'2xGMF={2*gmf:.1f}Hz')
        ax8.axvline(x=3*gmf, color='green', linestyle='--', linewidth=2, label=f'3xGMF={3*gmf:.1f}Hz')
    ax8.set_title('2nd/3rd GMF Harmonic Region', fontsize=14, fontweight='bold')
    ax8.set_xlabel('Frequency (Hz)', fontsize=12)
    ax8.legend(fontsize=10)
    ax8.grid(True, alpha=0.3)
    
    ax9 = fig.add_subplot(3, 3, 9)
    ax9.axis('off')
    info = f"""Gearbox Configuration:
{'-'*40}
Input Shaft:     {INPUT_TEETH} teeth
Intermediate:    {INTERMEDIATE_TEETH_LARGE}/{INTERMEDIATE_TEETH_SMALL} teeth
Output Shaft:    {OUTPUT_TEETH} teeth
{'-'*40}
Input RPM:       {actual_rpm:.1f}
Intermediate RPM: {intermediate_rpm:.1f}
Shaft Freq:      {intermediate_freq:.2f} Hz
GMF (36T):       {gmf:.1f} Hz
GMF x2:          {gmf*2:.1f} Hz
GMF x3:          {gmf*3:.1f} Hz
Sideband Space:  {intermediate_freq:.2f} Hz
{'-'*40}
File: {fname}
"""
    ax9.text(0.05, 0.95, info, transform=ax9.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    return fig, actual_rpm, gmf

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
    print("Complete Gearbox Signal Analysis")
    print("Time Domain + Order Spectrum + Envelope Spectrum + FFT")
    print("Gear: Input(29T) -> Intermediate(95/36T) -> Output(90T)")
    print("="*70)
    
    for fname in test_files:
        filepath = data_root / fname
        if not filepath.exists():
            print(f"\nFile not found: {fname}")
            continue
        
        print(f"\nAnalyzing: {fname}")
        fig, actual_rpm, gmf = plot_complete_analysis(filepath, 'motor_vibration_x', segment_seconds=5)
        
        if fig:
            save_path = output_dir / f"COMPLETE_{Path(filepath).stem}.png"
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            print(f"  Saved: {save_path.name}")
    
    print("\n" + "="*70)
    print("Analysis Complete!")
    print("="*70)

if __name__ == "__main__":
    main()
