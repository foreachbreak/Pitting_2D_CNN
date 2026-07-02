"""
正确分析 - 从speed通道提取实际转速进行分析
齿轮结构: 输入(29T) → 中间轴(95/36T) → 输出(90T)
故障齿轮: 中间轴上的36齿齿轮
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.signal import hilbert, find_peaks

INPUT_TEETH = 29
INTERMEDIATE_TEETH_LARGE = 95
INTERMEDIATE_TEETH_SMALL = 36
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

def plot_analysis(filepath):
    from pathlib import Path
    df = pd.read_csv(filepath)
    fname = filepath.name
    
    actual_rpm = estimate_rpm_from_speed_channel(df['speed'].values)
    if actual_rpm is None:
        print(f"无法估计 {fname} 的转速")
        return
    
    intermediate_rpm = input_rpm_to_intermediate_rpm(actual_rpm)
    gmf = intermediate_rpm_to_gmf(intermediate_rpm)
    intermediate_freq = intermediate_rpm / 60.0
    
    print(f"\n分析: {fname}")
    print(f"  实际转速: {actual_rpm:.1f} rpm")
    print(f"  中间轴转速: {intermediate_rpm:.1f} rpm")
    print(f"  GMF (36齿): {gmf:.1f} Hz")
    
    signal = df['motor_vibration_x'].values[:fs*5]
    n = len(signal)
    t = np.arange(n) / fs
    xf = fftfreq(n, 1/fs)[:n//2]
    amplitude = 2.0/n * np.abs(fft(signal)[:n//2])
    
    fig = plt.figure(figsize=(20, 12))
    
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(t, signal, linewidth=0.5)
    ax1.set_title(f'Time Domain Waveform', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(xf, amplitude, linewidth=0.8)
    ax2.axvline(x=gmf, color='red', linestyle='--', linewidth=2, label=f'GMF={gmf:.1f}Hz')
    ax2.axvline(x=2*gmf, color='red', linestyle=':', linewidth=1.5, label=f'2×GMF')
    ax2.axvline(x=3*gmf, color='green', linestyle='--', linewidth=2, label=f'3×GMF={3*gmf:.1f}Hz')
    ax2.set_xlim([0, 1000])
    ax2.set_title(f'FFT Spectrum (GMF={gmf:.1f}Hz)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Frequency (Hz)', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    ax3 = fig.add_subplot(2, 2, 3)
    mask = (xf >= gmf-100) & (xf <= gmf+100)
    ax3.plot(xf[mask], amplitude[mask], linewidth=1, color='purple')
    ax3.axvline(x=gmf, color='red', linestyle='--', linewidth=2)
    for i in range(-5, 6):
        if i == 0:
            continue
        side_freq = gmf + i * intermediate_freq
        if gmf-100 <= side_freq <= gmf+100:
            ax3.axvline(x=side_freq, color='blue', linestyle=':', alpha=0.5)
    ax3.set_title(f'GMF Sideband Analysis (spacing={intermediate_freq:.2f}Hz)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Frequency (Hz)', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    info = f"""File: {fname}
Input RPM: {actual_rpm:.1f}
Interm RPM: {intermediate_rpm:.1f}
GMF (36T): {gmf:.1f} Hz
Sideband Spacing: {intermediate_freq:.2f} Hz
"""
    ax4.text(0.1, 0.9, info, fontsize=12, fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    output_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis\signal_figures")
    save_path = output_dir / f"ACTUAL_{Path(filepath).stem}.png"
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  保存: {save_path.name}")

def main():
    from pathlib import Path
    
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    
    test_files = [
        'health_speed_circulation_10Nm-1000rpm.csv',
        'gear_pitting_H_speed_circulation_10Nm-1000rpm.csv',
        'gear_wear_H_speed_circulation_10Nm-1000rpm.csv',
        'health_speed_circulation_20Nm-2000rpm.csv',
        'gear_pitting_H_speed_circulation_20Nm-2000rpm.csv',
        'gear_wear_H_speed_circulation_20Nm-2000rpm.csv',
    ]
    
    print("="*70)
    print("使用实际转速分析 - 从speed通道提取")
    print("齿轮结构: 输入(29T) → 中间轴(95/36T) → 输出(90T)")
    print("="*70)
    
    for fname in test_files:
        filepath = data_root / fname
        if filepath.exists():
            plot_analysis(filepath)
        else:
            print(f"\n文件不存在: {fname}")
    
    print("\n" + "="*70)
    print("分析完成!")
    print("="*70)

if __name__ == "__main__":
    main()
