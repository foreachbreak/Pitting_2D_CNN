"""
基于理论设定曲线的点蚀故障振动特征分析
重点分析稳态区间：10-20s 和 40-50s
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy import signal
from pathlib import Path

matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

fs = 12800

def calculate_gmf(rpm):
    """计算GMF：输入轴转速 -> 中间轴转速 -> GMF"""
    input_rpm = rpm
    intermediate_rpm = input_rpm * 29 / 95  # 传动比 29/95
    gmf = intermediate_rpm * 36 / 60  # 36齿齿轮
    return gmf

def analyze_steady_segment(filepath, segment_start, segment_end, label):
    df = pd.read_csv(filepath)
    start_idx = int(segment_start * fs)
    end_idx = int(segment_end * fs)
    
    segment = df.iloc[start_idx:end_idx]
    vibration = segment['motor_vibration_x'].values
    t = np.linspace(segment_start, segment_end, len(vibration))
    
    fft_result = np.fft.fft(vibration)
    freqs = np.fft.fftfreq(len(vibration), 1/fs)
    positive_mask = freqs >= 0
    fft_magnitude = np.abs(fft_result[positive_mask])
    freqs_positive = freqs[positive_mask]
    
    analytic_signal = signal.hilbert(vibration)
    envelope = np.abs(analytic_signal)
    envelope_fft = np.fft.fft(envelope)
    envelope_magnitude = np.abs(envelope_fft[positive_mask])
    
    rpm_estimate = np.mean([712, 718, 716])
    gmf = calculate_gmf(rpm_estimate)
    
    return {
        'vibration': vibration,
        'time': t,
        'freqs': freqs_positive,
        'fft_magnitude': fft_magnitude,
        'envelope': envelope,
        'envelope_magnitude': envelope_magnitude,
        'gmf': gmf,
        'rpm': rpm_estimate,
        'label': label
    }

def plot_pitting_analysis():
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    output_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    health_file = data_root / 'health_speed_circulation_10Nm-1000rpm.csv'
    pitting_file = data_root / 'gear_pitting_H_speed_circulation_10Nm-1000rpm.csv'
    wear_file = data_root / 'gear_wear_H_speed_circulation_10Nm-1000rpm.csv'

    print("="*70)
    print("Pitting Fault Vibration Feature Analysis")
    print("="*70)

    health_10_20 = analyze_steady_segment(health_file, 10, 20, 'Health')
    pitting_10_20 = analyze_steady_segment(pitting_file, 10, 20, 'Gear Pitting H')
    wear_10_20 = analyze_steady_segment(wear_file, 10, 20, 'Gear Wear H')

    print(f"Estimated RPM: {health_10_20['rpm']:.0f} rpm")
    print(f"Estimated GMF: {health_10_20['gmf']:.1f} Hz")

    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    fig.suptitle(f'Pitting Fault Analysis - Steady State (10-20s, RPM={health_10_20["rpm"]:.0f}, GMF={health_10_20["gmf"]:.1f}Hz)', 
                fontsize=16, fontweight='bold')

    for i, data in enumerate([health_10_20, pitting_10_20, wear_10_20]):
        axes[i, 0].plot(data['time'], data['vibration'], linewidth=0.5)
        axes[i, 0].set_title(f'{data["label"]} - Time Domain', fontsize=12)
        axes[i, 0].set_xlabel('Time (s)')
        axes[i, 0].set_ylabel('Amplitude')
        axes[i, 0].grid(True, alpha=0.3)

        axes[i, 1].plot(data['freqs'][:4000], data['fft_magnitude'][:4000], linewidth=0.5)
        axes[i, 1].axvline(x=data['gmf'], color='red', linestyle='--', label=f'GMF={data["gmf"]:.1f}Hz')
        axes[i, 1].axvline(x=2*data['gmf'], color='orange', linestyle='--', label=f'2×GMF')
        axes[i, 1].axvline(x=3*data['gmf'], color='green', linestyle='--', label=f'3×GMF')
        axes[i, 1].set_xlim([0, 1000])
        axes[i, 1].set_title(f'{data["label"]} - FFT Spectrum', fontsize=12)
        axes[i, 1].set_xlabel('Frequency (Hz)')
        axes[i, 1].set_ylabel('Magnitude')
        axes[i, 1].legend()
        axes[i, 1].grid(True, alpha=0.3)

        axes[i, 2].plot(data['freqs'][:1000], data['envelope_magnitude'][:1000], linewidth=0.5)
        axes[i, 2].axvline(x=data['gmf'], color='red', linestyle='--', label=f'GMF')
        axes[i, 2].axvline(x=data['gmf']/36, color='blue', linestyle=':', label=f'Shaft Freq')
        axes[i, 2].set_xlim([0, 500])
        axes[i, 2].set_title(f'{data["label"]} - Envelope Spectrum', fontsize=12)
        axes[i, 2].set_xlabel('Frequency (Hz)')
        axes[i, 2].set_ylabel('Magnitude')
        axes[i, 2].legend()
        axes[i, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = output_dir / 'pitting_fault_analysis.png'
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print("\nPitting Fault Features Summary:")
    print("-"*40)
    
    pitting_rms = np.sqrt(np.mean(pitting_10_20['vibration']**2))
    health_rms = np.sqrt(np.mean(health_10_20['vibration']**2))
    print(f"RMS - Health: {health_rms:.4f}, Pitting: {pitting_rms:.4f} (Ratio: {pitting_rms/health_rms:.2f}x)")

    pitting_peak = np.max(np.abs(pitting_10_20['vibration']))
    health_peak = np.max(np.abs(health_10_20['vibration']))
    print(f"Peak - Health: {health_peak:.4f}, Pitting: {pitting_peak:.4f} (Ratio: {pitting_peak/health_peak:.2f}x)")

    gmf_bin = np.argmin(np.abs(pitting_10_20['freqs'] - pitting_10_20['gmf']))
    pitting_gmf_amp = pitting_10_20['fft_magnitude'][gmf_bin]
    health_gmf_amp = health_10_20['fft_magnitude'][gmf_bin]
    print(f"GMF Amplitude - Health: {health_gmf_amp:.1f}, Pitting: {pitting_gmf_amp:.1f} (Ratio: {pitting_gmf_amp/health_gmf_amp:.2f}x)")

    print(f"\nSaved: {save_path.name}")
    print("\n" + "="*70)

if __name__ == "__main__":
    plot_pitting_analysis()
