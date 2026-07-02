"""
从speed通道提取实际转速并验证GMF
"""
import pandas as pd
import numpy as np
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks

INPUT_TEETH = 29
INTERMEDIATE_TEETH_LARGE = 95
INTERMEDIATE_TEETH_SMALL = 36

def estimate_rpm_from_speed_channel(speed_data, fs=12800):
    speed_binary = (speed_data > 2).astype(int)
    rising_edges = np.where(np.diff(speed_binary) > 0)[0]
    if len(rising_edges) < 2:
        return None
    
    periods = np.diff(rising_edges) / fs
    avg_period = np.mean(periods)
    shaft_freq = 1 / avg_period
    return shaft_freq * 60

def input_rpm_to_intermediate_rpm(input_rpm):
    return input_rpm * INPUT_TEETH / INTERMEDIATE_TEETH_LARGE

def intermediate_rpm_to_gmf(intermediate_rpm):
    return intermediate_rpm * INTERMEDIATE_TEETH_SMALL / 60.0

def analyze_file(filepath):
    df = pd.read_csv(filepath)
    fname = filepath.name
    
    estimated_rpm = estimate_rpm_from_speed_channel(df['speed'].values)
    print(f"\n{'='*60}")
    print(f"文件: {fname}")
    
    if estimated_rpm is not None:
        print(f"从speed通道估计转速: {estimated_rpm:.1f} rpm")
    else:
        print("无法从speed通道估计转速")
    
    import re
    rpm_match = re.search(r'(\d+)rpm', fname)
    nominal_rpm = int(rpm_match.group(1)) if rpm_match else 0
    print(f"文件名标称转速: {nominal_rpm} rpm")
    
    for rpm_source, rpm_value in [('标称', nominal_rpm), ('估计', estimated_rpm)]:
        if rpm_value is None or rpm_value == 0:
            continue
        
        intermediate_rpm = input_rpm_to_intermediate_rpm(rpm_value)
        gmf = intermediate_rpm_to_gmf(intermediate_rpm)
        intermediate_freq = intermediate_rpm / 60.0
        
        print(f"\n{rpm_source}转速 {rpm_value:.1f} rpm:")
        print(f"  中间轴转速: {intermediate_rpm:.1f} rpm")
        print(f"  GMF (36齿): {gmf:.1f} Hz")
        print(f"  中间轴转频: {intermediate_freq:.2f} Hz")
    
    signal = df['motor_vibration_x'].values[:fs*5]
    n = len(signal)
    xf = fftfreq(n, 1/fs)[:n//2]
    yf = fft(signal)
    amplitude = 2.0/n * np.abs(yf[:n//2])
    
    peaks, _ = find_peaks(amplitude, height=0.005*np.max(amplitude), distance=10)
    peak_freqs = xf[peaks]
    peak_amps = amplitude[peaks]
    sorted_peaks = sorted(zip(peak_freqs, peak_amps), key=lambda x: x[1], reverse=True)[:10]
    
    print(f"\n频谱主要峰值:")
    for freq, amp in sorted_peaks:
        print(f"  {freq:>8.2f} Hz  ({amp*1000:.2f} ×10^-3)")

def main():
    from pathlib import Path
    
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    
    test_files = [
        'health_speed_circulation_10Nm-1000rpm.csv',
        'gear_pitting_H_speed_circulation_10Nm-1000rpm.csv',
        'health_speed_circulation_20Nm-2000rpm.csv',
    ]
    
    print("="*70)
    print("转速估计与GMF验证")
    print("齿轮结构: 输入(29T) → 中间轴(95/36T) → 输出(90T)")
    print("="*70)
    
    for fname in test_files:
        filepath = data_root / fname
        if filepath.exists():
            analyze_file(filepath)
        else:
            print(f"\n文件不存在: {fname}")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
