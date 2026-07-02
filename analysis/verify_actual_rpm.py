"""
使用实际转速分析 - 从speed通道提取真实转速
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

def analyze_and_plot(filepath):
    df = pd.read_csv(filepath)
    fname = filepath.name
    
    estimated_rpm = estimate_rpm_from_speed_channel(df['speed'].values)
    print(f"分析: {fname}")
    print(f"  实际转速: {estimated_rpm:.1f} rpm")
    
    if estimated_rpm is None:
        return
    
    intermediate_rpm = input_rpm_to_intermediate_rpm(estimated_rpm)
    gmf = intermediate_rpm_to_gmf(intermediate_rpm)
    intermediate_freq = intermediate_rpm / 60.0
    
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
    sorted_peaks = sorted(zip(peak_freqs, peak_amps), key=lambda x: x[1], reverse=True)
    
    print(f"  频谱峰值验证:")
    found_gmf = False
    for freq, amp in sorted_peaks[:5]:
        match = ""
        if abs(freq - gmf) < 15:
            match = "← GMF!"
            found_gmf = True
        elif abs(freq - 2*gmf) < 15:
            match = "← 2×GMF!"
        print(f"    {freq:>7.2f} Hz {match}")
    
    return found_gmf

def main():
    from pathlib import Path
    
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    
    test_files = [
        'health_speed_circulation_10Nm-1000rpm.csv',
        'gear_pitting_H_speed_circulation_10Nm-1000rpm.csv',
        'health_speed_circulation_20Nm-2000rpm.csv',
        'gear_pitting_H_speed_circulation_20Nm-2000rpm.csv',
    ]
    
    print("="*70)
    print("使用实际转速验证GMF")
    print("齿轮结构: 输入(29T) → 中间轴(95/36T) → 输出(90T)")
    print("="*70)
    
    for fname in test_files:
        filepath = data_root / fname
        if filepath.exists():
            analyze_and_plot(filepath)
            print()
        else:
            print(f"文件不存在: {fname}\n")
    
    print("="*70)

if __name__ == "__main__":
    main()
