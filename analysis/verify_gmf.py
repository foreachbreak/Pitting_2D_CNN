"""
验证GMF计算正确性 - 通过实际数据频谱验证
"""
import pandas as pd
import numpy as np
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks

INPUT_TEETH = 29
INTERMEDIATE_TEETH_LARGE = 95
INTERMEDIATE_TEETH_SMALL = 36

def input_rpm_to_intermediate_rpm(input_rpm):
    return input_rpm * INPUT_TEETH / INTERMEDIATE_TEETH_LARGE

def intermediate_rpm_to_gmf(intermediate_rpm):
    return intermediate_rpm * INTERMEDIATE_TEETH_SMALL / 60.0

def verify_gmf(filepath, expected_input_rpm):
    df = pd.read_csv(filepath)
    signal = df['motor_vibration_x'].values[:12800*2]
    
    n = len(signal)
    fs = 12800
    xf = fftfreq(n, 1/fs)[:n//2]
    yf = fft(signal)
    amplitude = 2.0/n * np.abs(yf[:n//2])
    
    peaks, _ = find_peaks(amplitude, height=0.01*np.max(amplitude), distance=10)
    peak_freqs = xf[peaks]
    peak_amps = amplitude[peaks]
    
    sorted_peaks = sorted(zip(peak_freqs, peak_amps), key=lambda x: x[1], reverse=True)[:10]
    
    intermediate_rpm = input_rpm_to_intermediate_rpm(expected_input_rpm)
    expected_gmf = intermediate_rpm_to_gmf(intermediate_rpm)
    
    print(f"\n{'='*60}")
    print(f"验证文件: {filepath.name}")
    print(f"输入转速: {expected_input_rpm} rpm")
    print(f"中间轴转速: {intermediate_rpm:.2f} rpm")
    print(f"理论GMF (36齿): {expected_gmf:.2f} Hz")
    print(f"{'='*60}")
    print(f"频谱峰值 (从高到低):")
    print(f"{'频率(Hz)':<12} {'幅度':<10} {'与GMF关系':<20}")
    print(f"{'-'*45}")
    
    found_gmf = False
    for freq, amp in sorted_peaks[:8]:
        if abs(freq - expected_gmf) < 10:
            print(f"{freq:>10.2f} Hz {amp:>10.4f}  →  理论GMF! ✓")
            found_gmf = True
        elif abs(freq - 2*expected_gmf) < 10:
            print(f"{freq:>10.2f} Hz {amp:>10.4f}  →  2×GMF!")
        elif abs(freq - 3*expected_gmf) < 10:
            print(f"{freq:>10.2f} Hz {amp:>10.4f}  →  3×GMF!")
        else:
            print(f"{freq:>10.2f} Hz {amp:>10.4f}")
    
    if found_gmf:
        print(f"\n✓ 验证通过：在 {expected_gmf:.2f} Hz 附近找到峰值")
    else:
        print(f"\n✗ 未找到GMF峰值，请检查数据")
    
    return found_gmf

def main():
    import sys
    from pathlib import Path
    
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    
    test_cases = [
        ('health_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('gear_pitting_H_speed_circulation_10Nm-1000rpm.csv', 1000),
        ('health_speed_circulation_20Nm-2000rpm.csv', 2000),
        ('gear_pitting_H_speed_circulation_20Nm-2000rpm.csv', 2000),
        ('health_speed_circulation_10Nm-3000rpm.csv', 3000),
        ('gear_pitting_H_speed_circulation_10Nm-3000rpm.csv', 3000),
    ]
    
    print("\n" + "="*70)
    print("GMF计算验证 - 理论值 vs 实际频谱峰值")
    print("齿轮结构: 输入(29T) → 中间轴(95/36T) → 输出(90T)")
    print("="*70)
    
    all_passed = True
    for fname, rpm in test_cases:
        filepath = data_root / fname
        if not filepath.exists():
            print(f"文件不存在: {fname}")
            continue
        if not verify_gmf(filepath, rpm):
            all_passed = False
    
    print("\n" + "="*70)
    if all_passed:
        print("✓ 所有验证通过！GMF计算正确！")
    else:
        print("✗ 部分验证失败，请检查")
    print("="*70)

if __name__ == "__main__":
    main()
