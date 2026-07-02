"""
Debug: 分析转速随时间的变化
"""
import pandas as pd
import numpy as np
from pathlib import Path

data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")

test_file = data_root / "health_speed_circulation_10Nm-1000rpm.csv"
df = pd.read_csv(test_file)

fs = 12800
speed_data = df['speed'].values

speed_binary = (speed_data > 2).astype(int)
rising_edges = np.where(np.diff(speed_binary) > 0)[0]

print(f"Total rising edges: {len(rising_edges)}")
print(f"Data duration: {len(speed_data)/fs:.1f} seconds")

time_windows = 10
window_size = len(speed_data) // time_windows

print("\nInstantaneous RPM over time:")
for i in range(time_windows):
    start_idx = i * window_size
    end_idx = (i + 1) * window_size
    
    window_edges = rising_edges[(rising_edges >= start_idx) & (rising_edges < end_idx)]
    
    if len(window_edges) >= 2:
        periods = np.diff(window_edges) / fs
        avg_period = np.mean(periods)
        freq = 1 / avg_period
        rpm = freq * 60
        t_start = start_idx / fs
        t_end = end_idx / fs
        print(f"  t={t_start:.0f}-{t_end:.0f}s: {len(window_edges)} edges, RPM={rpm:.1f}")
    else:
        t_start = start_idx / fs
        t_end = end_idx / fs
        print(f"  t={t_start:.0f}-{t_end:.0f}s: {len(window_edges)} edges (too few)")
