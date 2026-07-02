"""
Debug: 检查转速估计和数据
"""
import pandas as pd
import numpy as np
from pathlib import Path

data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")

test_file = data_root / "health_speed_circulation_10Nm-1000rpm.csv"
df = pd.read_csv(test_file)

print("Columns:", df.columns.tolist())
print("Data shape:", df.shape)
print("\nFirst 10 rows of speed channel:")
print(df['speed'].values[:10])
print("\nSpeed channel statistics:")
print("  Min:", df['speed'].min())
print("  Max:", df['speed'].max())
print("  Mean:", df['speed'].mean())

speed_data = df['speed'].values
speed_binary = (speed_data > 2).astype(int)
rising_edges = np.where(np.diff(speed_binary) > 0)[0]
print(f"\nNumber of rising edges found: {len(rising_edges)}")
print("First 10 rising edge positions:", rising_edges[:10])

if len(rising_edges) >= 2:
    periods = np.diff(rising_edges) / 12800
    print("\nFirst 10 periods (samples):", np.diff(rising_edges[:10]))
    print("First 10 periods (seconds):", periods[:10])
    avg_period = np.mean(periods)
    freq = 1 / avg_period
    rpm = freq * 60
    print(f"\nAverage period: {avg_period:.6f} s")
    print(f"Frequency: {freq:.2f} Hz")
    print(f"RPM: {rpm:.1f}")
