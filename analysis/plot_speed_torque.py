"""
绘制转速变动图和扭矩变动图
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

fs = 12800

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

def plot_speed_torque_variation():
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    output_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    speed_files = [
        ('health_speed_circulation_10Nm-1000rpm.csv', 'Health', '10Nm-1000rpm'),
        ('health_speed_circulation_20Nm-2000rpm.csv', 'Health', '20Nm-2000rpm'),
        ('gear_pitting_H_speed_circulation_10Nm-1000rpm.csv', 'Gear Pitting H', '10Nm-1000rpm'),
        ('gear_wear_H_speed_circulation_10Nm-1000rpm.csv', 'Gear Wear H', '10Nm-1000rpm'),
    ]

    torque_files = [
        ('health_torque_circulation_1000rpm_10Nm.csv', 'Health', '1000rpm-10Nm'),
        ('health_torque_circulation_2000rpm_20Nm.csv', 'Health', '2000rpm-20Nm'),
        ('gear_pitting_H_torque_circulation_1000rpm_10Nm.csv', 'Gear Pitting H', '1000rpm-10Nm'),
        ('gear_wear_H_torque_circulation_1000rpm_10Nm.csv', 'Gear Wear H', '1000rpm-10Nm'),
    ]

    print("="*70)
    print("Plotting Speed and Torque Variation")
    print("="*70)

    fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))
    fig1.suptitle('Speed Circulation Mode - Speed & Torque Variation', fontsize=16, fontweight='bold')

    for idx, (fname, label, condition) in enumerate(speed_files):
        filepath = data_root / fname
        if not filepath.exists():
            print(f"File not found: {fname}")
            continue

        df = pd.read_csv(filepath)
        segment = df.iloc[:fs*10]

        torque = segment['torque'].values * 6
        t = np.arange(len(torque)) / fs

        times, rpms = estimate_instantaneous_rpm(segment['speed'].values, fs)

        ax = axes1[idx // 2, idx % 2]
        ax2 = ax.twinx()

        ax.plot(times, rpms, 'b-', linewidth=1, label='RPM')
        ax2.plot(t, torque, 'r-', linewidth=1, alpha=0.7, label='Torque (Nm)')

        ax.set_xlabel('Time (s)', fontsize=11)
        ax.set_ylabel('RPM', color='blue', fontsize=11)
        ax2.set_ylabel('Torque (Nm)', color='red', fontsize=11)
        ax.tick_params(axis='y', labelcolor='blue')
        ax2.tick_params(axis='y', labelcolor='red')
        ax.set_title(f'{label} - {condition}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        print(f"Speed: {fname}")
        print(f"  RPM range: {np.min(rpms):.0f}-{np.max(rpms):.0f}")
        print(f"  Torque range: {np.min(torque):.1f}-{np.max(torque):.1f} Nm")

    plt.tight_layout()
    save_path1 = output_dir / 'speed_variation.png'
    fig1.savefig(save_path1, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig1)
    print(f"\nSaved: {save_path1.name}")

    fig2, axes2 = plt.subplots(2, 2, figsize=(16, 12))
    fig2.suptitle('Torque Circulation Mode - Speed & Torque Variation', fontsize=16, fontweight='bold')

    for idx, (fname, label, condition) in enumerate(torque_files):
        filepath = data_root / fname
        if not filepath.exists():
            print(f"File not found: {fname}")
            continue

        df = pd.read_csv(filepath)
        segment = df.iloc[:fs*10]

        torque = segment['torque'].values * 6
        t = np.arange(len(torque)) / fs

        times, rpms = estimate_instantaneous_rpm(segment['speed'].values, fs)

        ax = axes2[idx // 2, idx % 2]
        ax2 = ax.twinx()

        ax.plot(times, rpms, 'b-', linewidth=1, label='RPM')
        ax2.plot(t, torque, 'r-', linewidth=1, alpha=0.7, label='Torque (Nm)')

        ax.set_xlabel('Time (s)', fontsize=11)
        ax.set_ylabel('RPM', color='blue', fontsize=11)
        ax2.set_ylabel('Torque (Nm)', color='red', fontsize=11)
        ax.tick_params(axis='y', labelcolor='blue')
        ax2.tick_params(axis='y', labelcolor='red')
        ax.set_title(f'{label} - {condition}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        print(f"Torque: {fname}")
        print(f"  RPM range: {np.min(rpms):.0f}-{np.max(rpms):.0f}")
        print(f"  Torque range: {np.min(torque):.1f}-{np.max(torque):.1f} Nm")

    plt.tight_layout()
    save_path2 = output_dir / 'torque_variation.png'
    fig2.savefig(save_path2, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig2)
    print(f"Saved: {save_path2.name}")

    print("\n" + "="*70)
    print("Done!")
    print("="*70)

if __name__ == "__main__":
    plot_speed_torque_variation()
