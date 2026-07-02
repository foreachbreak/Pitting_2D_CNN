"""
按照官方MATLAB代码绘制速度变化图和扭矩变化图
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
total_duration = 60

def process_speed_official(speed_data, fs):
    """按照官方MATLAB代码处理速度通道"""
    speed_binary = np.copy(speed_data)
    speed_binary[speed_binary <= 2] = 0
    speed_binary[speed_binary > 2] = 1

    diff_binary = np.diff(speed_binary)
    rising_edges_index = np.where(diff_binary == 1)[0]

    if len(rising_edges_index) < 2:
        return None, None

    time = np.linspace(0, total_duration, len(speed_data))
    rising_time_point = time[rising_edges_index]

    period = np.diff(rising_time_point)
    frequency = 1 / period
    speed = frequency * 60

    mean_time_point = (rising_time_point[:-1] + rising_time_point[1:]) / 2
    mean_time_point = mean_time_point[1:]

    min_len = min(len(mean_time_point), len(speed))
    return mean_time_point[:min_len], speed[:min_len]

def plot_official_figures():
    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")
    output_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("Official Method - Speed and Torque Variation")
    print("="*70)

    fig1, axes1 = plt.subplots(2, 2, figsize=(13, 6))
    fig1.suptitle('Speed Circulation Mode - Speed Variation', fontsize=14, fontweight='bold')

    speed_files = [
        ('health_speed_circulation_10Nm-1000rpm.csv', 'Health', '10Nm-1000rpm'),
        ('health_speed_circulation_20Nm-2000rpm.csv', 'Health', '20Nm-2000rpm'),
        ('gear_pitting_H_speed_circulation_10Nm-1000rpm.csv', 'Gear Pitting H', '10Nm-1000rpm'),
        ('gear_wear_H_speed_circulation_10Nm-1000rpm.csv', 'Gear Wear H', '10Nm-1000rpm'),
    ]

    for idx, (fname, label, condition) in enumerate(speed_files):
        filepath = data_root / fname
        if not filepath.exists():
            print(f"File not found: {fname}")
            continue

        df = pd.read_csv(filepath)
        segment = df.iloc[:fs*10]

        times, rpms = process_speed_official(segment['speed'].values, fs)

        ax = axes1[idx // 2, idx % 2]
        ax.plot(times, rpms, 'b-', linewidth=1.5)
        ax.set_xlabel('Time(s)', fontsize=11)
        ax.set_ylabel('Speed(rpm)', fontsize=11)
        ax.set_title(f'{label} - {condition}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        print(f"Speed: {fname}")
        print(f"  RPM range: {np.min(rpms):.0f}-{np.max(rpms):.0f}")

    plt.tight_layout()
    save_path1 = output_dir / 'speed_variation_official.png'
    fig1.savefig(save_path1, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig1)
    print(f"\nSaved: {save_path1.name}")

    fig2, axes2 = plt.subplots(2, 2, figsize=(13, 6))
    fig2.suptitle('Speed Circulation Mode - Torque Variation', fontsize=14, fontweight='bold')

    for idx, (fname, label, condition) in enumerate(speed_files):
        filepath = data_root / fname
        if not filepath.exists():
            continue

        df = pd.read_csv(filepath)
        segment = df.iloc[:fs*10]

        torque = segment['torque'].values * 6
        time = np.linspace(0, total_duration, len(torque))

        ax = axes2[idx // 2, idx % 2]
        ax.plot(time, torque, 'r-', linewidth=0.5)
        ax.set_xlabel('Time(s)', fontsize=11)
        ax.set_ylabel('Torque(Nm)', fontsize=11)
        ax.set_title(f'{label} - {condition}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        print(f"Torque: {fname}")
        print(f"  Torque range: {np.min(torque):.1f}-{np.max(torque):.1f} Nm")

    plt.tight_layout()
    save_path2 = output_dir / 'torque_variation_official.png'
    fig2.savefig(save_path2, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig2)
    print(f"Saved: {save_path2.name}")

    fig3, axes3 = plt.subplots(2, 2, figsize=(13, 6))
    fig3.suptitle('Torque Circulation Mode - Speed Variation', fontsize=14, fontweight='bold')

    torque_files = [
        ('health_torque_circulation_1000rpm_10Nm.csv', 'Health', '1000rpm-10Nm'),
        ('health_torque_circulation_2000rpm_20Nm.csv', 'Health', '2000rpm-20Nm'),
        ('gear_pitting_H_torque_circulation_1000rpm_10Nm.csv', 'Gear Pitting H', '1000rpm-10Nm'),
        ('gear_wear_H_torque_circulation_1000rpm_10Nm.csv', 'Gear Wear H', '1000rpm-10Nm'),
    ]

    for idx, (fname, label, condition) in enumerate(torque_files):
        filepath = data_root / fname
        if not filepath.exists():
            continue

        df = pd.read_csv(filepath)
        segment = df.iloc[:fs*10]

        times, rpms = process_speed_official(segment['speed'].values, fs)

        ax = axes3[idx // 2, idx % 2]
        ax.plot(times, rpms, 'b-', linewidth=1.5)
        ax.set_xlabel('Time(s)', fontsize=11)
        ax.set_ylabel('Speed(rpm)', fontsize=11)
        ax.set_title(f'{label} - {condition}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        print(f"Torque Mode Speed: {fname}")
        print(f"  RPM range: {np.min(rpms):.0f}-{np.max(rpms):.0f}")

    plt.tight_layout()
    save_path3 = output_dir / 'torque_mode_speed_variation_official.png'
    fig3.savefig(save_path3, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig3)
    print(f"Saved: {save_path3.name}")

    fig4, axes4 = plt.subplots(2, 2, figsize=(13, 6))
    fig4.suptitle('Torque Circulation Mode - Torque Variation', fontsize=14, fontweight='bold')

    for idx, (fname, label, condition) in enumerate(torque_files):
        filepath = data_root / fname
        if not filepath.exists():
            continue

        df = pd.read_csv(filepath)
        segment = df.iloc[:fs*10]

        torque = segment['torque'].values * 6
        time = np.linspace(0, total_duration, len(torque))

        ax = axes4[idx // 2, idx % 2]
        ax.plot(time, torque, 'r-', linewidth=0.5)
        ax.set_xlabel('Time(s)', fontsize=11)
        ax.set_ylabel('Torque(Nm)', fontsize=11)
        ax.set_title(f'{label} - {condition}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        print(f"Torque Mode Torque: {fname}")
        print(f"  Torque range: {np.min(torque):.1f}-{np.max(torque):.1f} Nm")

    plt.tight_layout()
    save_path4 = output_dir / 'torque_mode_torque_variation_official.png'
    fig4.savefig(save_path4, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig4)
    print(f"Saved: {save_path4.name}")

    print("\n" + "="*70)
    print("Done!")
    print("="*70)

if __name__ == "__main__":
    plot_official_figures()
