"""
完整信号分析 - 每个小类别都分析
"""
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy import signal as sig
from scipy.fft import fft, fftfreq
from scipy.signal import hilbert

matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

FONT_TITLE = 24
FONT_LABEL = 18
FONT_LEGEND = 16
FONT_TICK = 14

fs = 12800

def setup_chinese_font():
    try:
        font_path = "C:\\Windows\\Fonts\\SimHei.ttf"
        matplotlib.font_manager.FontProperties(fname=font_path)
        matplotlib.font_manager.fontManager.addfont(font_path)
        plt.rcParams['font.sans-serif'] = ['SimHei']
    except:
        pass

def get_all_categories():
    categories = []
    for fault in ['health', 'gear_pitting', 'gear_wear']:
        for severity in ['L', 'M', 'H', None]:
            for mode in ['speed_circulation', 'torque_circulation']:
                categories.append((fault, severity, mode))
    return categories

def get_files_for_category(data_root, fault, severity, mode):
    import re
    data_root = Path(data_root)
    all_files = list(data_root.glob("*.csv"))

    matched = []
    for f in all_files:
        name = f.stem

        if fault == 'health':
            if severity is not None:
                continue
            if mode == 'speed_circulation':
                if not re.search(r'health_speed_circulation_\d+Nm-\d+rpm', name):
                    continue
            else:
                if not re.search(r'health_torque_circulation_\d+rpm_\d+Nm', name):
                    continue
        else:
            pattern = f'{fault}_{severity}_{mode}'
            if pattern not in name:
                continue

        matched.append(str(f))

    return matched[:2]

def plot_signal_analysis_single(ax_time, ax_fft, ax_order, ax_env, signal, fs, title_prefix):
    t = np.arange(len(signal)) / fs

    ax_time.plot(t, signal, linewidth=0.5, color='steelblue')
    ax_time.set_title(f'{title_prefix}\n时域波形', fontsize=FONT_TITLE, fontweight='bold')
    ax_time.set_xlabel('时间 (s)', fontsize=FONT_LABEL)
    ax_time.set_ylabel('幅值', fontsize=FONT_LABEL)
    ax_time.tick_params(axis='both', labelsize=FONT_TICK)
    ax_time.grid(True, alpha=0.3)

    n = len(signal)
    yf = fft(signal)
    xf = fftfreq(n, 1/fs)[:n//2]
    amplitude = 2.0/n * np.abs(yf[:n//2])

    ax_fft.plot(xf, amplitude, linewidth=0.8, color='darkorange')
    ax_fft.set_title('FFT频谱', fontsize=FONT_TITLE, fontweight='bold')
    ax_fft.set_xlabel('频率 (Hz)', fontsize=FONT_LABEL)
    ax_fft.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax_fft.set_xlim([0, fs/2])
    ax_fft.tick_params(axis='both', labelsize=FONT_TICK)
    ax_fft.grid(True, alpha=0.3)

    rpm = 1000
    samples_per_rev = int(60 * fs / rpm)
    if len(signal) > samples_per_rev:
        block = signal[:len(signal)//samples_per_rev * samples_per_rev]
        resampled = sig.resample(block, len(block)//samples_per_rev * 100)
        n2 = len(resampled)
        yf2 = fft(resampled)
        xf2 = fftfreq(n2, 1/100)[:n2//2]
        amp2 = np.abs(yf2[:n2//2])
        order = xf2 * 60 / rpm
        ax_order.plot(order, amp2, linewidth=0.8, color='purple')
        ax_order.set_xlim([0, 10])

    ax_order.set_title('阶次谱', fontsize=FONT_TITLE, fontweight='bold')
    ax_order.set_xlabel('阶次', fontsize=FONT_LABEL)
    ax_order.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax_order.tick_params(axis='both', labelsize=FONT_TICK)
    ax_order.grid(True, alpha=0.3)

    analytic = hilbert(signal)
    envelope = np.abs(analytic)
    n3 = len(envelope)
    yf3 = fft(envelope)
    xf3 = fftfreq(n3, 1/fs)[:n3//2]
    amp3 = 2.0/n3 * np.abs(yf3[:n3//2])

    ax_env.plot(xf3, amp3, linewidth=0.8, color='red')
    ax_env.set_title('包络谱', fontsize=FONT_TITLE, fontweight='bold')
    ax_env.set_xlabel('频率 (Hz)', fontsize=FONT_LABEL)
    ax_env.set_ylabel('幅度', fontsize=FONT_LABEL)
    ax_env.set_xlim([0, 2000])
    ax_env.tick_params(axis='both', labelsize=FONT_TICK)
    ax_env.grid(True, alpha=0.3)

def main():
    from data_loader import get_matching_files

    setup_chinese_font()

    results_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results\full_analysis")
    results_dir.mkdir(parents=True, exist_ok=True)

    output_dir = results_dir / "signal_figures"
    output_dir.mkdir(exist_ok=True)

    data_root = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")

    print("="*70)
    print("完整信号分析 - 每个小类别")
    print("="*70)
    print(f"输出目录: {output_dir}")
    print()

    categories = get_all_categories()
    print(f"共 {len(categories)} 个小类别")
    print()

    fault_names = {'health': '健康', 'gear_pitting': '点蚀', 'gear_wear': '磨损'}
    severity_names = {'L': '轻度', 'M': '中度', 'H': '重度', None: ''}
    mode_names = {'speed_circulation': '速度循环', 'torque_circulation': '扭矩循环'}

    for fault, severity, mode in categories:
        print(f"处理: {fault} {severity} {mode}")

        files = get_files_for_category(data_root, fault, severity, mode)
        if not files:
            print(f"  [无数据]")
            continue

        for filepath in files:
            fname = Path(filepath).name
            df = pd.read_csv(filepath)
            signal = df['motor_vibration_x'].values[:fs*10]

            label = f"{fault_names.get(fault, fault)} {severity_names.get(severity, '')} {mode_names.get(mode, mode)}"

            fig, axes = plt.subplots(2, 2, figsize=(18, 12))
            plot_signal_analysis_single(
                axes[0, 0], axes[0, 1],
                axes[1, 0], axes[1, 1],
                signal, fs, label
            )

            plt.tight_layout()
            save_path = output_dir / f"{Path(filepath).stem}_analysis.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
            print(f"  已保存: {fname}")

        print()

    print("="*70)
    print("生成类别对比汇总图...")
    print("="*70)

    create_comparison_figures(data_root, output_dir, results_dir)

    print()
    print("="*70)
    print("分析完成!")
    print(f"输出目录: {output_dir}")
    print("="*70)

def create_comparison_figures(data_root, output_dir, results_dir):
    setup_chinese_font()

    data_root = Path(data_root)

    fault_types = ['health', 'gear_pitting', 'gear_wear']
    severities = ['L', 'M', 'H']
    modes = ['speed_circulation', 'torque_circulation']

    print("\n生成故障类型对比图...")
    for mode in modes:
        fig, axes = plt.subplots(3, 4, figsize=(24, 18))
        mode_label = '速度循环' if mode == 'speed_circulation' else '扭矩循环'

        for i, fault in enumerate(fault_types):
            for j, sev in enumerate(severities):
                ax = axes[i, j]

                if fault == 'health' and sev != 'L':
                    ax.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=20)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    continue

                severity = None if fault == 'health' else sev
                files = get_files_for_category(data_root, fault, severity, mode)
                if not files:
                    ax.text(0.5, 0.5, '无数据', ha='center', va='center', fontsize=20)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    continue

                df = pd.read_csv(files[0])
                signal = df['motor_vibration_x'].values[:fs*5]

                t = np.arange(len(signal)) / fs
                ax.plot(t, signal, linewidth=0.5, color='steelblue')
                ax.set_title(f'{fault} {sev if sev else "N"}', fontsize=FONT_TITLE, fontweight='bold')
                ax.tick_params(axis='both', labelsize=FONT_TICK)
                ax.grid(True, alpha=0.3)

                ax2 = axes[i, 3]
                n = len(signal)
                yf = fft(signal)
                xf = fftfreq(n, 1/fs)[:n//2]
                amplitude = 2.0/n * np.abs(yf[:n//2])
                ax2.plot(xf, amplitude, linewidth=0.8, color='darkorange')
                ax2.set_xlim([0, fs/2])
                ax2.set_title('FFT', fontsize=FONT_TITLE, fontweight='bold')
                ax2.tick_params(axis='both', labelsize=FONT_TICK)
                ax2.grid(True, alpha=0.3)

        plt.suptitle(f'{mode_label} - 各故障类型对比', fontsize=FONT_TITLE + 4, fontweight='bold')
        plt.tight_layout()
        save_path = output_dir / f"comparison_{mode}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  已保存: {save_path.name}")

    print("\n生成严重程度对比图...")
    for fault in ['gear_pitting', 'gear_wear']:
        fig, axes = plt.subplots(3, 2, figsize=(16, 18))

        for i, sev in enumerate(severities):
            for j, mode in enumerate(modes):
                ax = axes[i, j]
                files = get_files_for_category(data_root, fault, sev, mode)

                if not files:
                    ax.text(0.5, 0.5, '无数据', ha='center', va='center', fontsize=20)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    continue

                df = pd.read_csv(files[0])
                signal = df['motor_vibration_x'].values[:fs*5]

                t = np.arange(len(signal)) / fs
                ax.plot(t, signal, linewidth=0.5, color='steelblue')

                mode_label = '速度' if mode == 'speed_circulation' else '扭矩'
                ax.set_title(f'{sev}级 {mode_label}', fontsize=FONT_TITLE, fontweight='bold')
                ax.set_xlabel('时间 (s)', fontsize=FONT_LABEL)
                ax.set_ylabel('幅值', fontsize=FONT_LABEL)
                ax.tick_params(axis='both', labelsize=FONT_TICK)
                ax.grid(True, alpha=0.3)

        fault_label = '点蚀' if fault == 'gear_pitting' else '磨损'
        plt.suptitle(f'{fault_label} - 严重程度对比', fontsize=FONT_TITLE + 4, fontweight='bold')
        plt.tight_layout()
        save_path = output_dir / f"severity_{fault}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  已保存: {save_path.name}")

if __name__ == "__main__":
    main()
