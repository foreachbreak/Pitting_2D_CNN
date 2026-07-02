"""
绘图脚本 - 根据已分析的数据结果绘图
"""
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import font_manager

matplotlib.use('Agg')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

FONT_TITLE = 24
FONT_LABEL = 18
FONT_LEGEND = 16
FONT_TICK = 14

def setup_chinese_font():
    try:
        font_path = "C:\\Windows\\Fonts\\SimHei.ttf"
        font_prop = font_manager.FontProperties(fname=font_path)
        font_manager.fontManager.addfont(font_path)
        plt.rcParams['font.sans-serif'] = ['SimHei']
    except:
        pass

def get_latest_results_dir():
    results_dir = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\results")
    dirs = sorted(results_dir.glob("quick_analysis_*"), key=lambda x: x.stat().st_mtime)
    if dirs:
        return dirs[-1]
    return None

def load_data():
    results_dir = get_latest_results_dir()
    if results_dir is None:
        print("未找到结果目录")
        return None
    csv_path = results_dir / "random_samples_features.csv"
    if not csv_path.exists():
        print(f"CSV文件不存在: {csv_path}")
        return None
    df = pd.read_csv(csv_path)
    print(f"加载数据: {csv_path}")
    print(f"数据形状: {df.shape}")
    return df, results_dir

def plot_time_domain_comparison(df, output_dir):
    print("绘制时域特征对比图...")
    setup_chinese_font()

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    key_features = [
        ('motor_vibration_x_有效值RMS', 'RMS有效值'),
        ('motor_vibration_x_峰值', '峰值'),
        ('motor_vibration_x_偏度', '偏度'),
        ('motor_vibration_x_峰度', '峰度')
    ]

    fault_colors = {'health': 'green', 'gear_pitting': 'blue', 'gear_wear': 'red'}

    for idx, (feat, title) in enumerate(key_features):
        ax = axes[idx // 2, idx % 2]

        for fault in ['health', 'gear_pitting', 'gear_wear']:
            subset = df[df['fault_type'] == fault]
            values = subset[feat].values
            ax.scatter([fault] * len(values), values, c=fault_colors[fault], alpha=0.6, s=50)

        ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
        ax.set_xlabel('故障类型', fontsize=FONT_LABEL)
        ax.set_ylabel(title, fontsize=FONT_LABEL)
        ax.tick_params(axis='both', labelsize=FONT_TICK)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = output_dir / "time_domain_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  已保存: {save_path}")

def plot_frequency_domain_comparison(df, output_dir):
    print("绘制频域特征对比图...")
    setup_chinese_font()

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    key_features = [
        ('motor_vibration_x_重心频率FC', '重心频率 (Hz)'),
        ('motor_vibration_x_均方根频率RMSF', '均方根频率 (Hz)'),
        ('motor_vibration_x_峰值频率', '峰值频率 (Hz)'),
        ('motor_vibration_x_高频带能量占比', '高频带能量占比')
    ]

    fault_colors = {'health': 'green', 'gear_pitting': 'blue', 'gear_wear': 'red'}

    for idx, (feat, title) in enumerate(key_features):
        ax = axes[idx // 2, idx % 2]

        for fault in ['health', 'gear_pitting', 'gear_wear']:
            subset = df[df['fault_type'] == fault]
            values = subset[feat].values
            ax.scatter([fault] * len(values), values, c=fault_colors[fault], alpha=0.6, s=50)

        ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
        ax.set_xlabel('故障类型', fontsize=FONT_LABEL)
        ax.set_ylabel(title, fontsize=FONT_LABEL)
        ax.tick_params(axis='both', labelsize=FONT_TICK)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = output_dir / "frequency_domain_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  已保存: {save_path}")

def plot_severity_comparison(df, output_dir):
    print("绘制严重程度对比图...")
    setup_chinese_font()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    faults_with_severity = ['gear_pitting', 'gear_wear']
    severity_order = ['L', 'M', 'H']
    fault_colors = {'L': 'green', 'M': 'orange', 'H': 'red'}

    for i, fault in enumerate(faults_with_severity):
        ax = axes[i]
        subset = df[df['fault_type'] == fault]

        for sev in severity_order:
            sev_data = subset[subset['severity'] == sev]
            if len(sev_data) > 0:
                rms_vals = sev_data['motor_vibration_x_有效值RMS'].values
                ax.scatter([sev] * len(rms_vals), rms_vals, c=fault_colors[sev], alpha=0.6, s=50, label=f'{fault}_{sev}')

        ax.set_title(f'{fault} 严重程度对比', fontsize=FONT_TITLE, fontweight='bold')
        ax.set_xlabel('严重程度', fontsize=FONT_LABEL)
        ax.set_ylabel('RMS有效值', fontsize=FONT_LABEL)
        ax.tick_params(axis='both', labelsize=FONT_TICK)
        ax.legend(fontsize=FONT_LEGEND)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = output_dir / "severity_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  已保存: {save_path}")

def plot_mode_comparison(df, output_dir):
    print("绘制工况对比图...")
    setup_chinese_font()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    modes = ['speed_circulation', 'torque_circulation']
    mode_labels = {'speed_circulation': '速度循环', 'torque_circulation': '扭矩循环'}
    fault_colors = {'health': 'green', 'gear_pitting': 'blue', 'gear_wear': 'red'}

    for i, mode in enumerate(modes):
        ax = axes[i]
        subset = df[df['mode'] == mode]

        for fault in ['health', 'gear_pitting', 'gear_wear']:
            fault_data = subset[subset['fault_type'] == fault]
            if len(fault_data) > 0:
                rms_vals = fault_data['motor_vibration_x_有效值RMS'].values
                ax.scatter([fault] * len(rms_vals), rms_vals, c=fault_colors[fault], alpha=0.6, s=50)

        ax.set_title(f'{mode_labels[mode]}', fontsize=FONT_TITLE, fontweight='bold')
        ax.set_xlabel('故障类型', fontsize=FONT_LABEL)
        ax.set_ylabel('RMS有效值', fontsize=FONT_LABEL)
        ax.tick_params(axis='both', labelsize=FONT_TICK)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = output_dir / "mode_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  已保存: {save_path}")

def plot_heatmap(df, output_dir):
    print("绘制特征热力图...")
    setup_chinese_font()

    fault_order = ['health', 'gear_pitting', 'gear_wear']
    df_grouped = df.groupby('fault_type').mean(numeric_only=True)

    key_cols = [c for c in df.columns if 'motor_vibration_x' in c and ('均值' in c or 'RMS' in c or '峰值' in c or '频率' in c or '能量' in c)]

    if len(key_cols) > 12:
        key_cols = key_cols[:12]

    if df_grouped.empty or not any(c in df_grouped.columns for c in key_cols):
        print("  数据不足，跳过热力图")
        return

    subset_cols = [c for c in key_cols if c in df_grouped.columns]
    if not subset_cols:
        print("  无有效列，跳过热力图")
        return

    df_heat = df_grouped[subset_cols].T

    fig, ax = plt.subplots(figsize=(14, 10))
    im = ax.imshow(df_heat.values, cmap='RdYlBu_r', aspect='auto')

    ax.set_xticks(range(len(df_heat.columns)))
    ax.set_xticklabels([f.replace('gear_', '').replace('_', '\n') for f in df_heat.columns], fontsize=FONT_TICK)
    ax.set_yticks(range(len(df_heat.index)))
    ax.set_yticklabels([c.replace('motor_vibration_x_', '') for c in df_heat.index], fontsize=FONT_TICK)

    ax.set_title('特征热力图', fontsize=FONT_TITLE, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('特征值', fontsize=FONT_LABEL)

    plt.tight_layout()
    save_path = output_dir / "feature_heatmap.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  已保存: {save_path}")

def plot_bar_summary(df, output_dir):
    print("绘制故障类型特征柱状图...")
    setup_chinese_font()

    grouped = df.groupby('fault_type').agg({
        'motor_vibration_x_有效值RMS': 'mean',
        'motor_vibration_x_峰值': 'mean',
        'motor_vibration_x_重心频率FC': 'mean',
        'motor_vibration_x_高频带能量占比': 'mean'
    }).round(4)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    features = [
        ('motor_vibration_x_有效值RMS', 'RMS有效值'),
        ('motor_vibration_x_峰值', '峰值'),
        ('motor_vibration_x_重心频率FC', '重心频率 (Hz)'),
        ('motor_vibration_x_高频带能量占比', '高频带能量占比')
    ]

    colors = ['green', 'blue', 'red']
    x = np.arange(3)
    width = 0.6

    for idx, (feat, title) in enumerate(features):
        ax = axes[idx // 2, idx % 2]
        values = [grouped.loc[ft, feat] if ft in grouped.index else 0 for ft in ['health', 'gear_pitting', 'gear_wear']]
        bars = ax.bar(['health', 'gear_pitting', 'gear_wear'], values, width, color=colors, alpha=0.7)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{val:.4f}', ha='center', va='bottom', fontsize=FONT_TICK)

        ax.set_title(title, fontsize=FONT_TITLE, fontweight='bold')
        ax.set_xlabel('故障类型', fontsize=FONT_LABEL)
        ax.set_ylabel(title, fontsize=FONT_LABEL)
        ax.tick_params(axis='both', labelsize=FONT_TICK)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    save_path = output_dir / "fault_type_bar_summary.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  已保存: {save_path}")

def main():
    print("="*60)
    print("开始绘图...")
    print("="*60)

    result = load_data()
    if result is None:
        return

    df, results_dir = result
    output_dir = results_dir / "figures"
    output_dir.mkdir(exist_ok=True)

    print(f"输出目录: {output_dir}")
    print()

    plot_time_domain_comparison(df, output_dir)
    plot_frequency_domain_comparison(df, output_dir)
    plot_severity_comparison(df, output_dir)
    plot_mode_comparison(df, output_dir)
    plot_heatmap(df, output_dir)
    plot_bar_summary(df, output_dir)

    print()
    print("="*60)
    print("所有图表已保存!")
    print(f"图表目录: {output_dir}")
    print("="*60)

if __name__ == "__main__":
    main()
