"""
随机样本分析脚本 - 快速出结果
"""
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import random

sys.path.insert(0, str(Path(__file__).parent))

from config import DATA_ROOT, SAMPLING_FREQ, CHANNELS, BASE_DIR
from data_loader import load_data_file, get_matching_files
from time_domain import compute_time_domain_features
from frequency_domain import compute_frequency_domain_features, compute_band_energy_features

random.seed(42)

output_dir = BASE_DIR / "results" / f"quick_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
output_dir.mkdir(parents=True, exist_ok=True)

print(f"="*60)
print("MCC5-THU 变速箱故障诊断数据集 - 随机样本分析")
print(f"="*60)
print(f"输出目录: {output_dir}")
print()

fault_types = ["health", "gear_pitting", "gear_wear"]
all_files = get_matching_files(DATA_ROOT, fault_types, ["L", "M", "H"], ["speed_circulation", "torque_circulation"])

print(f"共找到 {len(all_files)} 个文件")
print()

grouped = {}
for f in all_files:
    meta = load_data_file(f)[1]
    key = (meta["fault_type"], meta["severity"], meta["mode"])
    if key not in grouped:
        grouped[key] = []
    grouped[key].append(f)

print("按类别分组:")
for key, files in sorted(grouped.items()):
    print(f"  {key}: {len(files)} 个文件")
print()

selected_samples = []
for key, files in grouped.items():
    sample_size = min(2, len(files))
    sampled = random.sample(files, sample_size)
    selected_samples.extend(sampled)
    print(f"选择 {key}: {sampled}")

print()
print(f"共选择 {len(selected_samples)} 个样本进行分析...")
print("="*60)

all_results = []

for i, filepath in enumerate(selected_samples):
    fname = Path(filepath).name
    print(f"[{i+1}/{len(selected_samples)}] 处理: {fname}", flush=True)

    df, meta = load_data_file(filepath)
    print(f"    故障类型: {meta['fault_type']}, 严重程度: {meta['severity']}, 工况: {meta['mode']}", flush=True)

    file_result = {
        "filename": fname,
        "fault_type": meta["fault_type"],
        "severity": meta["severity"] or "N",
        "mode": meta["mode"],
        "torque": meta["torque"],
        "speed": meta["speed"]
    }

    for ch in CHANNELS:
        if ch not in df.columns:
            continue
        signal = df[ch].values
        print(f"    通道 {ch}: {len(signal)} 采样点", flush=True)

        td_feats = compute_time_domain_features(signal, ch)
        file_result.update(td_feats)

        fd_feats = compute_frequency_domain_features(signal, SAMPLING_FREQ, ch)
        file_result.update(fd_feats)

        band_feats = compute_band_energy_features(signal, SAMPLING_FREQ, ch)
        file_result.update(band_feats)

    all_results.append(file_result)

results_df = pd.DataFrame(all_results)
csv_path = output_dir / "random_samples_features.csv"
results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
print()
print(f"="*60)
print(f"结果已保存: {csv_path}")
print(f"结果目录: {output_dir}")

print()
print("="*60)
print("特征汇总统计")
print("="*60)

key_features = ['fault_type', 'severity', 'mode', 'torque', 'speed',
                'motor_vibration_x_有效值RMS', 'motor_vibration_x_峰值',
                'motor_vibration_x_重心频率FC', 'motor_vibration_x_高频带能量占比']

if all(k in results_df.columns for k in key_features):
    print(results_df[key_features].to_string())

print()
print("按故障类型统计均值:")
grouped_stats = results_df.groupby('fault_type')[['motor_vibration_x_有效值RMS', 'motor_vibration_x_峰值', 'motor_vibration_x_重心频率FC']].mean()
print(grouped_stats.to_string())
