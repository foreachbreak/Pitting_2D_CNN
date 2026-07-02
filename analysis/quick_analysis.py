"""
快速分析脚本 - 仅输出数据结果
"""
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from config import DATA_ROOT, SAMPLING_FREQ, CHANNELS, FAULT_TYPES, SEVERITY_LEVELS, MODE_TYPES, BASE_DIR
from data_loader import load_data_file, get_matching_files
from time_domain import compute_time_domain_features
from frequency_domain import compute_frequency_domain_features, compute_band_energy_features

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = BASE_DIR / "results" / f"run_{timestamp}"
output_dir.mkdir(parents=True, exist_ok=True)

print(f"输出目录: {output_dir}")
print(f"采样频率: {SAMPLING_FREQ} Hz")
print(f"分析通道: {CHANNELS}")
print()

fault_types = ["health", "gear_pitting", "gear_wear"]
files = get_matching_files(DATA_ROOT, fault_types, SEVERITY_LEVELS, MODE_TYPES)
print(f"找到 {len(files)} 个文件待分析")
print()

all_results = []

for i, filepath in enumerate(files):
    fname = Path(filepath).name
    print(f"[{i+1}/{len(files)}] 处理: {fname}")

    df, meta = load_data_file(filepath)

    file_result = {
        "filename": fname,
        "fault_type": meta["fault_type"],
        "severity": meta["severity"] or "N",
        "mode": meta["mode"],
        "torque": meta["torque"],
        "speed": meta["speed"]
    }

    for channel in CHANNELS:
        if channel not in df.columns:
            continue

        signal = df[channel].values

        td_feats = compute_time_domain_features(signal, channel)
        file_result.update(td_feats)

        fd_feats = compute_frequency_domain_features(signal, SAMPLING_FREQ, channel)
        file_result.update(fd_feats)

        band_feats = compute_band_energy_features(signal, SAMPLING_FREQ, channel)
        file_result.update(band_feats)

    all_results.append(file_result)

    result_dir = output_dir / meta["fault_type"] / meta["mode"]
    result_dir.mkdir(parents=True, exist_ok=True)

results_df = pd.DataFrame(all_results)
csv_path = output_dir / f"all_features_{timestamp}.csv"
results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
print(f"\n总结果已保存: {csv_path}")

summary_dir = output_dir / "by_fault_mode"
summary_dir.mkdir(parents=True, exist_ok=True)

for fault in fault_types:
    for mode in MODE_TYPES:
        subset = results_df[(results_df["fault_type"] == fault) & (results_df["mode"] == mode)]
        if len(subset) > 0:
            subset_path = summary_dir / f"{fault}_{mode}.csv"
            subset.to_csv(subset_path, index=False, encoding='utf-8-sig')
            print(f"已保存: {subset_path}")

print(f"\n分析完成! 共处理 {len(all_results)} 个文件")
print(f"结果目录: {output_dir}")
