"""
MCC5-THU 变速箱故障诊断数据集特征分析 - 主程序
"""

import sys
import os
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    DATA_ROOT, SAMPLING_FREQ, CHANNELS, FAULT_TYPES,
    SEVERITY_LEVELS, MODE_TYPES, SPEED_CHOICES, TORQUE_CHOICES,
    FONT_CONFIG, STFT_CONFIG, get_output_dirs
)
from data_loader import load_data_file, get_matching_files, parse_filename
from time_domain import compute_time_domain_features, extract_time_domain_features
from frequency_domain import extract_frequency_domain_features
from time_frequency import extract_time_frequency_features_multichannel, get_stft_for_visualization
from visualization import (
    setup_chinese_font, plot_time_domain_waveform, plot_frequency_spectrum,
    plot_stft_spectrogram, plot_feature_bar_chart, plot_feature_heatmap,
    save_features_to_excel, get_font_config
)


class GearboxFaultAnalyzer:
    def __init__(self, data_root=None, output_dir=None):
        self.data_root = Path(data_root) if data_root else DATA_ROOT
        self.run_dir, self.fig_dir = get_output_dirs()
        self.results = {}
        self.fs = SAMPLING_FREQ
        self.channels = CHANNELS

    def create_output_structure(self, fault_types, modes):
        for fault in fault_types:
            for mode in modes:
                (self.run_dir / fault / mode / "time_domain").mkdir(parents=True, exist_ok=True)
                (self.run_dir / fault / mode / "frequency_domain").mkdir(parents=True, exist_ok=True)
                (self.run_dir / fault / mode / "time_frequency").mkdir(parents=True, exist_ok=True)
                (self.fig_dir / fault / mode / "time_domain").mkdir(parents=True, exist_ok=True)
                (self.fig_dir / fault / mode / "frequency_domain").mkdir(parents=True, exist_ok=True)
                (self.fig_dir / fault / mode / "time_frequency").mkdir(parents=True, exist_ok=True)

    def load_single_file(self, filepath):
        df, meta = load_data_file(filepath)
        return df, meta

    def analyze_time_domain(self, signal, channel_name):
        features = compute_time_domain_features(signal, channel_name)
        return features

    def analyze_frequency_domain(self, signal, channel_name):
        from frequency_domain import compute_frequency_domain_features, compute_band_energy_features
        freq_features = compute_frequency_domain_features(signal, self.fs, channel_name)
        band_features = compute_band_energy_features(signal, self.fs, channel_name)
        freq_features.update(band_features)
        return freq_features

    def analyze_time_frequency(self, signal, channel_name):
        from time_frequency import extract_time_frequency_features
        features = extract_time_frequency_features(signal, self.fs, channel_name)
        return features

    def process_single_file(self, filepath):
        df, meta = self.load_single_file(filepath)

        fault_type = meta['fault_type']
        mode = meta['mode']

        key = f"{fault_type}_{meta.get('severity', 'N')}_{mode}"

        if key not in self.results:
            self.results[key] = {
                'meta': meta,
                'time_domain': [],
                'frequency_domain': [],
                'time_frequency': [],
                'data': df
            }

        time_domain_features = {}
        freq_domain_features = {}
        tf_domain_features = {}

        for channel in self.channels:
            if channel in df.columns:
                signal = df[channel].values

                td_feat = self.analyze_time_domain(signal, channel)
                time_domain_features.update(td_feat)

                fd_feat = self.analyze_frequency_domain(signal, channel)
                freq_domain_features.update(fd_feat)

                tf_feat = self.analyze_time_frequency(signal, channel)
                tf_domain_features.update(tf_feat)

        self.results[key]['time_domain'].append(time_domain_features)
        self.results[key]['frequency_domain'].append(freq_domain_features)
        self.results[key]['time_frequency'].append(tf_domain_features)

        return df, meta, time_domain_features, freq_domain_features, tf_domain_features

    def process_batch(self, fault_types=None, severity_levels=None, modes=None):
        if fault_types is None:
            fault_types = FAULT_TYPES
        if modes is None:
            modes = MODE_TYPES

        self.create_output_structure(fault_types, modes)

        files = get_matching_files(self.data_root, fault_types, severity_levels, modes)

        print(f"找到 {len(files)} 个匹配文件")
        print(f"数据根目录: {self.data_root}")
        print(f"输出目录: {self.run_dir}")

        for filepath in files:
            print(f"处理: {Path(filepath).name}")
            try:
                self.process_single_file(filepath)
            except Exception as e:
                print(f"  错误: {e}")
                continue

        return self.results

    def save_results(self):
        print("\n保存结果...")

        for key, result in self.results.items():
            fault_type = result['meta']['fault_type']
            mode = result['meta']['mode']

            td_df = pd.DataFrame(result['time_domain'])
            td_path = self.run_dir / fault_type / mode / "time_domain" / f"{key}_time_domain.csv"
            td_df.to_csv(td_path, index=False, encoding='utf-8-sig')

            fd_df = pd.DataFrame(result['frequency_domain'])
            fd_path = self.run_dir / fault_type / mode / "frequency_domain" / f"{key}_frequency_domain.csv"
            fd_df.to_csv(fd_path, index=False, encoding='utf-8-sig')

            tf_df = pd.DataFrame(result['time_frequency'])
            tf_path = self.run_dir / fault_type / mode / "time_frequency" / f"{key}_time_frequency.csv"
            tf_df.to_csv(tf_path, index=False, encoding='utf-8-sig')

        print(f"结果已保存到: {self.run_dir}")

    def generate_visualizations(self):
        print("\n生成可视化...")

        setup_chinese_font()
        font_cfg = get_font_config()

        for key, result in self.results.items():
            fault_type = result['meta']['fault_type']
            mode = result['meta']['mode']
            df = result['data']

            severity_str = result['meta'].get('severity', 'N')
            title_suffix = f"{fault_type}_{severity_str}_{mode}"

            for channel in self.channels[:1]:
                if channel in df.columns:
                    signal = df[channel].values

                    wave_title = f"{channel} 时域波形 - {title_suffix}"
                    wave_path = self.fig_dir / fault_type / mode / "time_domain" / f"{title_suffix}_{channel}_waveform.png"
                    plot_time_domain_waveform(signal, self.fs, wave_title, save_path=wave_path)

                    freq_title = f"{channel} 频谱 - {title_suffix}"
                    freq_path = self.fig_dir / fault_type / mode / "frequency_domain" / f"{title_suffix}_{channel}_spectrum.png"
                    plot_frequency_spectrum(signal, self.fs, freq_title, save_path=freq_path)

                    stft_title = f"{channel} STFT时频图 - {title_suffix}"
                    stft_path = self.fig_dir / fault_type / mode / "time_frequency" / f"{title_suffix}_{channel}_stft.png"
                    plot_stft_spectrogram(signal, self.fs, title=stft_title, save_path=stft_path)

                    print(f"  图表已保存: {title_suffix}_{channel}")

        print(f"图表已保存到: {self.fig_dir}")

    def generate_comparison_plots(self):
        print("\n生成对比图...")

        setup_chinese_font()

        fault_type_groups = {}
        for key, result in self.results.items():
            ft = result['meta']['fault_type']
            if ft not in fault_type_groups:
                fault_type_groups[ft] = []
            fault_type_groups[ft].append((key, result))

        for fault_type, group in fault_type_groups.items():
            if len(group) < 2:
                continue

            fig, axes = plt.subplots(3, 1, figsize=(16, 12))

            colors = plt.cm.tab10(np.linspace(0, 1, len(group)))

            for idx, (key, result) in enumerate(group):
                meta = result['meta']
                label = f"{meta.get('severity', 'N')}_{meta['mode']}"

                if len(result['time_domain']) > 0:
                    td_df = pd.DataFrame([result['time_domain'][0]])

                if len(result['frequency_domain']) > 0:
                    fd_df = pd.DataFrame([result['frequency_domain'][0]])

                if len(result['time_frequency']) > 0:
                    tf_df = pd.DataFrame([result['time_frequency'][0]])

            plt.tight_layout()
            save_path = self.fig_dir / "summary" / f"{fault_type}_comparison.png"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()

            print(f"  对比图已保存: {fault_type}_comparison.png")

    def print_summary(self):
        print("\n" + "="*60)
        print("分析完成汇总")
        print("="*60)
        print(f"处理文件数: {len(self.results)}")
        print(f"结果目录: {self.run_dir}")
        print(f"图表目录: {self.fig_dir}")

        fault_types_found = set()
        for result in self.results.values():
            fault_types_found.add(result['meta']['fault_type'])

        print(f"涵盖故障类型: {sorted(fault_types_found)}")
        print("="*60)


def main():
    print("="*60)
    print("MCC5-THU 变速箱故障诊断数据集特征分析")
    print("="*60)

    analyzer = GearboxFaultAnalyzer()

    fault_types = ["health", "gear_pitting", "gear_wear"]
    severity_levels = ["L", "M", "H"]
    modes = ["speed_circulation", "torque_circulation"]

    print("\n开始处理数据...")
    results = analyzer.process_batch(fault_types, severity_levels, modes)

    analyzer.save_results()

    analyzer.generate_visualizations()

    try:
        analyzer.generate_comparison_plots()
    except Exception as e:
        print(f"生成对比图时出错: {e}")

    analyzer.print_summary()

    return analyzer


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    main()
