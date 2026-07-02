"""
MCC5-THU 变速箱故障诊断数据集特征分析 - 配置模块
"""

import os
from pathlib import Path
from datetime import datetime
import numpy as np

BASE_DIR = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2")
DATA_ROOT = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")

SAMPLING_FREQ = 12800

CHANNELS = [
    "motor_vibration_x",
    "motor_vibration_y",
    "motor_vibration_z",
    "gearbox_vibration_x",
    "gearbox_vibration_y",
    "gearbox_vibration_z"
]

FAULT_TYPES = ["health", "gear_pitting", "gear_wear"]

SEVERITY_LEVELS = ["L", "M", "H"]

MODE_TYPES = ["speed_circulation", "torque_circulation"]

SPEED_CHOICES = ["1000rpm", "2000rpm", "3000rpm"]

TORQUE_CHOICES = ["10Nm", "20Nm"]

FONT_CONFIG = {
    "title_size": 24,
    "label_size": 18,
    "legend_size": 16,
    "chinese_font": "SimHei"
}

STFT_CONFIG = {
    "nperseg": 1024,
    "noverlap": 768,
    "fs": SAMPLING_FREQ
}

WAVELET_CONFIG = {
    "wavelet": "morl",
    "scales": np.linspace(1, 128, 128)
}

FREQUENCY_BANDS = {
    "low": (0, 500),
    "mid": (500, 2000),
    "high": (2000, 6400)
}

def get_output_dirs():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = BASE_DIR / "results" / f"run_{timestamp}"
    fig_dir = BASE_DIR / "figures" / f"run_{timestamp}"

    for dir_path in [run_dir, fig_dir]:
        for fault in FAULT_TYPES:
            fault_dir = dir_path / fault
            for mode in MODE_TYPES:
                mode_dir = fault_dir / mode
                for feat_type in ["time_domain", "frequency_domain", "time_frequency"]:
                    (mode_dir / feat_type).mkdir(parents=True, exist_ok=True)

    return run_dir, fig_dir

def get_file_pattern(fault_type, severity=None, mode=None, torque=None, speed=None):
    if fault_type == "health":
        if mode == "speed_circulation":
            return f"health_speed_circulation_{torque}-{speed}.csv"
        else:
            return f"health_torque_circulation_{speed}_{torque}.csv"
    else:
        if severity is None:
            raise ValueError(f"Severity must be specified for {fault_type}")
        if mode == "speed_circulation":
            return f"{fault_type}_{severity}_speed_circulation_{torque}-{speed}.csv"
        else:
            return f"{fault_type}_{severity}_torque_circulation_{speed}_{torque}.csv"

def parse_filename(filename):
    name = filename.replace(".csv", "")
    parts = name.split("_")

    if parts[0] == "health":
        fault_type = "health"
        mode = parts[2]
        if mode == "speed":
            torque = parts[3].split("-")[0]
            speed = parts[3].split("-")[1]
        else:
            speed = parts[3]
            torque = parts[4]
        severity = None
    else:
        fault_type = f"{parts[0]}_{parts[1]}"
        severity = parts[2]
        mode = parts[3]
        if mode == "speed":
            torque = parts[4].split("-")[0]
            speed = parts[4].split("-")[1]
        else:
            speed = parts[4]
            torque = parts[5]

    return {
        "fault_type": fault_type,
        "severity": severity,
        "mode": mode,
        "torque": torque,
        "speed": speed
    }
