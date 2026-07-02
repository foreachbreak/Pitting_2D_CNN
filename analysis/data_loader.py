"""
数据加载模块
"""

import os
import re
import pandas as pd
from pathlib import Path
import numpy as np


def load_data_file(filepath):
    """
    加载单个CSV数据文件

    Parameters:
    -----------
    filepath : str or Path
        文件路径

    Returns:
    --------
    pandas.DataFrame : 数据DataFrame
    dict : 文件元信息
    """
    df = pd.read_csv(filepath)

    filename = Path(filepath).name
    meta = parse_filename(filename)

    return df, meta


def parse_filename(filename):
    """
    解析文件名获取元信息
    使用正则表达式匹配不同文件命名格式

    Parameters:
    -----------
    filename : str
        文件名

    Returns:
    --------
    dict : 元信息字典
    """
    name = filename.replace(".csv", "")

    result = {
        "fault_type": None,
        "severity": None,
        "mode": None,
        "torque": None,
        "speed": None,
        "original_filename": filename
    }

    if name.startswith("health_"):
        result["fault_type"] = "health"

        speed_match = re.search(r'speed_circulation_(\d+Nm)-(\d+rpm)', name)
        if speed_match:
            result["mode"] = "speed_circulation"
            result["torque"] = speed_match.group(1)
            result["speed"] = speed_match.group(2)
            return result

        torque_match = re.search(r'torque_circulation_(\d+rpm)_(\d+Nm)', name)
        if torque_match:
            result["mode"] = "torque_circulation"
            result["speed"] = torque_match.group(1)
            result["torque"] = torque_match.group(2)
            return result

    elif name.startswith("gear_pitting_") or name.startswith("gear_wear_"):
        fault_type_match = re.match(r'(gear_pitting|gear_wear)_(L|M|H)_(speed_circulation|torque_circulation)', name)
        if fault_type_match:
            result["fault_type"] = fault_type_match.group(1)
            result["severity"] = fault_type_match.group(2)
            result["mode"] = fault_type_match.group(3)

            if result["mode"] == "speed_circulation":
                params_match = re.search(r'speed_circulation_(\d+Nm)-(\d+rpm)', name)
            else:
                params_match = re.search(r'torque_circulation_(\d+rpm)_(\d+Nm)', name)

            if params_match:
                if result["mode"] == "speed_circulation":
                    result["torque"] = params_match.group(1)
                    result["speed"] = params_match.group(2)
                else:
                    result["speed"] = params_match.group(1)
                    result["torque"] = params_match.group(2)

            return result

    elif name.startswith("miss_teeth_") or name.startswith("teeth_break_"):
        fault_match = re.match(r'(miss_teeth|teeth_break)_(L|M|H)_(speed_circulation|torque_circulation)', name)
        if fault_match:
            result["fault_type"] = fault_match.group(1)
            result["severity"] = fault_match.group(2)
            result["mode"] = fault_match.group(3)

            if result["mode"] == "speed_circulation":
                params_match = re.search(r'speed_circulation_(\d+Nm)-(\d+rpm)', name)
            else:
                params_match = re.search(r'torque_circulation_(\d+rpm)_(\d+Nm)', name)

            if params_match:
                if result["mode"] == "speed_circulation":
                    result["torque"] = params_match.group(1)
                    result["speed"] = params_match.group(2)
                else:
                    result["speed"] = params_match.group(1)
                    result["torque"] = params_match.group(2)

            return result

    elif name.startswith("teeth_break_and_bearing_inner_") or name.startswith("teeth_break_and_bearing_outer_"):
        fault_match = re.match(r'teeth_break_and_bearing_(inner|outer)_(L|M|H)_(speed_circulation|torque_circulation)', name)
        if fault_match:
            result["fault_type"] = f"teeth_break_and_bearing_{fault_match.group(1)}"
            result["severity"] = fault_match.group(2)
            result["mode"] = fault_match.group(3)

            if result["mode"] == "speed_circulation":
                params_match = re.search(r'speed_circulation_(\d+Nm)-(\d+rpm)', name)
            else:
                params_match = re.search(r'torque_circulation_(\d+rpm)_(\d+Nm)', name)

            if params_match:
                if result["mode"] == "speed_circulation":
                    result["torque"] = params_match.group(1)
                    result["speed"] = params_match.group(2)
                else:
                    result["speed"] = params_match.group(1)
                    result["torque"] = params_match.group(2)

            return result

    return result


def get_matching_files(data_root, fault_types, severity_levels=None, modes=None):
    """
    获取匹配的数据文件列表

    Parameters:
    -----------
    data_root : str or Path
        数据根目录
    fault_types : list
        故障类型列表
    severity_levels : list, optional
        严重程度列表
    modes : list, optional
        工况类型列表

    Returns:
    --------
    list : 文件路径列表
    """
    data_root = Path(data_root)
    all_files = list(data_root.glob("*.csv"))

    matched_files = []

    for filepath in all_files:
        filename = filepath.name
        meta = parse_filename(filename)

        if meta["fault_type"] not in fault_types:
            continue

        if severity_levels and meta["severity"] and meta["severity"] not in severity_levels:
            continue

        if modes and meta["mode"] not in modes:
            continue

        matched_files.append(str(filepath))

    return matched_files


def load_batch_data(data_root, fault_types, severity_levels=None, modes=None, channels=None):
    """
    批量加载数据

    Parameters:
    -----------
    data_root : str or Path
        数据根目录
    fault_types : list
        故障类型列表
    severity_levels : list, optional
        严重程度列表
    modes : list, optional
        工况类型列表
    channels : list, optional
        通道列表

    Returns:
    --------
    dict : 批量数据字典
    """
    files = get_matching_files(data_root, fault_types, severity_levels, modes)

    batch_data = {}

    for filepath in files:
        df, meta = load_data_file(filepath)

        key = f"{meta['fault_type']}_{meta.get('severity', 'N')}_{meta['mode']}_{meta['torque']}_{meta['speed']}"

        if channels:
            df = df[channels]

        batch_data[key] = {
            "data": df,
            "meta": meta
        }

    return batch_data


def get_available_conditions(data_root):
    """
    获取数据集中所有可用的工况条件

    Parameters:
    -----------
    data_root : str or Path
        数据根目录

    Returns:
    --------
    dict : 工况条件字典
    """
    data_root = Path(data_root)
    all_files = list(data_root.glob("*.csv"))

    conditions = {
        "fault_types": set(),
        "severity_levels": set(),
        "modes": set(),
        "speeds": set(),
        "torques": set()
    }

    for filepath in all_files:
        meta = parse_filename(filepath.name)

        conditions["fault_types"].add(meta["fault_type"])
        if meta["severity"]:
            conditions["severity_levels"].add(meta["severity"])
        conditions["modes"].add(meta["mode"])
        conditions["speeds"].add(meta["speed"])
        conditions["torques"].add(meta["torque"])

    return {
        "fault_types": sorted(list(conditions["fault_types"])),
        "severity_levels": sorted(list(conditions["severity_levels"])),
        "modes": sorted(list(conditions["modes"])),
        "speeds": sorted(list(conditions["speeds"])),
        "torques": sorted(list(conditions["torques"]))
    }


def filter_data_by_condition(df, meta, condition):
    """
    根据工况条件过滤数据

    Parameters:
    -----------
    df : pandas.DataFrame
        数据
    meta : dict
        元信息
    condition : dict
        过滤条件

    Returns:
    --------
    pandas.DataFrame : 过滤后的数据
    """
    if "fault_type" in condition and meta["fault_type"] != condition["fault_type"]:
        return None

    if "severity" in condition and meta.get("severity") != condition["severity"]:
        return None

    if "mode" in condition and meta["mode"] != condition["mode"]:
        return None

    if "speed" in condition and meta["speed"] != condition["speed"]:
        return None

    if "torque" in condition and meta["torque"] != condition["torque"]:
        return None

    return df


def segment_data_by_time(signal, segment_length=12800, overlap=0):
    """
    将信号按时间分段

    Parameters:
    -----------
    signal : array-like
        输入信号
    segment_length : int
        段长度
    overlap : int
        重叠点数

    Returns:
    --------
    list : 信号段列表
    """
    signal = np.array(signal).flatten()
    step = segment_length - overlap
    segments = []

    for i in range(0, len(signal) - segment_length + 1, step):
        segments.append(signal[i:i + segment_length])

    return segments


def downsample_signal(signal, factor=10):
    """
    对信号进行降采样

    Parameters:
    -----------
    signal : array-like
        输入信号
    factor : int
        降采样因子

    Returns:
    --------
    numpy.ndarray : 降采样后的信号
    """
    signal = np.array(signal).flatten()
    return signal[::factor]
