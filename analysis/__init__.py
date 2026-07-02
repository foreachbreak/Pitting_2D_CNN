"""
MCC5-THU 变速箱故障诊断数据集特征分析包
"""

from .config import (
    DATA_ROOT, SAMPLING_FREQ, CHANNELS, FAULT_TYPES,
    SEVERITY_LEVELS, MODE_TYPES, SPEED_CHOICES, TORQUE_CHOICES,
    FONT_CONFIG, STFT_CONFIG, get_output_dirs
)
from .data_loader import load_data_file, get_matching_files, parse_filename
from .time_domain import compute_time_domain_features, extract_time_domain_features
from .frequency_domain import extract_frequency_domain_features
from .time_frequency import extract_time_frequency_features_multichannel, get_stft_for_visualization
from .visualization import setup_chinese_font, plot_time_domain_waveform, plot_frequency_spectrum, plot_stft_spectrogram
from .main import GearboxFaultAnalyzer

__all__ = [
    'DATA_ROOT', 'SAMPLING_FREQ', 'CHANNELS', 'FAULT_TYPES',
    'SEVERITY_LEVELS', 'MODE_TYPES', 'SPEED_CHOICES', 'TORQUE_CHOICES',
    'FONT_CONFIG', 'STFT_CONFIG', 'get_output_dirs',
    'load_data_file', 'get_matching_files', 'parse_filename',
    'compute_time_domain_features', 'extract_time_domain_features',
    'extract_frequency_domain_features',
    'extract_time_frequency_features_multichannel', 'get_stft_for_visualization',
    'setup_chinese_font', 'plot_time_domain_waveform', 'plot_frequency_spectrum', 'plot_stft_spectrogram',
    'GearboxFaultAnalyzer'
]
