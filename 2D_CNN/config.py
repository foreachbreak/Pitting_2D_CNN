"""
2D-CNN Configuration for Gearbox Fault Classification - IMPROVED
"""
from pathlib import Path
import datetime

class Config:
    DATA_ROOT = Path(r"D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets")

    ROOT_DIR = Path(r"D:\rmworkkkk\ms_dianshi\code\Pitting2\2D_CNN")
    
    DATA_DIR = ROOT_DIR / "data"
    SPECTROGRAM_DIR = DATA_DIR / "spectrograms_v3"
    
    # 运行目录
    RUNS_DIR = ROOT_DIR / "runs"
    
    for dir_path in [DATA_DIR, RUNS_DIR, SPECTROGRAM_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)

    SAMPLE_RATE = 12800
    STFT_NFFT = 256
    STFT_HOP_LENGTH = 128
    STFT_WIN_LENGTH = 256

    IMG_HEIGHT = 64
    IMG_WIDTH = 64

    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15

    BATCH_SIZE = 16
    EPOCHS = 100
    LEARNING_RATE = 0.001

    NUM_CLASSES = 4
    CLASS_NAMES = ['Health', 'Pitting_L', 'Pitting_M', 'Pitting_H']

    FAULT_TYPES = {
        'Health': 'health',
        'Pitting_L': 'gear_pitting_L',
        'Pitting_M': 'gear_pitting_M',
        'Pitting_H': 'gear_pitting_H',
    }

    WORKING_CONDITIONS = [
        'speed_circulation_10Nm-1000rpm',
        'speed_circulation_20Nm-2000rpm',
        'speed_circulation_10Nm-2000rpm',
        'speed_circulation_20Nm-1000rpm',
        'torque_circulation_1000rpm_10Nm',
        'torque_circulation_2000rpm_20Nm',
    ]

    SEGMENT_NAMES = ['10_20', '25_35', '40_50']
    CHANNELS = ['motor_vibration_x', 'motor_vibration_y', 'motor_vibration_z',
                'gearbox_vibration_x', 'gearbox_vibration_y', 'gearbox_vibration_z']


class RunManager:
    """运行管理器，用于创建和管理每次运行的目录"""
    
    def __init__(self, root_dir: Path, run_name: str = None):
        self.root_dir = root_dir
        self.run_name = run_name or self._generate_run_name()
        self.run_dir = self.root_dir / self.run_name
        
        # 创建运行目录结构
        self.models_dir = self.run_dir / "models"
        self.visualizations_dir = self.run_dir / "visualizations"
        self.logs_dir = self.run_dir / "logs"
        self.results_dir = self.run_dir / "results"
        
        for dir_path in [self.models_dir, self.visualizations_dir, self.logs_dir, self.results_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    @staticmethod
    def _generate_run_name() -> str:
        """生成带时间戳的运行名称"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"run_{timestamp}"
    
    def get_dirs(self):
        """返回所有目录路径"""
        return {
            'run': self.run_dir,
            'models': self.models_dir,
            'visualizations': self.visualizations_dir,
            'logs': self.logs_dir,
            'results': self.results_dir
        }
    
    def save_config(self, cfg):
        """保存配置文件"""
        import yaml
        config_dict = {
            'DATA_ROOT': str(cfg.DATA_ROOT),
            'SAMPLE_RATE': cfg.SAMPLE_RATE,
            'STFT_NFFT': cfg.STFT_NFFT,
            'STFT_HOP_LENGTH': cfg.STFT_HOP_LENGTH,
            'STFT_WIN_LENGTH': cfg.STFT_WIN_LENGTH,
            'IMG_HEIGHT': cfg.IMG_HEIGHT,
            'IMG_WIDTH': cfg.IMG_WIDTH,
            'TRAIN_RATIO': cfg.TRAIN_RATIO,
            'VAL_RATIO': cfg.VAL_RATIO,
            'TEST_RATIO': cfg.TEST_RATIO,
            'BATCH_SIZE': cfg.BATCH_SIZE,
            'EPOCHS': cfg.EPOCHS,
            'LEARNING_RATE': cfg.LEARNING_RATE,
            'NUM_CLASSES': cfg.NUM_CLASSES,
            'CLASS_NAMES': cfg.CLASS_NAMES,
        }
        
        with open(self.run_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.dump(config_dict, f, allow_unicode=True, default_flow_style=False)
