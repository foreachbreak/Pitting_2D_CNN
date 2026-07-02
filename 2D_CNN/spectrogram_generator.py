"""
Generate STFT Spectrograms from Vibration Signals
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from pathlib import Path
import config

def create_stft_spectrogram(vibration, fs=12800, nfft=256, hop_length=64, win_length=256):
    f, t, Zxx = signal.stft(
        vibration,
        fs=fs,
        nperseg=win_length,
        noverlap=win_length - hop_length,
        nfft=nfft
    )
    
    magnitude = np.abs(Zxx)
    spectrogram = np.log1p(magnitude)
    
    return spectrogram, f, t

def resize_spectrogram(spectrogram, target_height, target_width):
    from scipy.ndimage import zoom
    
    h_ratio = target_height / spectrogram.shape[0]
    w_ratio = target_width / spectrogram.shape[1]
    
    resized = zoom(spectrogram, (h_ratio, w_ratio), order=1)
    return resized

def generate_and_save_spectrograms():
    cfg = config.Config()
    
    data_root = cfg.DATA_ROOT
    output_dir = cfg.OUTPUT_DIR / 'spectrograms'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generating spectrograms...")
    
    for fault_name, fault_prefix in cfg.FAULT_TYPES.items():
        for condition_key in cfg.WORKING_CONDITIONS:
            condition_part = condition_key.replace('speed_circulation_', '')
            fname = f"{fault_prefix}_speed_circulation_{condition_part}.csv"
            
            filepath = data_root / fname
            if not filepath.exists():
                print(f"File not found: {fname}")
                continue
            
            print(f"Processing: {fname}")
            
            df = pd.read_csv(filepath)
            
            for segment_name, start_s, end_s in [('10_20', 10, 20), ('25_35', 25, 35), ('40_50', 40, 50)]:
                start_idx = int(start_s * cfg.SAMPLE_RATE)
                end_idx = int(end_s * cfg.SAMPLE_RATE)
                
                segment = df.iloc[start_idx:end_idx]
                
                for channel in cfg.CHANNELS:
                    vibration = segment[channel].values
                    
                    spectrogram, f, t = create_stft_spectrogram(
                        vibration,
                        fs=cfg.SAMPLE_RATE,
                        nfft=cfg.STFT_NFFT,
                        hop_length=cfg.STFT_HOP_LENGTH,
                        win_length=cfg.STFT_WIN_LENGTH
                    )
                    
                    spectrogram_resized = resize_spectrogram(
                        spectrogram,
                        cfg.IMG_HEIGHT,
                        cfg.IMG_WIDTH
                    )
                    
                    save_name = f"{fault_name}_{condition_key}_{segment_name}_{channel}"
                    save_path = output_dir / f"{save_name}.npy"
                    np.save(save_path, spectrogram_resized)
                    
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.imshow(spectrogram_resized, aspect='auto', origin='lower')
                    ax.set_title(f'{save_name}')
                    ax.set_xlabel('Time')
                    ax.set_ylabel('Frequency')
                    fig.savefig(save_path.with_suffix('.png'), dpi=100, bbox_inches='tight')
                    plt.close(fig)
                    
                    print(f"  Saved: {save_name}.npy")
    
    print(f"\nSpectrograms saved to: {output_dir}")

if __name__ == "__main__":
    generate_and_save_spectrograms()
