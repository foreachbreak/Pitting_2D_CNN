"""
Generate MORE spectrograms using sliding window - overlapping segments
"""
import numpy as np
import pandas as pd
from scipy import signal
from pathlib import Path
import config

def create_stft_spectrogram(vibration, fs=12800, nfft=256, hop_length=64, win_length=256):
    f, t, Zxx = signal.stft(vibration, fs=fs, nperseg=win_length, noverlap=win_length - hop_length, nfft=nfft)
    magnitude = np.abs(Zxx)
    spectrogram = np.log1p(magnitude)
    return spectrogram, f, t

def resize_spectrogram(spectrogram, target_height, target_width):
    from scipy.ndimage import zoom
    h_ratio = target_height / spectrogram.shape[0]
    w_ratio = target_width / spectrogram.shape[1]
    resized = zoom(spectrogram, (h_ratio, w_ratio), order=1)
    return resized

def generate_spectrograms_sliding():
    cfg = config.Config()
    data_root = cfg.DATA_ROOT
    output_dir = cfg.SPECTROGRAM_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    window_size = 5 * cfg.SAMPLE_RATE
    hop_size = 2 * cfg.SAMPLE_RATE
    
    print("Generating spectrograms with SLIDING WINDOW...")
    
    for fault_name, fault_prefix in cfg.FAULT_TYPES.items():
        for condition_key in cfg.WORKING_CONDITIONS:
            fname = f"{fault_prefix}_{condition_key}.csv"
            filepath = data_root / fname
            if not filepath.exists():
                print(f"File not found: {fname}")
                continue
            
            print(f"Processing: {fname}")
            df = pd.read_csv(filepath)
            
            for start_idx in range(0, len(df) - window_size, hop_size):
                end_idx = start_idx + window_size
                segment = df.iloc[start_idx:end_idx]
                
                spectrograms = []
                for channel in cfg.CHANNELS:
                    vibration = segment[channel].values
                    spectrogram, f, t = create_stft_spectrogram(
                        vibration, fs=cfg.SAMPLE_RATE,
                        nfft=cfg.STFT_NFFT,
                        hop_length=cfg.STFT_HOP_LENGTH,
                        win_length=cfg.STFT_WIN_LENGTH
                    )
                    spectrogram_resized = resize_spectrogram(spectrogram, cfg.IMG_HEIGHT, cfg.IMG_WIDTH)
                    spectrograms.append(spectrogram_resized)
                
                combined = np.stack(spectrograms, axis=0)
                
                seg_idx = start_idx // hop_size
                save_name = f"{fault_name}_{condition_key}_seg{seg_idx:02d}"
                save_path = output_dir / f"{save_name}.npy"
                np.save(save_path, combined)
            
            print(f"  Saved {len(range(0, len(df) - window_size, hop_size))} segments")
    
    print(f"\nSpectrograms saved to: {output_dir}")

if __name__ == "__main__":
    generate_spectrograms_sliding()
