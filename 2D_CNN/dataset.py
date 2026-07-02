"""
Dataset Loader for Spectrogram-based Fault Classification
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
import config

class SpectrogramDataset(Dataset):
    def __init__(self, spectrograms_dir, fault_types, working_conditions, segment_names, channels):
        self.samples = []
        self.labels = []
        
        spectrograms_dir = Path(spectrograms_dir)
        
        for fault_idx, fault_name in enumerate(fault_types):
            for condition in working_conditions:
                for segment in segment_names:
                    for channel in channels:
                        pattern = f"{fault_name}_{condition}_{segment}_{channel}.npy"
                        
                        files = list(spectrograms_dir.glob(pattern))
                        
                        for file_path in files:
                            self.samples.append(str(file_path))
                            self.labels.append(fault_idx)
        
        self.samples = np.array(self.samples)
        self.labels = np.array(self.labels, dtype=np.int64)
        
        print(f"Dataset loaded: {len(self.samples)} samples")
        print(f"Class distribution: {np.bincount(self.labels)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        spectrogram = np.load(self.samples[idx])
        
        spectrogram = np.expand_dims(spectrogram, axis=0)
        
        spectrogram = torch.FloatTensor(spectrogram)
        
        label = torch.LongTensor([self.labels[idx]])[0]
        
        return spectrogram, label

def get_dataloaders():
    cfg = config.Config()
    
    spectrograms_dir = cfg.OUTPUT_DIR / 'spectrograms'
    
    fault_types = list(cfg.CLASS_NAMES)
    working_conditions = cfg.WORKING_CONDITIONS
    segment_names = cfg.SEGMENT_NAMES
    channels = cfg.CHANNELS
    
    full_dataset = SpectrogramDataset(
        spectrograms_dir,
        fault_types,
        working_conditions,
        segment_names,
        channels
    )
    
    total_size = len(full_dataset)
    train_size = int(cfg.TRAIN_RATIO * total_size)
    val_size = int(cfg.VAL_RATIO * total_size)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False)
    
    print(f"\nData split: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()
    print("\nDataset loader test passed!")
