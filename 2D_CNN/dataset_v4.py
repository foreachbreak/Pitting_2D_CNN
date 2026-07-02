"""
Dataset Loader - STRATIFIED by working condition
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import config

class SpectrogramDataset(Dataset):
    def __init__(self, samples, labels):
        self.samples = np.array(samples)
        self.labels = np.array(labels, dtype=np.int64)
    
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        spectrogram = np.load(self.samples[idx])
        spectrogram = torch.FloatTensor(spectrogram)
        label = torch.LongTensor([self.labels[idx]])[0]
        return spectrogram, label

def get_dataloaders_stratified():
    cfg = config.Config()
    spectrograms_dir = Path(cfg.OUTPUT_DIR / 'spectrograms_v3')
    
    samples = []
    labels = []
    condition_info = []
    
    for fault_idx, fault_name in enumerate(list(cfg.CLASS_NAMES)):
        for condition in cfg.WORKING_CONDITIONS:
            pattern = f"{fault_name}_{condition}_*.npy"
            files = list(spectrograms_dir.glob(pattern))
            
            for file_path in files:
                samples.append(str(file_path))
                labels.append(fault_idx)
                condition_info.append(condition)
    
    samples = np.array(samples)
    labels = np.array(labels)
    condition_info = np.array(condition_info)
    
    test_conditions = ['torque_circulation_2000rpm_20Nm', 'speed_circulation_10Nm-1000rpm']
    train_mask = ~np.isin(condition_info, test_conditions)
    test_mask = np.isin(condition_info, test_conditions)
    
    train_samples = samples[train_mask]
    train_labels = labels[train_mask]
    
    test_val_samples = samples[test_mask]
    test_val_labels = labels[test_mask]
    
    val_size = int(0.3 * len(test_val_samples))
    val_indices = np.random.choice(len(test_val_samples), val_size, replace=False)
    test_indices = np.setdiff1d(np.arange(len(test_val_samples)), val_indices)
    
    val_samples = test_val_samples[val_indices]
    val_labels = test_val_labels[val_indices]
    test_samples = test_val_samples[test_indices]
    test_labels = test_val_labels[test_indices]
    
    train_dataset = SpectrogramDataset(train_samples, train_labels)
    val_dataset = SpectrogramDataset(val_samples, val_labels)
    test_dataset = SpectrogramDataset(test_samples, test_labels)
    
    print(f"Dataset loaded: {len(samples)} total samples")
    print(f"Train: {len(train_dataset)} samples")
    print(f"Val: {len(val_dataset)} samples")
    print(f"Test: {len(test_dataset)} samples")
    print(f"Train class distribution: {np.bincount(train_labels)}")
    print(f"Test class distribution: {np.bincount(test_labels)}")
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders_stratified()
    print("\nStratified dataset loader test passed!")
