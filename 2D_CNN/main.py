"""
Main script to run the complete 2D-CNN pipeline
"""
import sys
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")

from spectrogram_generator import generate_and_save_spectrograms
from train import train

if __name__ == "__main__":
    print("="*70)
    print("Step 1: Generate STFT Spectrograms")
    print("="*70)
    generate_and_save_spectrograms()
    
    print("\n" + "="*70)
    print("Step 2: Train 2D-CNN Model")
    print("="*70)
    train()
