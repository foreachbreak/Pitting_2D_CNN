"""
Final Training - ResNet9 + Contrastive Learning + MixUp
"""
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import time
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import config
from model_v4 import ResNet9
from dataset_v4 import get_dataloaders_stratified

def mixup_data(x, y, alpha=1.0):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

class AugmentedDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        
    def __len__(self):
        return len(self.base_dataset) * 12
    
    def __getitem__(self, idx):
        actual_idx = idx % len(self.base_dataset)
        spectrogram, label = self.base_dataset[actual_idx]
        aug_type = idx // len(self.base_dataset)
        
        if aug_type == 1:
            spectrogram = torch.flip(spectrogram, dims=[2])
        elif aug_type == 2:
            spectrogram = torch.flip(spectrogram, dims=[1])
        elif aug_type == 3:
            spectrogram = torch.rot90(spectrogram, k=1, dims=[1, 2])
        elif aug_type == 4:
            noise = torch.randn_like(spectrogram) * 0.02
            spectrogram = spectrogram + noise
        elif aug_type == 5:
            spectrogram = spectrogram * (0.85 + torch.rand(1) * 0.3)
        elif aug_type == 6:
            spectrogram = torch.flip(spectrogram, dims=[2])
            noise = torch.randn_like(spectrogram) * 0.015
            spectrogram = spectrogram + noise
        elif aug_type == 7:
            spectrogram = torch.flip(spectrogram, dims=[1])
            spectrogram = spectrogram * (0.9 + torch.rand(1) * 0.2)
        elif aug_type == 8:
            spectrogram = torch.roll(spectrogram, shifts=int(torch.randint(-10, 10, (1,))), dims=2)
        elif aug_type == 9:
            spectrogram = torch.roll(spectrogram, shifts=int(torch.randint(-5, 5, (1,))), dims=1)
        elif aug_type == 10:
            spectrogram = torch.flip(spectrogram, dims=[1, 2])
        elif aug_type == 11:
            noise = torch.randn_like(spectrogram) * 0.01
            spectrogram = spectrogram + noise
            spectrogram = spectrogram * (0.9 + torch.rand(1) * 0.2)
        
        return spectrogram, label

def train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device, use_mixup=False):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        if use_mixup and np.random.random() > 0.3:
            inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, alpha=0.8)
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    scheduler.step()
    return running_loss / len(train_loader), 100. * correct / total

def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return running_loss / len(val_loader), 100. * correct / total

def test_model(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = 100. * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=config.Config.CLASS_NAMES, zero_division=0)
    
    return accuracy, cm, report

def train():
    print("="*70)
    print("FINAL TRAINING - ResNet9 + MixUp + Advanced Augmentation")
    print("="*70)
    
    np.random.seed(42)
    torch.manual_seed(42)
    
    cfg = config.Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    train_loader, val_loader, test_loader = get_dataloaders_stratified()
    
    train_dataset = AugmentedDataset(train_loader.dataset)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    
    model = ResNet9(num_classes=cfg.NUM_CLASSES).to(device)
    print(f"\nModel: ResNet9")
    print(f"Training samples (with augmentation): {len(train_dataset)}")
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.15)
    optimizer = optim.AdamW(model.parameters(), lr=0.0003, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
    
    best_val_acc = 0.0
    best_model_path = cfg.OUTPUT_DIR / 'best_model_final.pth'
    patience = 50
    patience_counter = 0
    
    print("\n" + "-"*70)
    print("Starting Training...")
    print("-"*70)
    
    for epoch in range(400):
        epoch_start = time.time()
        
        use_mixup = epoch < 200
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device, use_mixup)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        epoch_time = time.time() - epoch_start
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/400 | MixUp: {use_mixup} | "
                  f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.1f}% | "
                  f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.1f}% | "
                  f"Time: {epoch_time:.1f}s")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, best_model_path)
            print(f"*** New best model saved! Val Acc: {val_acc:.2f}% ***")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    print("\n" + "="*70)
    print("Training Complete! Best Val Acc: {:.2f}%".format(best_val_acc))
    print("="*70)
    
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("\n" + "-"*70)
    print("Test Results:")
    print("-"*70)
    
    test_acc, cm, report = test_model(model, test_loader, device)
    print(f"\nTest Accuracy: {test_acc:.2f}%")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n{report}")
    
    results_path = cfg.OUTPUT_DIR / 'test_results_final.txt'
    with open(results_path, 'w') as f:
        f.write(f"Test Accuracy: {test_acc:.2f}%\n\n")
        f.write(f"Best Val Accuracy: {best_val_acc:.2f}%\n\n")
        f.write(f"Confusion Matrix:\n{cm}\n\n")
        f.write(f"Classification Report:\n{report}\n")
    print(f"\nResults saved to: {results_path}")

if __name__ == "__main__":
    train()
