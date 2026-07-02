"""
Final Training - DeepCNN + Attention + Random Split
"""
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import time
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import config
from model_v5 import DeepCNN
from dataset_v3 import get_dataloaders
import sys


class AugmentedDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        
    def __len__(self):
        return len(self.base_dataset) * 16
    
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
        elif aug_type == 12:
            spectrogram = torch.flip(spectrogram, dims=[2])
            spectrogram = torch.roll(spectrogram, shifts=int(torch.randint(-5, 5, (1,))), dims=1)
        elif aug_type == 13:
            spectrogram = torch.flip(spectrogram, dims=[1])
            noise = torch.randn_like(spectrogram) * 0.01
            spectrogram = spectrogram + noise
        elif aug_type == 14:
            spectrogram = spectrogram * (0.8 + torch.rand(1) * 0.4)
        elif aug_type == 15:
            noise = torch.randn_like(spectrogram) * 0.025
            spectrogram = spectrogram + noise
        
        return spectrogram, label


def train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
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
    
    return accuracy, cm, report, np.array(all_preds), np.array(all_labels)


def train(run_name=None):
    print("="*70)
    print("FINAL TRAINING - DeepCNN + Attention + 16x Augmentation")
    print("="*70)
    
    cfg = config.Config()
    
    # 创建运行管理器
    run_manager = config.RunManager(cfg.RUNS_DIR, run_name)
    dirs = run_manager.get_dirs()
    print(f"\n运行目录: {dirs['run']}")
    
    # 保存配置
    run_manager.save_config(cfg)
    
    # 重定向日志输出
    log_file = dirs['logs'] / "training.log"
    class Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj)
                f.flush()
        def flush(self):
            for f in self.files:
                f.flush()
    
    log_f = open(log_file, "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n设备: {device}")
    
    train_loader, val_loader, test_loader = get_dataloaders()
    
    train_dataset = AugmentedDataset(train_loader.dataset)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    
    all_preds = []
    all_labels = None
    
    for fold in range(3):
        print(f"\n" + "="*50)
        print(f"折 {fold+1}/3")
        print("="*50)
        
        model = DeepCNN(num_classes=cfg.NUM_CLASSES).to(device)
        
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
        
        best_val_acc = 0.0
        patience = 30
        patience_counter = 0
        
        for epoch in range(200):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device)
            
            if epoch % 10 == 0:
                val_loss, val_acc = validate(model, val_loader, criterion, device)
                print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.1f}% | Val Acc: {val_acc:.1f}%")
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0
                    torch.save(model.state_dict(), dirs['models'] / f'fold_{fold}_best.pth')
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"早停！在 Epoch {epoch} 处。")
                        break
        
        model.load_state_dict(torch.load(dirs['models'] / f'fold_{fold}_best.pth'))
        _, _, _, preds, labels = test_model(model, test_loader, device)
        all_preds.append(preds)
        
        if all_labels is None:
            all_labels = labels
    
    ensemble_preds = np.round(np.mean(all_preds, axis=0))
    ensemble_accuracy = 100. * np.sum(ensemble_preds == all_labels) / len(all_labels)
    
    print("\n" + "="*70)
    print("集成结果:")
    print("="*70)
    print(f"\n集成测试准确率: {ensemble_accuracy:.2f}%")
    
    cm = confusion_matrix(all_labels, ensemble_preds)
    report = classification_report(all_labels, ensemble_preds, target_names=cfg.CLASS_NAMES, zero_division=0)
    
    print(f"\n混淆矩阵:\n{cm}")
    print(f"\n分类报告:\n{report}")
    
    results_path = dirs['results'] / 'ensemble_results.txt'
    with open(results_path, 'w', encoding="utf-8") as f:
        f.write(f"集成测试准确率: {ensemble_accuracy:.2f}%\n\n")
        f.write(f"混淆矩阵:\n{cm}\n\n")
        f.write(f"分类报告:\n{report}\n")
    print(f"\n结果已保存到: {results_path}")
    
    # 保存总结信息
    summary_path = dirs['run'] / 'summary.txt'
    with open(summary_path, 'w', encoding="utf-8") as f:
        f.write(f"运行名称: {run_manager.run_name}\n")
        f.write(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"准确率: {ensemble_accuracy:.2f}%\n")
        f.write(f"设备: {str(device)}\n")
    
    log_f.close()
    sys.stdout = sys.__stdout__
    
    return run_manager.run_name


if __name__ == "__main__":
    # 支持自定义运行名称
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str, default=None, help='自定义运行名称')
    args = parser.parse_args()
    
    train(args.name)
