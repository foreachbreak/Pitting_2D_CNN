"""
Training Script for 2D-CNN Fault Classification
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import time
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import config
from model import SpectrogramCNN
from dataset import get_dataloaders

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, labels) in enumerate(train_loader):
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
        
        if (batch_idx + 1) % 5 == 0:
            print(f"    Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.4f}")
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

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
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def test(model, test_loader, device):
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
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    accuracy = 100. * np.sum(all_preds == all_labels) / len(all_labels)
    
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=config.Config.CLASS_NAMES)
    
    return accuracy, cm, report

def train():
    print("="*70)
    print("2D-CNN Training for Gearbox Fault Classification")
    print("="*70)
    
    cfg = config.Config()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    train_loader, val_loader, test_loader = get_dataloaders()
    
    model = SpectrogramCNN(num_classes=cfg.NUM_CLASSES).to(device)
    print(f"\nModel architecture:\n{model}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    
    writer = SummaryWriter(cfg.OUTPUT_DIR / 'runs')
    
    best_val_acc = 0.0
    best_model_path = cfg.OUTPUT_DIR / 'best_model.pth'
    
    print("\n" + "-"*70)
    print("Starting Training...")
    print("-"*70)
    
    for epoch in range(cfg.EPOCHS):
        epoch_start = time.time()
        print(f"\nEpoch {epoch+1}/{cfg.EPOCHS}")
        print("-"*40)
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        
        epoch_time = time.time() - epoch_start
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"Epoch Time: {epoch_time:.2f}s")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, best_model_path)
            print(f"*** New best model saved! Val Acc: {val_acc:.2f}% ***")
    
    writer.close()
    
    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    
    print("\nLoading best model for testing...")
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("\n" + "-"*70)
    print("Test Results:")
    print("-"*70)
    
    test_acc, cm, report = test(model, test_loader, device)
    print(f"\nTest Accuracy: {test_acc:.2f}%")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n{report}")
    
    results_path = cfg.OUTPUT_DIR / 'test_results.txt'
    with open(results_path, 'w') as f:
        f.write(f"Test Accuracy: {test_acc:.2f}%\n\n")
        f.write(f"Confusion Matrix:\n{cm}\n\n")
        f.write(f"Classification Report:\n{report}\n")
    print(f"\nResults saved to: {results_path}")

if __name__ == "__main__":
    train()
