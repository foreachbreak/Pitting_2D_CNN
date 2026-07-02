"""
Generate T-SNE visualization and spectrogram plots for all classes
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from pathlib import Path
import config
from model_v5 import DeepCNN
from dataset_v3 import get_dataloaders
import argparse

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


def extract_features(model, loader, device):
    model.eval()
    features = []
    labels = []
    
    with torch.no_grad():
        for inputs, lbls in loader:
            inputs = inputs.to(device)
            x = model.conv1(inputs)
            x = model.bn1(x)
            x = torch.relu(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            x = model.layer5(x)
            x = model.layer6(x)
            x = model.attention(x)
            x = model.adaptive_pool(x)
            feat = x.view(x.size(0), -1).cpu().numpy()
            
            features.append(feat)
            labels.extend(lbls.numpy())
    
    return np.vstack(features), np.array(labels)


def plot_tsne(features, labels, class_names, save_path):
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_result = tsne.fit_transform(features)
    
    plt.figure(figsize=(10, 8))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, class_name in enumerate(class_names):
        mask = labels == i
        plt.scatter(
            tsne_result[mask, 0],
            tsne_result[mask, 1],
            c=colors[i],
            label=class_name,
            alpha=0.7,
            s=100
        )
    
    plt.title('T-SNE特征可视化', fontsize=24, fontweight='bold')
    plt.xlabel('T-SNE维度1', fontsize=20)
    plt.ylabel('T-SNE维度2', fontsize=20)
    plt.legend(fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved T-SNE plot: {save_path}")


def plot_class_spectrograms(loader, class_names, save_dir):
    save_dir.mkdir(parents=True, exist_ok=True)
    
    class_samples = {i: None for i in range(len(class_names))}
    
    for inputs, labels in loader:
        for i, label in enumerate(labels):
            idx = label.item()
            if class_samples[idx] is None:
                class_samples[idx] = inputs[i].numpy()
                if all(s is not None for s in class_samples.values()):
                    break
    
    for class_idx, class_name in enumerate(class_names):
        if class_samples[class_idx] is not None:
            spectrogram = class_samples[class_idx]
            
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            fig.suptitle(f'{class_name} - 六通道时频谱图', fontsize=24, fontweight='bold')
            
            channels = ['电机振动X', '电机振动Y', '电机振动Z', '变速箱振动X', '变速箱振动Y', '变速箱振动Z']
            
            for i, ax in enumerate(axes.flatten()):
                im = ax.imshow(spectrogram[i], aspect='auto', origin='lower', cmap='viridis')
                ax.set_title(channels[i], fontsize=20)
                ax.set_xlabel('时间', fontsize=16)
                ax.set_ylabel('频率', fontsize=16)
            
            plt.tight_layout()
            save_path = save_dir / f'{class_name}_spectrogram.png'
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
            print(f"Saved spectrogram for {class_name}: {save_path}")


def find_latest_run(runs_dir):
    """查找最新的运行目录"""
    run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], reverse=True)
    if run_dirs:
        return run_dirs[0]
    return None


def main(run_name=None):
    cfg = config.Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 确定运行目录
    if run_name:
        run_dir = cfg.RUNS_DIR / run_name
        if not run_dir.exists():
            print(f"错误：运行目录不存在: {run_dir}")
            return
    else:
        run_dir = find_latest_run(cfg.RUNS_DIR)
        if not run_dir:
            print("错误：没有找到运行记录")
            return
    
    print(f"使用运行: {run_dir.name}")
    
    # 设置可视化保存目录
    visualizations_dir = run_dir / "visualizations"
    visualizations_dir.mkdir(parents=True, exist_ok=True)
    
    train_loader, val_loader, test_loader = get_dataloaders()
    
    model = DeepCNN(num_classes=cfg.NUM_CLASSES).to(device)
    
    # 加载第一个折的模型
    model_path = run_dir / "models" / "fold_0_best.pth"
    if not model_path.exists():
        print(f"错误：模型文件不存在: {model_path}")
        return
    
    model.load_state_dict(torch.load(model_path))
    
    print("Extracting features...")
    features, labels = extract_features(model, test_loader, device)
    
    print("Plotting T-SNE...")
    tsne_path = visualizations_dir / "tsne_plot.png"
    plot_tsne(features, labels, cfg.CLASS_NAMES, tsne_path)
    
    print("Plotting class spectrograms...")
    class_spec_dir = visualizations_dir / "class_spectrograms"
    plot_class_spectrograms(test_loader, cfg.CLASS_NAMES, class_spec_dir)
    
    print(f"\nDone! 所有可视化已保存到: {visualizations_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='生成可视化')
    parser.add_argument('--run', type=str, default=None, help='指定运行名称（例如：run_20250505_123456）')
    args = parser.parse_args()
    
    main(args.run)
