"""
绘制混淆矩阵图
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import config
from sklearn.metrics import confusion_matrix
import argparse

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


def find_latest_run(runs_dir):
    """查找最新的运行目录"""
    run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], reverse=True)
    if run_dirs:
        return run_dirs[0]
    return None


def parse_results(file_path):
    """解析结果文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 提取混淆矩阵
    cm_start = content.find('Confusion Matrix:')
    if cm_start == -1:
        return None, None
    
    cm_section = content[cm_start:]
    cm_lines = []
    for line in cm_section.split('\n'):
        line = line.strip()
        if line.startswith('[') and line.endswith(']'):
            # 提取数字
            nums = []
            for part in line.replace('[', '').replace(']', '').split():
                if part.isdigit():
                    nums.append(int(part))
            if nums:
                cm_lines.append(nums)
    
    if len(cm_lines) == 0:
        return None, None
    
    # 提取准确率
    acc_line = [l for l in content.split('\n') if 'Ensemble Test Accuracy' in l or '准确率' in l]
    accuracy = ''
    if acc_line:
        accuracy = acc_line[0].strip()
    
    return np.array(cm_lines), accuracy


def plot_confusion_matrix(cm, class_names, save_path, accuracy=''):
    """绘制混淆矩阵"""
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    
    # 颜色条
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=16)
    
    # 设置标签
    ax.set(xticks=np.arange(len(class_names)),
           yticks=np.arange(len(class_names)),
           xticklabels=class_names,
           yticklabels=class_names)
    
    # 设置标题（提取准确率数值）
    title = ''
    if accuracy:
        # 提取准确率数值
        import re
        acc_match = re.search(r'(\d+\.\d+)%', accuracy)
        if acc_match:
            title = f'整体准确率（{acc_match.group(1)}%）'
        else:
            title = f'整体准确率'
    else:
        title = '整体准确率'
    ax.set_title(title, fontsize=24, fontweight='bold', pad=20)
    
    # 设置坐标轴标签
    ax.set_xlabel('预测标签', fontsize=20, labelpad=15)
    ax.set_ylabel('真实标签', fontsize=20, labelpad=15)
    
    # 旋转刻度标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=16)
    plt.setp(ax.get_yticklabels(), fontsize=16)
    
    # 在每个单元格中添加数值
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=20, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"混淆矩阵已保存到: {save_path}")


def main(run_name=None):
    cfg = config.Config()
    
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
    
    # 查找结果文件
    results_dir = run_dir / "results"
    result_files = list(results_dir.glob("*.txt"))
    
    if not result_files:
        print(f"错误：在 {results_dir} 没有找到结果文件")
        return
    
    result_file = result_files[0]
    print(f"读取结果文件: {result_file}")
    
    cm, accuracy = parse_results(result_file)
    
    if cm is None:
        print("错误：无法解析结果文件")
        return
    
    print(f"\n混淆矩阵:")
    print(cm)
    
    # 绘制
    visualizations_dir = run_dir / "visualizations"
    visualizations_dir.mkdir(parents=True, exist_ok=True)
    
    save_path = visualizations_dir / "confusion_matrix.png"
    plot_confusion_matrix(cm, cfg.CLASS_NAMES, save_path, accuracy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='绘制混淆矩阵')
    parser.add_argument('--run', type=str, default=None, help='指定运行名称')
    args = parser.parse_args()
    
    main(args.run)
