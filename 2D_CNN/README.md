# 2D-CNN 齿轮箱故障诊断

## 目录结构

```
2D_CNN/
├── config.py                          # 配置文件
├── model_v5.py                        # DeepCNN + Attention 模型
├── dataset_v3.py                      # 数据集加载器（滑动窗口）
├── spectrogram_generator_v3.py        # 谱图生成器（滑动窗口）
├── train_v7.py                        # 集成训练脚本
├── plot_visualization.py              # T-SNE和类别谱图可视化
├── plot_confusion_matrix.py           # 混淆矩阵可视化
├── list_runs.py                       # 查看所有运行记录
├── organize_runs.py                   # 整理历史运行记录
├── README.md                          # 项目说明文档
│
├── data/                              # 数据目录
│   ├── spectrograms/                  # 旧版本谱图
│   ├── spectrograms_v2/               # 中间版本谱图
│   └── spectrograms_v3/               # 滑动窗口谱图（实际使用）
│
└── runs/                              # 运行记录目录（每次运行都会创建一个新子目录）
    ├── initial_run_20260505_211242/   # 示例：初始运行
    │   ├── models/                    # 模型文件
    │   │   ├── fold_0_best.pth
    │   │   ├── fold_1_best.pth
    │   │   └── fold_2_best.pth
    │   ├── visualizations/            # 可视化
    │   │   ├── tsne_plot.png
    │   │   └── class_spectrograms/
    │   ├── logs/                      # 日志
    │   ├── results/                   # 结果
    │   ├── config.yaml                # 配置文件
    │   └── summary.txt                # 运行总结
    └── run_20260505_213000/           # 自动命名的运行（时间戳）
```

## 使用方法

### 1. 生成谱图（如果还没有）
```bash
python spectrogram_generator_v3.py
```

### 2. 训练模型

**方式一：使用自动时间戳命名**
```bash
python train_v7.py
```
会自动创建类似 `run_20260505_213000` 的目录

**方式二：使用自定义名称**
```bash
python train_v7.py --name my_experiment
```
会创建 `runs/my_experiment` 目录

### 3. 生成可视化

**方式一：使用最新的运行**
```bash
python plot_visualization.py
```

**方式二：指定某个运行**
```bash
python plot_visualization.py --run run_20260505_213000
```

### 4. 查看所有运行记录
```bash
python list_runs.py
```
会显示所有运行的名称、时间、准确率和备注

### 5. 绘制混淆矩阵
```bash
# 使用最新运行
python plot_confusion_matrix.py

# 指定运行
python plot_confusion_matrix.py --run initial_run_20260505_211242
```
会在 `visualizations/` 目录下生成 `confusion_matrix.png`

## 每次运行的内容

每个运行目录包含：
- `config.yaml` - 本次运行的配置
- `summary.txt` - 运行总结（准确率、时间等）
- `logs/training.log` - 完整的训练日志
- `models/` - 三个折的模型
- `results/` - 分类报告和混淆矩阵
- `visualizations/` - T-SNE和各类别的谱图（运行可视化脚本后生成）

## 当前结果

| 指标 | 值 |
|------|-----|
| 集成测试准确率 | **99.02%** |
| 训练样本数 | 672（原始） + 16倍数据增强 |
| 测试样本数 | 102 |

### 各类别性能

| 类别 | Precision | Recall | F1-Score |
|------|-----------|--------|----------|
| Health | 1.00 | 1.00 | 1.00 |
| Pitting_L | 1.00 | 1.00 | 1.00 |
| Pitting_M | 0.97 | 1.00 | 0.99 |
| Pitting_H | 1.00 | 0.95 | 0.97 |
