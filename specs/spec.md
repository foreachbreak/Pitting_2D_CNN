# MCC5-THU 变速箱故障诊断数据集特征分析规格

## 1. 项目概述

### 1.1 项目名称
MCC5-THU 变速箱齿轮故障时频域特征分析系统

### 1.2 项目目标
对 MCC5-THU 数据集中 `gear_pitting_`、`gear_wear_` 和 `health_` 三类齿轮状态进行时域、频域、时频域特征提取与可视化分析。

### 1.3 数据源
- **来源**: MCC5-THU Gearbox Fault Diagnosis Datasets
- **路径**: `D:\rmworkkkk\ms_dianshi\code\Multi-mode Fault Diagnosis Datasets of Gearbox Under Variable Working Conditions\MCC5-THU gearbox fault diagnosis datasets`
- **采样频率**: 12.8 kHz
- **数据格式**: CSV (8列: speed, torque, motor_vibration_x/y/z, gearbox_vibration_x/y/z)

## 2. 分析范围

### 2.1 故障类型
| 类型 | 文件前缀 | 严重程度 |
|------|----------|----------|
| 健康状态 | `health_` | - |
| 齿轮点蚀 | `gear_pitting_` | L/M/H |
| 齿轮磨损 | `gear_wear_` | L/M/H |

### 2.2 工况类型
- **速度循环 (speed_circulation)**: 固定负载，变化速度
  - 负载: 10Nm, 20Nm
  - 速度: 1000rpm, 2000rpm, 3000rpm
- **扭矩循环 (torque_circulation)**: 固定速度，变化负载
  - 速度: 1000rpm, 2000rpm, 3000rpm
  - 负载: 10Nm, 20Nm

### 2.3 分析通道
- motor_vibration_x, motor_vibration_y, motor_vibration_z
- gearbox_vibration_x, gearbox_vibration_y, gearbox_vibration_z

## 3. 功能规格

### 3.1 时域特征
- 均值 (Mean)
- 标准差 (Standard Deviation)
- 峰值 (Peak Value)
- 峰峰值 (Peak-to-Peak)
- 有效值 (RMS)
- 偏度 (Skewness)
- 峰度 (Kurtosis)
- 波形指标 (Shape Factor)
- 峰值指标 (Crest Factor)
- 脉冲指标 (Impulse Factor)

### 3.2 频域特征
- 频谱均值 (Mean Frequency)
- 频谱标准差 (Std of Frequency)
- 频谱峰值频率 (Peak Frequency)
- 频谱重心频率 (FC)
- 频谱均方根频率 (RMSF)
- 频谱频率方差 (VF)
- 主频带能量占比 (Energy Ratio in Main Band)

### 3.3 时频域特征
- 短时傅里叶变换 (STFT) 频谱图
- 连续小波变换 (CWT) 时频图
- STFT 能量分布统计

### 3.4 可视化输出
- 时域波形图
- 频谱图
- STFT 时频图
- 特征柱状图对比
- 特征热力图

## 4. 输出结构

### 4.1 目录结构
```
results/
├── run_YYYYMMDD_HHMMSS/
│   ├── gear_pitting/
│   │   ├── speed_circulation/
│   │   │   ├── time_domain/
│   │   │   ├── frequency_domain/
│   │   │   └── time_frequency/
│   │   └── torque_circulation/
│   │       └── ...
│   ├── gear_wear/
│   │   └── ...
│   └── health/
│       └── ...
└── figures/
    ├── {故障类型}_{工况}_{特征类型}.png
    └── summary/
```

### 4.2 字体规格
- 标题字体: 24号
- 轴标签字体: 18号
- 图例字体: 16号
- 中文标签支持

## 5. 技术架构

### 5.1 模块划分
```
analysis/
├── config.py           # 配置模块
├── data_loader.py      # 数据加载模块
├── time_domain.py      # 时域特征提取
├── frequency_domain.py # 频域特征提取
├── time_frequency.py   # 时频域分析
├── visualization.py   # 可视化模块
└── main.py             # 主程序
```

### 5.2 关键配置项 (config.py)
- 数据路径配置
- 故障类型列表
- 工况类型列表
- 严重程度列表
- 采样频率
- 分析通道选择
- 输出路径配置
- 字体配置

## 6. 验收标准

### 6.1 功能验收
- [ ] 成功加载所有指定故障类型数据
- [ ] 时域特征计算正确
- [ ] 频域特征计算正确
- [ ] STFT时频分析正确
- [ ] 图表中文显示正常
- [ ] 字体大小符合规格
- [ ] 输出目录结构正确

### 6.2 质量验收
- [ ] 所有图表包含中文标签
- [ ] 图表可区分不同故障类型
- [ ] 图表可区分不同工况类型
- [ ] 特征数值合理有效

## 7. 依赖库

- numpy
- pandas
- scipy
- matplotlib
- seaborn
- pywt (PyWavelets)
