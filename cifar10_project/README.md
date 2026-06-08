# Project 2 - Task 1：CIFAR-10 图像分类实验

## 1. 项目结构

```text
cifar10_project
│
├── models.py
├── train_baseline.py
├── train_experiments.py
├── visualize_best.py
│
├── data/
│   └── CIFAR-10 数据集
│
├── checkpoints/
│   └── 保存的模型权重
│
├── figures/
│   ├── 训练曲线
│   ├── 混淆矩阵
│   ├── 错误分类样例
│   └── 第一层卷积核可视化
│
├── results/
│   ├── experiment_results.csv
│   ├── 各实验训练记录
│   └── best_model_visualization_summary.csv
│
└── README.md
```

## 2. 实验环境

安装依赖：

```bash
pip install -r requirements.txt
```



## 3. 运行方法

### 3.1 训练 baseline 模型

运行：

```bash
python train_baseline.py
```

该脚本会训练基础 CNN 模型，并保存以下文件：

```text
baseline_history.csv
baseline_result.csv
checkpoints/baseline_best_model.pth
figures/baseline_loss_curve.png
figures/baseline_acc_curve.png
```

### 3.2 运行所有对比实验

运行：

```bash
python train_experiments.py
```

该脚本会运行多组实验，包括：

* baseline 模型
* 更大 filters 的模型
* LeakyReLU 激活函数模型
* GELU 激活函数模型
* 不同 weight decay 设置
* SGD 优化器
* AdamW 优化器

实验结果会保存到：

```text
results/experiment_results.csv
```

各组实验中的最佳模型权重会保存到：

```text
checkpoints/
```

### 3.3 可视化最佳模型

运行：

```bash
python visualize_best.py
```

该脚本会根据 `results/experiment_results.csv` 自动选择测试准确率最高的模型，并生成可视化结果。

生成文件包括：

```text
figures/best_confusion_matrix.png
figures/best_wrong_examples.png
figures/best_first_layer_filters.png
results/best_model_visualization_summary.csv
```
