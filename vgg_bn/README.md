# VGG-A Batch Normalization Experiment

本项目是 Project 2 中 Batch Normalization 部分的实验代码，主要用于比较 VGG-A 与 VGG-A-BN 在 CIFAR-10 数据集上的训练效果，并进一步分析 Batch Normalization 对优化过程的影响。

## 1. 环境依赖

安装依赖：

```bash
pip install -r requirements.txt
```


## 2. 项目结构

```text
vgg_models.py
```
定义 VGG-A 和 VGG-A-BN 两个模型。

```text
train_vgg_compare.py
```
训练 VGG-A 和 VGG-A-BN，并生成 loss 与 accuracy 对比结果。

```text
vgg_loss_landscape.py
```
使用不同 learning rate 训练 VGG-A 和 VGG-A-BN，记录 loss 变化，并生成 loss landscape / loss variation 分析图。

## 3. 运行方式

### 3.1 检查 VGG-A 和 VGG-A-BN 模型结构

运行：

```bash
python vgg_models.py
```
正常情况下将会输出两个模型的输出维度和参数量


### 3.2 训练 VGG-A 和 VGG-A-BN

运行：

```bash
python train_vgg_compare.py
```

该脚本会分别训练 VGG-A 和 VGG-A-BN，并保存训练结果。

生成文件包括：

```text
results/vgg_compare_results.csv
results/vgga_history.csv
results/vggabn_history.csv

figures/vgg_loss_compare.png
figures/vgg_acc_compare.png

checkpoints/vgga_best.pth
checkpoints/vggabn_best.pth
```

其中，`vgg_loss_compare.png` 用于比较两种模型的 loss 曲线，`vgg_acc_compare.png` 用于比较两种模型的 accuracy 曲线。

### 3.3 运行 Loss Landscape 分析

运行：

```bash
python vgg_loss_landscape.py
```

该脚本会使用多个 learning rate 分别训练 VGG-A 和 VGG-A-BN，并记录每个 training step 的 loss。

默认使用的 learning rate 为：

```text
1e-3
2e-3
1e-4
5e-4
```

生成文件包括：

```text
results/loss_landscape_summary.csv

figures/loss_landscape_vgga.png
figures/loss_landscape_vggabn.png
figures/loss_landscape_compare.png
```
其中，`loss_landscape_compare.png` 用于比较 VGG-A 和 VGG-A-BN 在不同学习率下的 loss variation。

