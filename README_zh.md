# EpiFuse

面向抗体条件的表位预测模型，融合关系消息路由与接触证据汇聚。

本目录是可独立上传 GitHub 的代码副本。包含当前主模型、AsEP-ratio / AsEP-group / SAbDab 配置、训练、消融、数据构图和预测入口。详细安装说明见 [英文 README](README.md)。

## 快速使用

在 Python 3.10 环境中，按英文 README 安装 PyTorch 2.2.1、匹配的 torch-scatter 和其余依赖。

```bash
# 检查模型，不启动训练
python train.py --split group --check

# AsEP-ratio
python train.py --split ratio --data /path/to/graphs.pt --splits /path/to/splits.pt --gpu 0 --seed 42

# AsEP-group
python train.py --split group --data /path/to/graphs.pt --splits /path/to/splits.pt --gpu 1 --seed 42

# SAbDab：使用检查点中保存的原训练配置
python train.py --split sabdab --data /path/to/sabdab_graphs.pt --splits /path/to/sabdab_splits.pt --gpu 0 --seed 999

# 关闭关系路由；另有 wo-consistency、wo-logsumexp 等变体
python train.py --split group --variant wo-routing --data /path/to/graphs.pt --splits /path/to/splits.pt --gpu 0 --seed 42
```

训练结果保存在 `outputs/checkpoints/<run_id>/`。每次自动生成不同的运行名称，可重复运行同一随机种子。

## 数据与模型

- 采用五层双图编码器，抗原侧第 2–5 层使用注意力关系路由。
- 默认保留 105 维残基特征，包括末尾的九维局部坐标基方向；默认不使用 PLM 或表面分支。
- group 配置保留当前采用的调参值，包括表位 BCE 正类权重 30。
- 数据、权重、运行日志和论文材料均未打包。
- 构图入口接收已经筛选好的抗原表面 / 抗体 CDR 结构及正确对齐的标签；格式见 [数据说明](docs/DATA.md)。

本目录为独立整理的发布副本。代码继承部分的许可状态见 [LICENSE.md](LICENSE.md)。
