<div align="center">

# EEG Emotion Recognition

**基于图神经网络的脑电情绪识别**

Graph Neural Networks · EEG Signal Processing · Affective Computing

![PyTorch](https://img.shields.io/badge/PyTorch-1.12.1-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyG-2.2.0-3874CB)
![Dataset](https://img.shields.io/badge/Dataset-SEED-475569)
[![License](https://img.shields.io/badge/License-Apache%202.0-2F855A)](LICENSE)

Research Project · 2023

[算法速览](#算法速览) · [EEG 图结构建模](#eeg-图结构建模) · [实验设计](#实验设计) · [快速开始](#快速开始) · [技术文章](#技术文章与参考文献)

</div>

<div align="center">
  <img src="docs/readme-tables/01-overview-metrics.svg" alt="EEG 项目核心指标" width="100%" />
</div>

<details>
<summary><strong>查看原始表格（可复制）</strong></summary>

| EEG 通道 | 频带特征 | 模型实现 | 情绪类别 |
| :---: | :---: | :---: | :---: |
| **62** | **5** | **6** | **3** |

</details>
## 项目概述

EEG_Emotion 是一个于 2023 年开展的脑电情绪识别研究项目，探索图神经网络在多通道 EEG 信号分析与情绪分类中的应用。

项目面向 SEED 数据集，将脑电采集通道建模为图节点，将五个频带的差分熵（Differential Entropy, DE）特征作为节点属性，利用通道间连接关系学习图级情绪表示。仓库涵盖脑电特征读取、图结构构建、PyTorch Geometric 数据封装、多种图模型及训练评价流程，并在 DeepGCNs 中探索受试者依赖与受试者独立两种实验设置。

**English overview.** EEG_Emotion is a 2023 research project on graph-based EEG emotion recognition. It represents 62 EEG channels as graph nodes with five-band differential entropy features, implements six graph-learning models, and explores subject-dependent and subject-independent learning through its DeepGCNs experiments.

## 算法速览

六种模型统一面向图级三分类任务。点击英文缩写可查看对应源码。

<div align="center">
  <img src="docs/readme-tables/02-model-overview.svg" alt="六种 EEG 图学习模型与核心机制" width="100%" />
</div>

<details>
<summary><strong>查看算法表格原始内容（含源码链接）</strong></summary>

<table>
  <thead>
    <tr><th align="left">模型名称</th><th align="left">核心机制</th></tr>
  </thead>
  <tbody>
    <tr>
      <td valign="middle"><strong>图卷积网络</strong><br><sub>Graph Convolutional Network</sub><br><a href="model/EEG_GCN.py"><strong>GCN</strong></a></td>
      <td valign="middle">基于归一化邻接关系聚合相邻通道特征，学习脑电图的空间结构表示。</td>
    </tr>
    <tr>
      <td valign="middle"><strong>图注意力网络</strong><br><sub>Graph Attention Network</sub><br><a href="model/EEG_GAT.py"><strong>GAT</strong></a></td>
      <td valign="middle">利用多头图注意力学习邻接节点的特征聚合权重。</td>
    </tr>
    <tr>
      <td valign="middle"><strong>简化图卷积</strong><br><sub>Simplifying Graph Convolution</sub><br><a href="model/EEG_SGC.py"><strong>SGC</strong></a></td>
      <td valign="middle">采用 SGConv 算子构建简化图传播与特征变换模型。</td>
    </tr>
    <tr>
      <td valign="middle"><strong>图 Transformer 卷积</strong><br><sub>Graph Transformer Convolution</sub><br><a href="model/EEG_Transformer.py"><strong>TransformerConv</strong></a></td>
      <td valign="middle">采用查询、键和值的图注意力机制进行邻接节点的信息交互。</td>
    </tr>
    <tr>
      <td valign="middle"><strong>正则化图神经网络</strong><br><sub>Regularized Graph Neural Network</sub><br><a href="model/EEG_RGNN.py"><strong>RGNN</strong></a></td>
      <td valign="middle">参考 EEG 情绪识别 RGNN 方法，实现支持有符号边权的 RSGConv 与可学习对称边权接口。</td>
    </tr>
    <tr>
      <td valign="middle"><strong>深层残差图卷积网络</strong><br><sub>Deep Graph Convolutional Networks</sub><br><a href="model/EEG_DeepGCNs.py"><strong>DeepGCNs</strong></a></td>
      <td valign="middle">采用 Res+ 残差图卷积块、批归一化和 Dropout，探索深层图表示及跨受试者学习。</td>
    </tr>
  </tbody>
</table>

</details>

## EEG 图结构建模

### 1. 脑电特征表示

每个脑电样本表示为图：

$$
\mathcal G=(V,E,X),\qquad X\in\mathbb R^{62\times5},\qquad A\in\mathbb R^{62\times62}
$$

其中 $V$ 是 EEG 通道节点集合，$E$ 是通道连接集合，$X$ 为节点特征矩阵，$A$ 为邻接矩阵。

<div align="center">
  <img src="docs/readme-tables/03-graph-data.svg" alt="EEG 图数据表示" width="100%" />
</div>

<details>
<summary><strong>查看原始表格（可复制）</strong></summary>

| 数据表示 | 维度 / 内容 |
| --- | :---: |
| 节点数量 | 62 |
| 节点特征维度 | 5 |
| 频带 | Delta · Theta · Alpha · Beta · Gamma |
| 特征矩阵 | 62 × 5 |
| 邻接矩阵 | 62 × 62 |
| 情绪类别 | 3 |

</details>
项目直接读取 SEED MATLAB 文件中的 `de_LDS1` 至 `de_LDS15` 特征，将多个试次中的样本组织为 `(samples, 62, 5)` 的节点特征数组，并按试次分配情绪标签。这里使用的是数据集已提取的 DE 特征，而非从原始 EEG 波形重新计算差分熵。

源码：[MATLAB 数据读取](utils/load_m_data.py) · [图特征构建](data_process/feature_x.py)

### 2. 图拓扑与边权设计

<div align="center">
  <img src="docs/readme-tables/04-topology-methods.svg" alt="图拓扑与边权构造方法" width="100%" />
</div>

<details>
<summary><strong>查看原始表格（可复制）</strong></summary>

| 构造方法 | 核心思想 | 实现 |
| --- | --- | --- |
| **局部邻接**<br><sub>Local Connectivity</sub> | 使用预定义通道连接矩阵构建局部图拓扑，转换为 PyG 的 `edge_index`。 | [连接矩阵](utils/local_connect_matrix.py) · [边索引](data_process/edge_index.py) |
| **等权连接**<br><sub>Equal Weight</sub> | 使用局部连接矩阵为已连接节点赋予等权。 | [边权函数](data_process/edge_weight.py) |
| **距离衰减边权**<br><sub>DGCNN-style Weight</sub> | 参考动态 GCN 研究中的距离衰减与距离门限，构造候选边权矩阵。 | [边权函数](data_process/edge_weight.py) |
| **跨半球关系边权**<br><sub>RGNN-style Weight</sub> | 参考 RGNN 的距离关系与跨半球对称通道先验，构造有符号边权。 | [边权函数](data_process/edge_weight.py) |

</details>
默认数据加载流程使用预先保存的局部 `edge_index`。其他边权构造函数作为独立研究实现提供，并非所有模型默认使用的配置。

### 3. 图数据封装与图级分类

**SEED DE 特征 → 节点特征与局部图拓扑 → PyG Data → 图特征学习 → 全局求和池化 → 三类别分类**

[SeedGnnMemoryDataset](data_process/seed_loader_gnn_memory.py) 将每个样本封装为 `Data(x, edge_index, y)`，通过 `InMemoryDataset` 进行处理与缓存，支持 PyG 批量图数据加载。

六种模型均使用全局求和池化（Global Add Pooling）将节点表示转换为图级表示，再通过线性分类器输出 logits：

$$
h_{\mathcal G}=\sum_{v\in V}h_v^{(L)},\qquad z=Wh_{\mathcal G}+b
$$

## 核心模型实现

**GCN / GAT / SGC / TransformerConv：** 分别探索归一化图卷积、多头邻域注意力、SGConv 传播和 Transformer 式图注意力，为 EEG 图表示学习提供不同的模型设计。

**RGNN：** 参考《EEG-Based Emotion Recognition Using Regularized Graph Neural Networks》，构建支持负边权的 RSGConv 算子，以边权绝对值累积计算节点度，并提供基于下三角参数重建对称边权的接口。默认模型实例使用未显式传入边权的配置；此处展示的是代码实现的模型机制，而非完整论文复现实验结论。

**DeepGCNs：** 使用一层初始 GCNConv 与三个 Res+ 残差块，结合 BatchNorm、ReLU 和 Dropout，建立深层图分类模型，并按受试者组织数据开展两种实验设置。

<div align="center">
  <img src="docs/readme-tables/05-model-config.svg" alt="六种 EEG 图学习模型配置对照" width="100%" />
</div>

<details>
<summary><strong>查看模型配置原始表格（可复制）</strong></summary>

| 模型 | 图卷积层 / 块数 | 隐藏维度 | 特殊配置 | Epoch |
| :--- | :---: | :---: | :---: | :---: |
| GCN | 10 | 32 | — | 100 |
| GAT | 3 | 16 | 2 Heads | 100 |
| SGC | 4 | 16 | — | 20 |
| TransformerConv | 2 | 16 | 2 Heads | 100 |
| RGNN | 30 | 16 | K = 5 | 50 |
| DeepGCNs | 1 + 3 | 16 | Res+ | 50 |

</details>

以上为各脚本中的默认配置或训练轮数上限。所有模型默认学习率为 0.01、Batch Size 为 16，采用 Adam 优化器及交叉熵损失。隐藏维度指配置中的 `hidden_channels`，多头模型拼接后的实际维度与之有所不同。

## SEED 数据集

SEED（SJTU Emotion EEG Dataset）是上海交通大学提供的脑电情绪研究数据集。项目使用其已提取的差分熵特征，数据规格为 15 名受试者、62 个脑电通道与三类情绪。

<div align="center">
  <img src="docs/readme-tables/06-emotion-labels.svg" alt="SEED 情绪类别与标签映射" width="100%" />
</div>

<details>
<summary><strong>查看原始表格（可复制）</strong></summary>

| 情绪类别 | 原始标签 | 分类索引 |
| --- | :---: | :---: |
| Negative · 消极 | -1 | 0 |
| Neutral · 中性 | 0 | 1 |
| Positive · 积极 | 1 | 2 |

</details>
数据加载时使用 `label + 1` 将原始标签映射到分类索引。

数据集获取及使用条件请参考 [SEED 官方网站](https://bcmi.sjtu.edu.cn/home/seed/seed.html)。仓库不包含原始数据或已处理数据文件。

## 实验设计

### 受试者依赖与受试者独立

[DeepGCNs 实验脚本](model/EEG_DeepGCNs.py) 按受试者 ID 汇总已处理的 EEG 数据，分别构建以下两类训练评价流程：

<div align="center">
  <img src="docs/readme-tables/07-experiment-design.svg" alt="受试者依赖与受试者独立实验设计" width="100%" />
</div>

<details>
<summary><strong>查看原始表格（可复制）</strong></summary>

| 实验设置 | 训练集 | 测试集 | 研究目标 |
| --- | --- | --- | --- |
| **Subject-Dependent**<br><sub>受试者依赖</sub> | 同一受试者随机 80% 样本 | 该受试者剩余 20% 样本 | 个体内情绪分类 |
| **Subject-Independent**<br><sub>受试者独立 · LOSO</sub> | 其余 14 名受试者的数据 | 留出的 1 名受试者的数据 | 跨受试者泛化 |

</details>
受试者独立设置依次留出 15 名受试者中的一名，构成 Leave-One-Subject-Out（LOSO）实验设计。其余五种模型提供基于示例 SEED 文件的独立训练脚本。

### 评价方式

各模型脚本使用分类准确率（Accuracy）进行评价：

$$
\mathrm{Accuracy}=\frac{N_{\mathrm{correct}}}{N_{\mathrm{evaluated}}}\times100\%
$$

这里介绍的是仓库实现的实验流程与配置。具体准确率以实际训练和评价输出为准。

## 快速开始

### 1. 历史环境

项目于 2023 年实现，建议在独立的、与历史版本兼容的 Python 环境中准备依赖。

<div align="center">
  <img src="docs/readme-tables/08-dependencies.svg" alt="项目核心依赖历史版本" width="100%" />
</div>

<details>
<summary><strong>查看原始表格（可复制）</strong></summary>

| 核心依赖 | 历史版本 |
| --- | :---: |
| PyTorch | 1.12.1 |
| PyTorch Geometric | 2.2.0 |
| NumPy | 1.21.6 |
| SciPy | 1.7.3 |
| pandas | 1.3.5 |

</details>
完整历史依赖记录见 [requirements.txt](requirements.txt)。请根据本机操作系统、Python 版本及 CPU / CUDA 环境选择兼容的 PyTorch、PyG 及相关扩展包。历史清单包含原环境的本地安装路径，宜作为版本参考而非通用的一键安装脚本。

### 2. 数据准备

从 SEED 官方渠道取得 ExtractedFeatures 数据，将文件按以下布局放入仓库根目录：

```text
EEG_Emotion/
└── data/
    └── SEED/
        ├── ExtractedFeatures/
        │   ├── 1_20131027.mat
        │   ├── ...                 # 其他受试者与会话文件
        │   └── label.mat
        ├── local_edge_index.pt     # 预先构建的局部图边索引
        └── processed/             # 图数据缓存，由处理流程生成
```

使用 [edge_index.py](data_process/edge_index.py) 中的 `build_local_edge_index_code()` 可从内置连接矩阵构建局部图边索引。在兼容环境及上述数据目录准备完成后，从仓库根目录执行：

```bash
python -c "import torch; from data_process.edge_index import build_local_edge_index_code; torch.save(build_local_edge_index_code(), 'data/SEED/local_edge_index.pt')"
```

[SeedGnnMemoryDataset](data_process/seed_loader_gnn_memory.py) 负责将各特征文件转换为对应的图数据缓存。使用涉及通道名称索引的边权构造函数时，还需准备相应的 `channel-order.xlsx` 及距离矩阵。

### 3. 模型训练入口

各训练脚本使用相对数据路径。以 GCN 为例，在数据与依赖准备完成后，从仓库根目录进入模型目录执行：

Windows PowerShell：

```powershell
$env:PYTHONPATH = (Get-Location).Path
Set-Location model
python EEG_GCN.py
```

Linux / WSL：

```bash
cd model
PYTHONPATH=.. python EEG_GCN.py
```

其他模型入口见算法速览；DeepGCNs 的两种受试者实验需要完整的受试者数据文件。运行时可按研究需要调整各脚本的 `config`。

## 项目结构

<div align="center">
  <img src="docs/readme-tables/09-project-structure.svg" alt="EEG Emotion 项目结构" width="100%" />
</div>

<details>
<summary><strong>查看原始表格（可复制）</strong></summary>

| 路径 | 职责 |
| --- | --- |
| [data_process/](data_process/) | 脑电特征组织、边索引与边权构造、图数据封装 |
| [model/](model/) | 六种 EEG 图学习模型及训练评价脚本 |
| [utils/](utils/) | MATLAB 数据读取、通道索引和局部连接矩阵 |
| [requirements.txt](requirements.txt) | 2023 年历史环境依赖记录 |

</details>
## 技术文章与参考文献

- [个人技术博客：EEG 与图神经网络相关解析](https://blog.csdn.net/KPer_Yang/article/details/129172252)
- [SEED 数据集及相关论文](https://bcmi.sjtu.edu.cn/home/seed/seed.html)
- *Semi-Supervised Classification with Graph Convolutional Networks* — GCN
- *Graph Attention Networks* — GAT
- *Simplifying Graph Convolutional Networks* — SGC
- *Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification* — TransformerConv
- *EEG-Based Emotion Recognition Using Regularized Graph Neural Networks* — RGNN
- *DeepGCNs: Can GCNs Go as Deep as CNNs?* — DeepGCNs

## License

本仓库采用 [Apache License 2.0](LICENSE)。SEED 数据集及第三方依赖遵循各自的使用与许可条件。
