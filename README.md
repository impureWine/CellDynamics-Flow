# CellDynamics Flow

**单细胞造血分化拟时间轨迹与转录动力学交互驾驶舱**

把 GATA1 的表达设为零，模型会把干祖细胞的命运概率分给哪些谱系？CellDynamics Flow 把这个问题放在同一张造血分化图上。沿时间轴可以追踪干祖细胞走向红系、髓系和淋巴系的过程；切换虚拟扰动后，可以比较同一批细胞的命运概率和发育方向如何改变。

项目使用 Scanpy 从单细胞表达矩阵推断轨迹，用 PyTorch 多任务网络 DeepFateNet 同时预测拟时间和谱系概率，再通过 Streamlit 驾驶舱或 FastAPI 接口读取结果。默认演示使用两个可离线生成的合成批次，各含 1,800 个细胞、600 个基因和 8 个造血亚群。

## 启动驾驶舱

在仓库根目录运行。安装了 Docker Compose 的环境可用一条命令构建并启动两个服务。首次构建会安装依赖、生成合成数据并训练模型。

```sh
docker compose up --build
```

打开[交互驾驶舱](http://localhost:8501)。要从脚本读取同一数据集，或试调基因趋势与扰动接口，请打开 [API 文档](http://localhost:8000/docs)。

### 用本地 Python 运行

在 Python 3.12 或 3.13 虚拟环境中执行以下命令。模型自动选择可用的 CUDA 或 CPU。首次安装依赖需要网络；随后合成数据、训练和本地界面均可离线运行。

```sh
python -m pip install -r requirements.txt
python -m src.data_pipeline --mode synthetic
python -m src.trajectory_analysis
python -m src.models.deep_dynamics
python -m streamlit run app/ui.py
```

处理后的训练集、跨批次测试集及模型保存在 `data/processed/`。下次启动只需执行最后一行。本地模式直接读取这些文件。要切换到 HTTP 模式，在另一终端运行 `python -m uvicorn app.server:app --port 8000`，再在驾驶舱侧栏选择 **API**。

## 跟做一次 GATA1 虚拟敲除

### 上传自己的数据

在侧栏 **Dataset** 中选择 **上传自己的数据**，选择一个 `.h5ad` 文件，再点击 **处理数据**。本地和 Docker 驾驶舱均在当前 Streamlit 会话中处理上传文件。

- 文件上限为 64 MB，支持 12–8,000 个细胞。把非负整数原始计数放在 `layers["counts"]` 或 `X` 中，并在 `obs["cell_type"]` 中提供细胞类型。细胞和基因 ID 必须唯一。
- 含 HSC 注释的数据使用 CD34 表达最高的 HSC 作为根细胞。其他数据可在 `uns["iroot"]` 提供一个从零开始的细胞索引。
- 驾驶舱重新计算 UMAP、DPT、PAGA 与速度场。标准造血亚群可自动映射到四类谱系，也可通过 `obs["lineage_fate"]` 提供标准谱系标签。
- 基因覆盖模型的全部训练特征时，驾驶舱使用在合成细胞上训练的检查点预测命运和拟时间。含已标注干祖细胞的兼容数据还可运行虚拟扰动。

### 在独立测试集上查看虚拟敲除

1. **定位分叉。** 选择 **Cross-Batch Test**，以 **DPT** 着色。收窄顶部时间窗，观察高亮细胞如何沿 PAGA 骨架分布。窗口作用于散点高亮，背景细胞保留作空间参照。
2. **比较表达程序。** 在 **Branch-specific transcription** 中同时选择 GATA1、SPI1 和 CD34，比较它们在三条分支上的表达趋势。每条曲线都纳入共同的干祖细胞，阴影表示拟合均值的逐点 95% 置信区间。
3. **读取配对变化。** 保持速度场开启，把 **Target gene** 设为 **GATA1**，由 **Wildtype** 切到 **Knockout**。模型将 GATA1 的归一化输入表达乘以零，重新预测潜在状态与拟时间，并在原 UMAP 坐标上绘制速度场。珊瑚粉箭头标出相对配对对照变化最大的活跃网格区域。右侧条形图以百分点显示整个干祖细胞群的平均命运概率变化。

这里的速度表示模型根据邻域与拟时间梯度推断的发育方向。门控权重用于查看模型关注的基因，条形图用于读取改变单个输入后的模型响应。

## 独立合成批次上的表现

模型在 Batch_1 拟合，在测序深度降低、额外零值和基因偏移并存的 Batch_2 上直接评估。DeepFateNet 将多分类 Brier 分数从 **0.1534** 降至 **0.1040**，预测拟时间与参考 DPT 的平均绝对误差从 **0.0489** 降至 **0.0429**。

| 测试集模型 | 拟时间 Spearman ρ ↑ | 拟时间 MAE ↓ | 命运 Macro-F1 ↑ | AUROC ↑ | Brier ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge + 随机森林 | 0.9701 | 0.0489 | 0.9325 | 0.9932 | 0.1534 |
| DeepFateNet | 0.9662 | 0.0429 | 0.9356 | 0.9952 | 0.1040 |

在独立的批次对齐评估中，按批次逐基因进行 Z-score 校正后，局部混匀指标 iLISI 从 **1.0713** 升至 **1.6780**。下图按相同的八个亚群排列校正前后的 PAGA 边权，最右侧给出逐边差值；两张图的边权余弦相似度为 **0.9970**。

![两个合成批次校正前后的造血亚群 PAGA 连接权重及逐边差值](docs/figures/topology.png)

训练与测试的完整指标、分叉前后分层的早期命运评估和计算口径见[科学评估报告](EVALUATION_REPORT.md)。

## 复现与开发入口

完成本地训练后，运行评估命令可重新生成报告和三张高清图。测试覆盖合成三叉分支、DPT 范围、速度网格、敲除前后的概率归一化及指标定义。

```sh
python -m src.scientific_eval
python -m pytest -q tests/test_dynamics.py
```

| 入口 | 用途 |
| --- | --- |
| [数据管线](src/data_pipeline.py) | 生成两个合成批次；另可用 `--mode real` 下载 Paul15 并将匹配的造血亚群保存为 `data/raw/paul15.h5ad` |
| [轨迹分析](src/trajectory_analysis.py) | 保留关键标记基因，计算 UMAP、PAGA、DPT 与 25 × 25 发育速度场 |
| [DeepFateNet 与扰动推理](src/models/deep_dynamics.py) | 用样本自适应基因门控和残差编码器学习 64 维发育状态，输出拟时间、四类命运概率与分化潜能熵 |
| [配置](config/config.yaml) | 调整随机种子、近邻数、网格分辨率与训练超参数 |
| [API](app/server.py) · [驾驶舱](app/ui.py) | 访问 `train` 或 `test` 的轨迹概览、分支基因趋势与单基因扰动结果 |
