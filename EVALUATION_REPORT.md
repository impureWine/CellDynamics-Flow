# CellDynamics Flow · 跨批次科学评估

两个独立合成批次各含 1800 个细胞。模型仅在 Batch_1 拟合，直接回读 Step 3 的冻结预测；Batch_2 含深度衰减、额外零值和基因偏移。

## 拟时间与命运预测

| Split | Model | Spearman | Kendall | RMSE | MAE | Macro_F1 | AUROC | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train | Baseline | 0.9952 | 0.9410 | 0.0219 | 0.0172 | 1.0000 | 1.0000 | 0.0182 |
| Train | DeepFateNet | 0.9889 | 0.9064 | 0.0438 | 0.0338 | 0.9961 | 1.0000 | 0.0065 |
| Test | Baseline | 0.9701 | 0.8536 | 0.0604 | 0.0489 | 0.9325 | 0.9932 | 0.1534 |
| Test | DeepFateNet | 0.9662 | 0.8364 | 0.0556 | 0.0429 | 0.9356 | 0.9952 | 0.1040 |

时间参考为各批次独立计算的 DPT。四类命运包含干祖状态。AUROC 取单类对其余类的宏平均；Brier 对四类平方概率误差求和后对细胞平均，越低越好。

![伪时间比较](docs/figures/pseudotime.png)

## 早期终末谱系识别

| Split | Model | Stage | Cells | Early accuracy |
| --- | --- | --- | --- | --- |
| Train | Baseline | Full window | 460 | 0.6478 |
| Train | Baseline | Pre-fork | 247 | 0.3441 |
| Train | Baseline | Post-fork | 213 | 1.0000 |
| Train | DeepFateNet | Full window | 460 | 0.6109 |
| Train | DeepFateNet | Pre-fork | 247 | 0.2996 |
| Train | DeepFateNet | Post-fork | 213 | 0.9718 |
| Test | Baseline | Full window | 431 | 0.4285 |
| Test | Baseline | Pre-fork | 236 | 0.3778 |
| Test | Baseline | Post-fork | 195 | 0.4897 |
| Test | DeepFateNet | Full window | 431 | 0.4292 |
| Test | DeepFateNet | Pre-fork | 236 | 0.3686 |
| Test | DeepFateNet | Post-fork | 195 | 0.5026 |

按合成真实时间取闭区间 [0.15, 0.38]，在 0.28 分层。按 Step 1 的种子与细胞 ID 重放潜在终末谱系，并核对全部采样时间与分叉后标签。两模型仅在三个终末输出中选择预测，相同最高概率按并列数分配正确分。测试窗内 DeepFateNet 相对 Baseline 的准确率差为 +0.08 个百分点。

模拟器在分叉前随机分配未来谱系，三个分支的表达程序此时均为零，预期识别水平为 1/3。分叉后谱系信号逐渐出现。窗口汇总同时包含这两种阶段，单次合成批次的差值不能确立真实细胞的提前预警能力。

![命运与早期窗口比较](docs/figures/fate.png)

## 批次混匀与 PAGA 结构

| Method | Batch_ASW | iLISI |
| --- | --- | --- |
| Uncorrected | 0.8798 | 1.0713 |
| Batch Z-score | 0.9576 | 1.6780 |

在共同基因顺序下合并两批数据，分别使用原始对数标准化表达与批次内逐基因 Z-score，独立计算 30 维 PCA 和 20 近邻 PAGA。Batch ASW 取各细胞类型内 1 − 平均绝对批次轮廓系数，再对类型等权平均（越接近 1 越好）。iLISI 在 90 个非自身近邻上以困惑度 30 拟合局部权重，报告逆 Simpson 指数中位数（两批充分混匀时接近 2）。

固定八类亚群顺序后，校正前后 PAGA 上三角边权余弦为 **0.9970**，完整矩阵 Frobenius 距离为 **0.1368**。热图展示各条边的实际变化。整体相似度衡量两张推断图的一致性，真实造血分支的验证仍需独立谱系示踪。

![PAGA 边权及其变化](docs/figures/topology.png)
