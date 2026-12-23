# 中药处方 Top-5 推荐

WEB 搜索与推荐系统导论 2026 大作业。根据一条处方记录的症状，从 805 味候选中药中推荐 5 味，评价指标为宏平均 F1@5。

| 方法 | 平台 F1@5 |
|---|---|
| 平台基线（ID + BGE 双塔） | 0.1743 |
| 多路召回 + LightGBM 精排 | 0.1844 |
| 加入神经推荐模型，与精排结果线性融合 | 0.188756 |
| **再加入神经网络特征（本仓库，最终提交）** | **0.188762** |

`submission/submission.csv` 是提交到平台的文件。

## 1. 环境

```bash
conda create -n dl312 python=3.12.2 pip -y
conda activate dl312
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124   # GPU 版 PyTorch
pip install -r requirements.txt
```

神经推荐模型在 GPU 上训练（作者环境：PyTorch 2.5.1 + CUDA 12.4，RTX 4060 Laptop），全流程约 6 分钟。
没有 GPU 也能运行（自动改用 CPU，较慢），但浮点运算顺序不同，结果可能与提交文件有个别差异。

## 2. 数据

数据由课程提供，不包含在本仓库中。默认目录结构如下（见 `common.py` 中的 `DEFAULT_RELEASE`）：

```
02 大作业/
├─ 01 基础资料/2026Project/Herb_Recommandation_2026/Herb_Recommendation_2026/
│   ├─ data/          # 5 个 CSV
│   ├─ features/      # symptom_bge.npz, herb_bge.npz
│   └─ SHA256SUMS.txt
└─ herb_rec/          # 本仓库
```

程序启动时按官方 `SHA256SUMS.txt` 校验 `data/` 和 `features/`，数据只读，所有处理都在内存中完成。

## 3. 运行

```bash
python predict.py --output-dir result
```

生成 `result/submission.csv`。在上述环境下，与 `submission/submission.csv` 逐字节一致。

## 4. 方法

![整体框架](figures/framework.png)

1. **多路召回**（`stat_model.py`）
   - 相似病例投票（沿用 UserCF 的思路）：症状向量按 IDF 加权后计算余弦相似度，以其 ρ 次幂为权重对历史处方投票（召回用 ρ = 32，精排特征另用 ρ = 8、2）；
   - 条件概率：症状→药物的贝叶斯平滑条件概率 P(h|s)；
   - 全局热度 P(h)；
   - 训练标签按 2/(5+|G|) 加权（G 为真实处方），使投票分数对应期望 F1@5；
   - 三路打分加权求和，取前 40 味作为候选。
2. **神经推荐模型**（`neural.py`）：症状和药物的初始向量为 ID 嵌入 + BGE 名称向量投影，采用 Listwise softmax 损失、dropout 0.5、权重衰减 1e-4。
   - 图神经网络：症状-药物二部图上做 2 层 LightGCN 传播，症状集合用注意力池化 + 均值池化归纳，训练 25 轮；
   - 双塔模型：症状向量取均值后经残差 MLP，与药物向量做内积，训练 12 轮；
   - 两类网络各训练 3 个随机种子，6 个网络的概率取平均，记为 q。
3. **精排**（`rerank.py`）：对 40 味候选计算特征。14 个统计特征包括三种投票分、条件概率（加权平均与最大值）、热度、相同症状组合的记录数、症状个数、药-药共现一致性、症状与药名的 BGE 语义相似度等；另加 3 个神经网络特征：q、q 的名次、q 与本行最大值之比。训练数据的特征用 5 折 out-of-fold 计算（每折的召回模型和神经推荐模型都只用其余 4 折训练），避免记录"给自己投票"。LightGBM 二分类，样本权重 2/(5+|G|)，300 棵树、31 片叶子，3 个随机种子取平均，得到概率 p。
4. **线性融合**（`predict.py`）：p 按行归一化后加上 α·q（α = 1），取前 5 味。

## 5. 文件

| 文件 | 作用 |
|---|---|
| `predict.py` | 生成提交文件 |
| `stat_model.py` | 多路召回的三路打分 |
| `rerank.py` | 召回候选、特征、out-of-fold、LightGBM 精排 |
| `neural.py` | 神经推荐模型：图神经网络与双塔模型 |
| `common.py` | 数据校验、矩阵构造 |
| `data.py` `metrics.py` | 课程提供的数据读写与评价指标（未修改） |
| `submission/submission.csv` | 平台提交文件 |
| `figures/framework.png` | 整体框架图 |
