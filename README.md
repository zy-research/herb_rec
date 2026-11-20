# 中药处方 Top-5 推荐

WEB 搜索与推荐系统导论 2026 大作业。根据一条处方记录的症状，从 805 味候选中药中推荐 5 味，评价指标为宏平均 F1@5。

| 方法 | 平台 F1@5 |
|---|---|
| 官方基线（ID + BGE 双塔） | 0.1743 |
| **本方法（统计召回 + LightGBM 重排）** | **0.1844** |

`submission/submission.csv` 是提交到平台的文件。

## 1. 环境

```bash
conda create -n dl312 python=3.12.2 pip -y
conda activate dl312
pip install -r requirements.txt
```

只需 CPU，约 3 分钟运行完毕。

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

生成 `result/submission.csv`。在 `requirements.txt` 所列版本下，与 `submission/submission.csv` 完全一致。

## 4. 方法

1. **统计模型**（`stat_model.py`）
   - 相似病例投票：症状向量按 IDF 加权，计算余弦相似度，相似度取 p 次方后对历史处方加权投票；
   - 条件概率：症状→药物的贝叶斯平滑条件概率 P(h|s)；
   - 全局热度 P(h)。
   - 训练标签按 2/(5+|G|) 加权（G 为真实处方），使投票分数对应期望 F1@5。
2. **召回**（`rerank.py`）：统计模型总分前 40 味作为候选。
3. **特征**：p=32/8/2 的投票分、条件概率（加权平均与最大值）、热度、相同症状组合的记录数、症状个数、药-药共现一致性、症状与药名的 BGE 语义相似度等 14 个。训练数据的特征用 5 折 out-of-fold 计算，避免记录"给自己投票"。
4. **排序**：LightGBM 二分类，样本权重 2/(5+|G|)，300 棵树、31 片叶子，3 个随机种子取平均，取每条记录预测值最高的 5 味。

## 5. 文件

| 文件 | 作用 |
|---|---|
| `predict.py` | 生成提交文件 |
| `stat_model.py` | 统计模型 |
| `rerank.py` | 召回、特征、out-of-fold、LightGBM |
| `common.py` | 数据校验、矩阵构造 |
| `data.py` `metrics.py` | 课程提供的数据读写与评价指标（未修改） |
| `submission/submission.csv` | 平台提交文件 |
