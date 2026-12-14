"""生成提交文件：统计召回 + LightGBM 精排，再与神经模型集成的概率融合。

  python predict.py --output-dir result

1) 统计召回 + 精排：统计模型取前 40 味候选，计算 14 个特征（训练集按 5 折 out-of-fold），
   LightGBM 二分类 × 3 个随机种子取平均，得到候选药的命中概率 p（每行归一化）；
2) 神经集成：{图模型, 双塔 MLP} × 3 个随机种子，softmax 概率平均为 q；
3) 融合：score = p + 2q，每条记录取前 5 味。
"""
import argparse
from pathlib import Path

import numpy as np

from common import Dataset
from data import write_submission
from neural import nn_ensemble
from rerank import FeatureBuilder, oof_features, train_ranker

ALPHA = 2.0

p = argparse.ArgumentParser()
p.add_argument('--output-dir', type=Path, required=True)
args = p.parse_args()
if args.output_dir.exists() and any(args.output_dir.iterdir()):
    raise FileExistsError('结果目录非空，请换一个 --output-dir')
args.output_dir.mkdir(parents=True, exist_ok=True)

ds = Dataset()
# 1) 统计召回 + LightGBM 精排
_, f_tr, y_tr, w_tr, _ = oof_features(ds, ds.train_ids)
cand, f_te = FeatureBuilder(ds).fit(ds.train_ids).transform(ds.test_ids)
n, c, d = f_te.shape
prob = np.zeros((n, c))
for seed in (1, 2, 3):
    prob += train_ranker(f_tr, y_tr, w_tr, seed=seed).predict(f_te.reshape(-1, d)).reshape(n, c)
p_rank = np.zeros((n, ds.n_herbs))
np.put_along_axis(p_rank, cand, prob, axis=1)
p_rank /= p_rank.sum(1, keepdims=True)
# 2) 神经模型集成
q = nn_ensemble(ds, ds.train_ids, ds.test_ids)
# 3) 融合
top = np.argsort(-(p_rank + ALPHA * q), axis=1, kind='stable')[:, :5]
preds = {u: row.tolist() for u, row in zip(ds.test_ids, top)}
write_submission(args.output_dir / 'submission.csv', preds)
print('完成：', args.output_dir / 'submission.csv', len(preds), '条')
