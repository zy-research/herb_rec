"""生成提交文件：统计模型召回 + LightGBM 重排（使用全部训练数据）。

  python predict.py --output-dir result

训练特征：全部训练记录随机分 5 折做 out-of-fold；
测试特征：用全部训练记录拟合的统计模型计算；
排序模型：3 个随机种子训练的 LightGBM 预测值取平均。
"""
import argparse
from pathlib import Path

import numpy as np

from common import Dataset
from data import write_submission
from rerank import FeatureBuilder, oof_features, train_ranker

p = argparse.ArgumentParser()
p.add_argument('--output-dir', type=Path, required=True)
p.add_argument('--rounds', type=int, default=300)
p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
args = p.parse_args()
if args.output_dir.exists() and any(args.output_dir.iterdir()):
    raise FileExistsError('结果目录非空，请换一个 --output-dir')
args.output_dir.mkdir(parents=True, exist_ok=True)

ds = Dataset()
_, f_tr, y_tr, w_tr, _ = oof_features(ds, ds.train_ids)
cand, f_te = FeatureBuilder(ds).fit(ds.train_ids).transform(ds.test_ids)
n, c, d = f_te.shape
prob = np.zeros((n, c))
for seed in args.seeds:
    prob += train_ranker(f_tr, y_tr, w_tr, seed=seed, rounds=args.rounds).predict(f_te.reshape(-1, d)).reshape(n, c)
order = np.argsort(-prob, axis=1, kind='stable')[:, :5]
top = np.take_along_axis(cand, order, axis=1)
preds = {u: row.tolist() for u, row in zip(ds.test_ids, top)}
write_submission(args.output_dir / 'submission.csv', preds)
print('完成：', args.output_dir / 'submission.csv', len(preds), '条')
