"""生成提交文件：多路召回 + LightGBM 精排（统计特征 + 神经网络特征），再与神经推荐模型的概率线性融合。

  python predict.py --output-dir result

1) 神经推荐模型：{图神经网络, 双塔模型} × 3 个随机种子，softmax 概率取平均，记为 q；
2) 召回与精排：多路召回取前 40 味候选，计算 14 个统计特征 + 3 个神经网络特征
   （训练集上召回模型和神经推荐模型都按 5 折 out-of-fold 计算），
   LightGBM 二分类 × 3 个随机种子取平均，得到候选药的命中概率 p（每行归一化）；
3) 线性融合：score = p + α·q（α = 1），每条记录取前 5 味。
"""
import argparse
from pathlib import Path

import numpy as np

from common import Dataset
from data import write_submission
from neural import nn_ensemble
from rerank import FeatureBuilder, oof_features, train_ranker

ALPHA = 1.0

p = argparse.ArgumentParser()
p.add_argument('--output-dir', type=Path, required=True)
args = p.parse_args()
if args.output_dir.exists() and any(args.output_dir.iterdir()):
    raise FileExistsError('结果目录非空，请换一个 --output-dir')
args.output_dir.mkdir(parents=True, exist_ok=True)

ds = Dataset()
# 1) 训练集特征（out-of-fold）与测试集上神经推荐模型的概率 q
_, f_tr, y_tr, w_tr, _ = oof_features(ds, ds.train_ids, neural=lambda rest, part: nn_ensemble(ds, rest, part))
q = nn_ensemble(ds, ds.train_ids, ds.test_ids)
# 2) 召回 + LightGBM 精排
cand, f_te = FeatureBuilder(ds).fit(ds.train_ids).transform(ds.test_ids, q)
n, c, d = f_te.shape
prob = sum(train_ranker(f_tr, y_tr, w_tr, seed=s).predict(f_te.reshape(-1, d)).reshape(n, c)
           for s in (1, 2, 3)) / 3
p_rank = np.zeros((n, ds.n_herbs))
np.put_along_axis(p_rank, cand, prob, axis=1)
# 3) 线性融合
top = np.argsort(-(p_rank / p_rank.sum(1, keepdims=True) + ALPHA * q), axis=1, kind='stable')[:, :5]
preds = {u: row.tolist() for u, row in zip(ds.test_ids, top)}
write_submission(args.output_dir / 'submission.csv', preds)
print('完成：', args.output_dir / 'submission.csv', len(preds), '条')
