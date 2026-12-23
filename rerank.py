"""召回候选、构造特征与精排（Learning to Rank）。

流程（召回—排序两阶段）：
  1. 召回：三路打分加权求和，每条记录取前 C 味药作为候选（C=40 时覆盖约 68% 的真实用药）。
  2. 特征：对每个 (记录, 候选药) 计算 14 个统计特征——不同 ρ 的相似病例投票、条件概率、热度、
     同症状组合的训练记录数、药与药之间的共现一致性、名称语义相似度等；
     若给出神经推荐模型的概率，再加 3 个神经网络特征（概率、名次、与本行最大值之比）。
  3. 排序：LightGBM 学习"哪种特征组合下这味药更可能在真实处方里"。

为避免"自己预测自己"，训练排序模型用的特征随机分成 5 折，
每折的特征（包括神经推荐模型的概率）只用其余 4 折训练的模型来算（out-of-fold）。
"""
from collections import Counter

import numpy as np

from stat_model import StatRecommender

C = 40
FEATURES = ['knn32', 'knn8', 'knn2', 'cond', 'pop', 'base', 'base_rank', 'grp_log', 'n_sym',
            'cooc', 'bge_sim', 'knn32_raw', 'cond_max', 'herb_logcnt']
NN_FEATURES = ['nn', 'nn_rank', 'nn_ratio']


def neural_columns(nn, cand):
    """3 个神经网络特征：神经推荐模型的概率、行内名次（0~1，越大越靠前）、与本行最大概率之比。"""
    rows = np.arange(len(nn))[:, None]
    r = np.argsort(np.argsort(-nn, axis=1, kind='stable'), axis=1, kind='stable')
    rank01 = (1 - r / nn.shape[1]).astype(np.float32)
    return [nn[rows, cand], rank01[rows, cand], (nn / nn.max(1, keepdims=True))[rows, cand]]


class FeatureBuilder:
    def __init__(self, ds, f1_weight=True):
        self.ds = ds
        self.f1_weight = f1_weight
        # 名称语义向量（只读），先单位化
        self.s_bge = ds.symptom_names / np.linalg.norm(ds.symptom_names, axis=1, keepdims=True)
        self.h_bge = ds.herb_names / np.linalg.norm(ds.herb_names, axis=1, keepdims=True)

    def fit(self, ids):
        ds = self.ds
        x, y = ds.symptom_matrix(ids), ds.herb_matrix(ids)
        kw = dict(smooth=1, f1_weight=self.f1_weight)
        self.m32 = StatRecommender(power=32, **kw).fit(x, y)
        self.m8 = StatRecommender(power=8, **kw).fit(x, y)
        self.m2 = StatRecommender(power=2, **kw).fit(x, y)
        self.m32raw = StatRecommender(power=32, smooth=1, f1_weight=False).fit(x, y)
        self.groups = Counter(tuple(sorted(ds.features[u])) for u in ids)
        cnt = y.sum(0)
        self.herb_logcnt = np.log1p(cnt).astype(np.float32)
        co = y.T @ y                                            # 药-药共现
        self.hh = (co / np.maximum(cnt[:, None], 1)).astype(np.float32)   # P(列药 | 行药)
        np.fill_diagonal(self.hh, 0)
        return self

    def transform(self, ids, nn=None):
        """返回候选 [N, C] 和特征 [N, C, D]；nn 为神经推荐模型的概率 [N, H]（可选）。"""
        ds = self.ds
        x = ds.symptom_matrix(ids)
        k32, cond, pop = self.m32.parts(x)
        k8 = self.m8.knn_scores(x)
        k2 = self.m2.knn_scores(x)
        k32raw = self.m32raw.knn_scores(x)
        base = k32 + 2 * cond + 0.01 * pop                     # 三路打分加权求和，用来召回
        rows = np.arange(len(ids))[:, None]
        cand = np.argsort(-base, axis=1, kind='stable')[:, :C]
        # 共现一致性：其他高分候选药"带出"这味药的概率之和
        top = np.zeros_like(base)
        top[rows, cand[:, :10]] = base[rows, cand[:, :10]]
        cooc = (top @ self.hh) / np.maximum(top.sum(1, keepdims=True), 1e-12)
        # 名称语义：病人症状平均语义向量 与 药名语义向量 的余弦
        q = x @ self.s_bge
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        bge = q @ self.h_bge.T
        cond_max = np.zeros_like(base)
        for r, u in enumerate(ids):
            cond_max[r] = self.m32.cond[ds.features[u]].max(0) if ds.features[u] else 0
        grp = np.array([np.log1p(self.groups[tuple(sorted(ds.features[u]))]) for u in ids], np.float32)
        nsym = x.sum(1)

        def g(m):
            return m[rows, cand]

        cols = [
            g(k32), g(k8), g(k2), g(cond), g(np.asarray(pop)), g(base),
            np.broadcast_to(np.arange(C, dtype=np.float32), cand.shape),
            np.broadcast_to(grp[:, None], cand.shape), np.broadcast_to(nsym[:, None], cand.shape),
            g(cooc), g(bge), g(k32raw), g(cond_max), self.herb_logcnt[cand],
        ]
        if nn is not None:
            cols += neural_columns(nn, cand)
        feats = np.stack(cols, axis=-1).astype(np.float32)
        return cand, feats


def oof_features(ds, ids, folds=5, f1_weight=True, seed=2026, neural=None):
    """out-of-fold 特征：记录随机分成 folds 折，每一折的特征只用其余折拟合的模型计算。

    neural(rest, part)：用 rest 训练神经推荐模型、返回 part 的概率；为 None 时只用统计特征。
    """
    ids = sorted(ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    bounds = np.linspace(0, len(ids), folds + 1).astype(int)
    cands, feats, labels, weights, qids = [], [], [], [], []
    for i in range(folds):
        inside = np.zeros(len(ids), bool)
        inside[order[bounds[i]:bounds[i + 1]]] = True
        part = [u for u, m in zip(ids, inside) if m]
        rest = [u for u, m in zip(ids, inside) if not m]
        nn = neural(rest, part) if neural is not None else None
        cand, f = FeatureBuilder(ds, f1_weight).fit(rest).transform(part, nn)
        cands.append(cand)
        feats.append(f)
        labels.append(np.array([[h in ds.labels[u] for h in row] for u, row in zip(part, cand)], np.float32))
        weights.append(np.array([2.0 / (5 + len(ds.labels[u])) for u in part], np.float32))
        qids.extend(part)
    return np.concatenate(cands), np.concatenate(feats), np.concatenate(labels), np.concatenate(weights), qids


def train_ranker(feats, labels, weights, seed=2026, rounds=300):
    """LightGBM 二分类：标签为"候选药是否在真实处方中"。"""
    import lightgbm as lgb
    n, c, d = feats.shape
    X = feats.reshape(-1, d)
    yv = labels.reshape(-1)
    params = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  seed=seed, verbose=-1, num_threads=8, deterministic=True, force_row_wise=True)
    # 样本权重 2/(5+|G|)：最大化"期望 F1"而不是"期望命中数"
    names = FEATURES + NN_FEATURES if d > len(FEATURES) else FEATURES
    ds_ = lgb.Dataset(X, yv, weight=np.repeat(weights, c), feature_name=names)
    return lgb.train(params, ds_, num_boost_round=rounds)
