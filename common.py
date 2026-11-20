"""公共工具：路径、数据完整性校验、矩阵构造、Top-5 选择与本地评测。

原始数据（data/ 与 features/）只读：本项目只在内存中处理，绝不写回。
"""
import hashlib
from pathlib import Path

import numpy as np

from data import load_data, load_name_vectors, split_train
from metrics import f1_at_5

ROOT = Path(__file__).resolve().parent
# 官方发布包目录（含 data/ features/ SHA256SUMS.txt），可用 --release-dir 覆盖
DEFAULT_RELEASE = (ROOT.parent / '01 基础资料' / '2026Project' /
                   'Herb_Recommandation_2026' / 'Herb_Recommendation_2026')
TOP_K = 5


def verify_release(release_dir):
    """按官方 SHA256SUMS.txt 校验数据与名称向量未被改动。"""
    release_dir = Path(release_dir)
    bad = []
    for line in (release_dir / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        if not (name.startswith('data/') or name.startswith('features/')):
            continue
        actual = hashlib.sha256((release_dir / name).read_bytes()).hexdigest()
        if actual != digest:
            bad.append(name)
    if bad:
        raise RuntimeError(f'原始数据校验失败（文件被改动）: {bad}')
    return True


class Dataset:
    """把官方数据整理成稠密矩阵，便于各模型共享。"""

    def __init__(self, release_dir=DEFAULT_RELEASE):
        release_dir = Path(release_dir)
        verify_release(release_dir)
        (self.features, self.labels, self.test,
         self.herbs, self.symptoms) = load_data(release_dir / 'data')
        self.n_herbs, self.n_symptoms = len(self.herbs), len(self.symptoms)
        self.symptom_names = load_name_vectors(release_dir / 'features' / 'symptom_bge.npz',
                                               self.symptoms, 'symptom_ids', 'symptom_names').numpy()
        self.herb_names = load_name_vectors(release_dir / 'features' / 'herb_bge.npz',
                                            self.herbs, 'item_ids', 'herb_names').numpy()
        self.train_ids = sorted(self.labels)
        self.test_ids = sorted(self.test)

    def symptom_matrix(self, user_ids):
        x = np.zeros((len(user_ids), self.n_symptoms), dtype=np.float32)
        for r, u in enumerate(user_ids):
            x[r, self.features[u]] = 1.0
        return x

    def herb_matrix(self, user_ids):
        y = np.zeros((len(user_ids), self.n_herbs), dtype=np.float32)
        for r, u in enumerate(user_ids):
            y[r, sorted(self.labels[u])] = 1.0
        return y

    def split(self, ratio=0.1, seed=2026):
        """返回 (训练ID, 验证ID)，与官方 split_train 一致。"""
        return split_train(self.labels, ratio=ratio, seed=seed)


def top5(scores):
    """按分数降序取 Top-5，同分按药品ID升序（与官方基线一致）。"""
    return np.argsort(-scores, axis=1, kind='stable')[:, :TOP_K]


def evaluate(scores, user_ids, labels):
    preds = {u: row.tolist() for u, row in zip(user_ids, top5(scores))}
    return f1_at_5(preds, {u: labels[u] for u in user_ids})


def minmax_rows(s):
    """逐行归一化到 [0,1]，用于多路分数融合。"""
    lo = s.min(axis=1, keepdims=True)
    hi = s.max(axis=1, keepdims=True)
    return (s - lo) / np.maximum(hi - lo, 1e-12)
