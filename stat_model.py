"""多路召回的三路打分（由计数直接得到，没有可学习参数）：相似病例投票 + 症状条件概率 + 全局热度。

对应课程：第3讲 UserCF / 热度推荐（贝叶斯平滑），第2讲 TF-IDF 加权。
  score(u,h) = w_knn * Σ_v sim(u,v)^ρ · y_vh / Σ_v sim(u,v)^ρ      （相似病例投票）
             + w_cond * Σ_s idf_s · P̃(h|s) / Σ_s idf_s           （症状→药物条件概率）
             + w_pop * P(h)                                       （全局热度）
其中 P̃(h|s) = (n_sh + m·P(h)) / (n_s + m) 为贝叶斯平滑。
"""
import numpy as np


class StatRecommender:
    def __init__(self, k=0, power=4.0, smooth=5.0, w_knn=1.0, w_cond=0.3, w_pop=0.02,
                 f1_weight=False, batch=1024):
        self.k, self.power, self.smooth = k, power, smooth
        # f1_weight=True：每条历史处方的标签乘 2/(5+|G_v|)，使投票分数 ≈ 期望 F1 贡献而非期望命中数
        self.f1_weight = f1_weight
        self.w_knn, self.w_cond, self.w_pop = w_knn, w_cond, w_pop
        self.batch = batch

    def fit(self, x, y):
        n = x.shape[0]
        if self.f1_weight:
            y = y * (2.0 / (5.0 + y.sum(axis=1, keepdims=True)))
        n_s = x.sum(axis=0)
        self.idf = (np.log((n + 1) / (n_s + 1)) + 1.0).astype(np.float32)
        self.pop = y.mean(axis=0).astype(np.float32)
        counts = x.T @ y                                   # [S, H] 症状-药物共现
        # 分母加下限：训练中未出现的症状在 smooth=0 时不会产生 0/0
        self.cond = ((counts + self.smooth * self.pop) /
                     np.maximum(n_s[:, None] + self.smooth, 1e-12)).astype(np.float32)
        self.train_vec = self._normalize(x * self.idf)
        self.y = y.astype(np.float32)
        return self

    @staticmethod
    def _normalize(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    def knn_scores(self, xq):
        out = np.zeros((xq.shape[0], self.y.shape[1]), dtype=np.float32)
        q = self._normalize(xq * self.idf)
        for st in range(0, len(q), self.batch):
            sim = q[st:st + self.batch] @ self.train_vec.T          # 余弦相似度
            sim = np.power(np.clip(sim, 0, 1), self.power)
            if self.k and self.k < sim.shape[1]:
                thr = -np.partition(-sim, self.k - 1, axis=1)[:, self.k - 1:self.k]
                sim = np.where(sim >= thr, sim, 0.0)
            denom = np.maximum(sim.sum(axis=1, keepdims=True), 1e-12)
            out[st:st + self.batch] = (sim @ self.y) / denom
        return out

    def cond_scores(self, xq):
        w = xq * self.idf
        return (w @ self.cond) / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    def parts(self, xq):
        """分别返回三路分数，方便调权重时只算一次。"""
        return self.knn_scores(xq), self.cond_scores(xq), np.broadcast_to(self.pop, (xq.shape[0], len(self.pop)))

    def combine(self, parts, w_knn=None, w_cond=None, w_pop=None):
        knn, cond, pop = parts
        w_knn = self.w_knn if w_knn is None else w_knn
        w_cond = self.w_cond if w_cond is None else w_cond
        w_pop = self.w_pop if w_pop is None else w_pop
        return w_knn * knn + w_cond * cond + w_pop * pop

    def score(self, xq):
        return self.combine(self.parts(xq))
