"""神经推荐模型：图神经网络（LightGCN 传播 + 注意力池化）与双塔模型，Listwise softmax 损失。

两种模型的输入都是症状多热向量 [B, S]，输出 805 味药的打分 [B, H]。
症状和药物的初始向量 = ID 嵌入 + BGE 名称向量的线性投影。
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def build_graph(x, y, n_sym, n_herb):
    """由训练记录构造症状-药物二部图的对称归一化邻接矩阵 D^-1/2 A D^-1/2。"""
    co = np.log1p(x.T @ y)                          # [S, H] 共现次数，取对数压缩高频边
    rows, cols = np.nonzero(co)
    vals = co[rows, cols]
    n = n_sym + n_herb
    r = np.concatenate([rows, cols + n_sym])
    c = np.concatenate([cols + n_sym, rows])
    v = np.concatenate([vals, vals]).astype(np.float32)
    deg = np.bincount(r, weights=v, minlength=n)
    d = np.power(np.maximum(deg, 1e-12), -0.5)
    v = (v * d[r] * d[c]).astype(np.float32)
    adj = np.zeros((n, n), dtype=np.float32)       # 节点约 1200 个，稠密矩阵更简单且结果确定
    adj[r, c] = v
    return torch.as_tensor(adj)


class GraphHerbRec(nn.Module):
    """LightGCN 传播得到症状/药物向量；症状集合用注意力池化 + 均值池化归纳。"""

    def __init__(self, sym_names, herb_names, adj, dim=128, layers=2, dropout=0.2):
        super().__init__()
        self.n_sym, self.n_herb = sym_names.shape[0], herb_names.shape[0]
        self.register_buffer('sym_names', torch.as_tensor(sym_names))
        self.register_buffer('herb_names', torch.as_tensor(herb_names))
        self.register_buffer('adj', adj)
        self.layers = layers
        self.sym_id = nn.Embedding(self.n_sym, dim)
        self.herb_id = nn.Embedding(self.n_herb, dim)
        nn.init.normal_(self.sym_id.weight, std=0.05)
        nn.init.normal_(self.herb_id.weight, std=0.05)
        self.sym_proj = nn.Linear(sym_names.shape[1], dim)
        self.herb_proj = nn.Linear(herb_names.shape[1], dim)
        self.att = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))
        self.user_mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * dim, dim), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(dim, dim))
        self.herb_bias = nn.Parameter(torch.zeros(self.n_herb))

    def node_embeddings(self):
        e = torch.cat([self.sym_id.weight + self.sym_proj(self.sym_names),
                       self.herb_id.weight + self.herb_proj(self.herb_names)], dim=0)
        out = [e]
        for _ in range(self.layers):                       # LightGCN：无参线性传播后取均值
            e = self.adj @ e
            out.append(e)
        e = torch.stack(out).mean(0)
        return e[:self.n_sym], e[self.n_sym:]

    def forward(self, x):
        sym_e, herb_e = self.node_embeddings()
        mask = x > 0
        att = self.att(sym_e).squeeze(-1)                    # 每个症状的重要性
        att = att.unsqueeze(0).masked_fill(~mask, -1e9)
        w = torch.softmax(att, dim=1) * mask.any(1, keepdim=True)
        att_pool = w @ sym_e                                 # 注意力池化
        mean_pool = (x @ sym_e) / x.sum(1, keepdim=True).clamp_min(1)
        u = self.user_mlp(torch.cat([att_pool, mean_pool], dim=1)) + mean_pool
        return u @ herb_e.T + self.herb_bias


class MLPRec(nn.Module):
    """双塔模型：症状向量取均值后经残差 MLP，与药物向量做内积。"""

    def __init__(self, sym_names, herb_names, dim=128, dropout=0.2):
        super().__init__()
        self.register_buffer('sym_names', torch.as_tensor(sym_names))
        self.register_buffer('herb_names', torch.as_tensor(herb_names))
        self.sym_id = nn.Embedding(sym_names.shape[0], dim)
        self.herb_id = nn.Embedding(herb_names.shape[0], dim)
        nn.init.normal_(self.sym_id.weight, std=0.05)
        nn.init.normal_(self.herb_id.weight, std=0.05)
        self.sym_proj = nn.Linear(sym_names.shape[1], dim)
        self.herb_proj = nn.Linear(herb_names.shape[1], dim)
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 2 * dim), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.herb_bias = nn.Parameter(torch.zeros(herb_names.shape[0]))

    def forward(self, x):
        s = self.sym_id.weight + self.sym_proj(self.sym_names)
        h = self.herb_id.weight + self.herb_proj(self.herb_names)
        u = (x @ s) / x.sum(1, keepdim=True).clamp_min(1)
        u = u + self.mlp(u)
        return u @ h.T + self.herb_bias


def build_model(name, ds, x, y, dim=128, dropout=0.2):
    if name == 'graph':
        adj = build_graph(x, y, ds.n_symptoms, ds.n_herbs)
        return GraphHerbRec(ds.symptom_names, ds.herb_names, adj, dim, 2, dropout)
    if name == 'mlp':
        return MLPRec(ds.symptom_names, ds.herb_names, dim, dropout)
    raise ValueError(name)


def train_predict(ds, train_ids, query_ids, name, epochs, seed, lr=2e-3, wd=1e-6, dropout=0.2,
                  dim=128, batch=512, device=None):
    """训练一个模型，返回查询记录对 805 味药的 softmax 概率 [N, H]。

    损失：L = -(1/|G|) Σ_{h∈G} log softmax(s)_h（列表式多项式似然）。
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y = ds.symptom_matrix(train_ids), ds.herb_matrix(train_ids)
    model = build_model(name, ds, x, y, dim=dim, dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    xt, yt = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
    for _ in range(epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(x)), device=device)
        for st in range(0, len(perm), batch):
            b = perm[st:st + batch]
            logp = F.log_softmax(model(xt[b]), 1)
            loss = (-(logp * yt[b]).sum(1) / yt[b].sum(1).clamp_min(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    xq = torch.as_tensor(ds.symptom_matrix(query_ids), device=device)
    with torch.inference_mode():
        return torch.cat([torch.softmax(model(xq[i:i + 4096]), 1)
                          for i in range(0, len(xq), 4096)]).cpu().numpy()


NN_CONFIGS = {
    'graph': dict(name='graph', epochs=25, wd=1e-4, dropout=0.5),
    'mlp': dict(name='mlp', epochs=12, wd=1e-4, dropout=0.5),
}


def nn_ensemble(ds, train_ids, query_ids, seeds=(1, 2, 3), configs=('graph', 'mlp')):
    """2 种模型 × 3 个随机种子的 softmax 概率平均。"""
    out = 0
    for c in configs:
        for s in seeds:
            out = out + train_predict(ds, train_ids, query_ids, seed=s, **NN_CONFIGS[c])
    return out / (len(configs) * len(seeds))
