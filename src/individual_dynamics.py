"""第 3.5 节。两个速度场均以一轮为时间单位，学习率和选择概率各乘一次。"""
import numpy as np

from .shared_learning import SharedLearning
from .trust import Graph, policy, targets


def _state(q, graph, model):
    q = np.asarray(q, dtype=float)
    if q.shape != (graph.n, 2) or not np.isfinite(q).all():
        raise ValueError('每位个体应有两个有限的 Q 值')
    first = policy(q, graph.ni, model.game())
    return q, np.column_stack((first, 1-first))


def _counts(probabilities):
    """独立但可不同分布的动作计数，零位邻居时质量全部在零点。"""
    mass = np.ones(1)
    for p in probabilities:
        mass = np.convolve(mass, [1-p, p])
    return mass


def fixed_round_drift(q, graph: Graph, model: SharedLearning):
    """固定图上的单轮条件期望增量，亦为式 (3.85) 的右端。"""
    q, choices = _state(q, graph, model)
    p = choices[:, 0]
    output = np.r_[0., np.cumsum(model.w**np.arange(graph.gi, dtype=float))]
    per_person = output[1:]/np.arange(1, graph.gi+1)
    mu = np.zeros_like(q)
    for edge in graph.edges:
        banks, customers = edge[:graph.gi], edge[graph.gi:]
        # 第 3.3 节引理 2。各组各算一次，保留名单，绝不跨组相乘。
        trust = p[customers].mean()
        for i in banks:
            other = _counts(p[banks[banks != i]])
            mu[i, 0] += trust*(1 + model.r*(other @ per_person)) - 1
        base = (_counts(p[banks]) @ output)/graph.gt
        mu[customers, 0] += model.r*base
        mu[customers, 1] += base
    mu /= graph.degree[:, None]
    return model.eta*choices*(mu-q)


def mean_field_round_drift(q, graph: Graph, model: SharedLearning, *, x, y):
    """给定两个群体概率的个体速度。外部提供 x,y，保留每个人的 Q 值。"""
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError('群体概率必须在 [0,1] 内')
    q, choices = _state(q, graph, model)
    role = (np.arange(graph.n) >= graph.ni).astype(int)
    mu = targets(x, y, graph.gi, graph.gt, model.game())
    return model.eta*choices*(mu[role]-q)
