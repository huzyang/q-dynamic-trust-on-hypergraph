"""第 3.3 节。用小图穷举、逐组计数和二项分布分别计算单轮期望收益。

输入概率按 B 在前、C 在后排列，分别表示投资和守信概率。
使用 Fraction 保留精确值。只有与第二章浮点模拟器比较时才转为浮点数。
"""
from collections import defaultdict
from fractions import Fraction as F
from math import comb, prod

import numpy as np

from experiments.configurations.check_rewards import configuration, profiles, reward
from experiments.preliminaries.check_hypergraph import example
from src.shared_learning import SharedLearning

HALF = F(1, 2)
W, LAMBDA = F(3, 2), F(3, 5)
UNIFORM = (HALF,) * 5
MIXED = (F(1, 5), F(4, 5), F(4, 5), HALF, HALF)


def joint_law(graph, i, probabilities):
    """式 (3.15)。遍历整图动作，每个人只抽一次。对焦点和非邻居求和后其权重为 1。"""
    if len(probabilities) != graph.n or any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError('每人应有一个介于 0 和 1 之间的概率')
    law = defaultdict(F)
    for row in profiles(graph):
        mass = prod(p if picked else 1-p for picked, p in zip(row, probabilities))
        if mass:
            law[configuration(graph, i, row)] += mass
    return dict(law)


def count_law(probabilities):
    """式 (3.16)–(3.17)。增加一人后，原有的每份概率分给人数不变和增加一人两种结果。"""
    weights = [F(1)]
    for p in probabilities:
        updated = [F(0)] * (len(weights) + 1)
        for n, mass in enumerate(weights):
            updated[n] += mass * (1-p)
            updated[n+1] += mass * p
        weights = updated
    return weights


def pair_law(by_n, by_h):
    """仅在同一条超边内，按两类互不相交的人群相乘。"""
    return {(n, h): pn*ph for n, pn in enumerate(by_n)
            for h, ph in enumerate(by_h) if pn*ph}


def group_laws(graph, i, probabilities):
    """逐组求边缘分布，不使用整图枚举结果，也不跨组相乘。"""
    result = []
    for edge in graph.edges:
        if i in edge:
            by_n = count_law(probabilities[j] for j in edge[:graph.gi] if j != i)
            by_h = count_law(probabilities[j] for j in edge[graph.gi:] if j != i)
            result.append(pair_law(by_n, by_h))
    return result


def mean_field_law(graph, i, x, y):
    """式 (3.26)。从角色人数中仅扣除焦点本人。人数为零时返回零点处的单位质量。"""
    def binomial(m, p):
        return [comb(m, n) * p**n * (1-p)**(m-n) for n in range(m+1)]

    return pair_law(binomial(graph.gi - int(i < graph.ni), x),
                    binomial(graph.gt - int(i >= graph.ni), y))


def full_mean(law, action, g_c, w=W, lam=LAMBDA):
    """式 (3.20)。先对整份构型结算，再平均。"""
    return sum(p * reward(o, action, g_c, w, lam) for o, p in law.items())


def group_mean(laws, action, g_c, w=W, lam=LAMBDA):
    """式 (3.21)。先以单组构型结算，再按超度平均。传入一个平均场分布也可算式 (3.28)。"""
    total = sum(p * reward((pair,), action, g_c, w, lam)
                for law in laws for pair, p in law.items())
    return total / len(laws)


def conditional_simulator(graph, probabilities, w=W, lam=LAMBDA):
    """独立核对式 (3.19)。用实际动作筛选联合样本，除以所选动作的概率。"""
    joint = profiles(graph)
    mass = np.array([float(prod(p if bit else 1-p for bit, p in zip(row, probabilities)))
                     for row in joint])
    sim = SharedLearning(w=float(w), r=float(lam), eta=.1, tau=1.).simulator(graph)
    realized = sim.reward(joint)
    means = {}
    for i in range(graph.n):
        for action in ('IN' if i < graph.ni else 'TU'):
            chosen = joint[:, i] == (action in 'IT')
            weights = mass[chosen]
            if weights.sum() > 0:
                means[i, action] = np.average(realized[chosen, i], weights=weights)
    return means


def verify(graph, probabilities, w=W, lam=LAMBDA):
    """核对各组边缘分布、两种精确期望和第二章逐组结算。"""
    direct = conditional_simulator(graph, probabilities, w, lam)
    errors = []
    for i in range(graph.n):
        joint = joint_law(graph, i, probabilities)
        groups = group_laws(graph, i, probabilities)
        if sum(joint.values()) != 1:
            raise ArithmeticError('联合概率未归一化')
        for s, law in enumerate(groups):
            marginal = defaultdict(F)
            for omega, mass in joint.items():
                marginal[omega[s]] += mass
            if marginal != law:
                raise ArithmeticError('单组概率与联合分布的边缘不符')
        for a in ('IN' if i < graph.ni else 'TU'):
            value = full_mean(joint, a, graph.gt, w, lam)
            if value != group_mean(groups, a, graph.gt, w, lam):
                raise ArithmeticError('两条精确期望计算路径不符')
            if (i, a) in direct:
                errors.append(abs(float(value) - direct[i, a]))
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-12)
    return len(errors), max(errors)


def main():
    g = example()
    law = joint_law(g, 0, UNIFORM)
    groups = group_laws(g, 0, UNIFORM)
    target = ((1, 1), (0, 1))
    print('图 3-3 目标构型', target, '准确概率', law[target],
          '误作独立时', groups[0][target[0]] * groups[1][target[1]])
    for h in range(3):
        print('第一组守信人数', h, '两组联合概率',
              [str(sum(p for o, p in law.items() if (o[0][1], o[1][1]) == (h, k)))
               for k in range(3)])
    checks, worst = 0, 0.
    for name, probs in [('等概率', UNIFORM), ('异质概率', MIXED)]:
        x, y = sum(probs[:g.ni])/g.ni, sum(probs[g.ni:])/g.nt
        print(name, '有限均值', x, y)
        for i, role, actions in [(0, 'B1', 'IN'), (3, 'C1', 'TU')]:
            for a in actions:
                exact = group_mean(group_laws(g, i, probs), a, g.gt)
                proxy = group_mean([mean_field_law(g, i, x, y)], a, g.gt)
                print(f'{role} {a}  精确 {float(exact):.5f}  均值代入 {float(proxy):.5f}'
                      f'  绝对误差 {float(abs(exact-proxy)):.5f}')
        for w in (HALF, F(1), W):
            n, err = verify(g, probs, w)
            checks += n
            worst = max(worst, err)
    print(f'条件期望对照 {checks} 次，模拟器最大绝对误差 {worst:.4g}')


if __name__ == '__main__':
    main()
