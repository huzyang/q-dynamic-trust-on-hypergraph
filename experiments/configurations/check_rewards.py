"""第 3.1–3.2 节的有限枚举。以有理数计算构型收益，与逐组结算交叉核对。"""
from fractions import Fraction as F
from itertools import product

import numpy as np

from experiments.preliminaries.check_hypergraph import example
from src.shared_learning import SharedLearning
from src.trust import Graph


def contrast_graph():
    """图 3-2。前两组仅共享 B1，第三组补齐角色内超度。"""
    return Graph(ni=3, nt=3, gi=2, edges=[[0, 1, 3], [0, 2, 4], [1, 2, 5]])


def configuration(graph, focal, actions):
    """按全局边号升序取出关联超边。从每组中去掉本人，重复邻居沿用同一动作。"""
    return tuple(
        (sum(int(actions[v]) for v in edge[:graph.gi] if v != focal),
         sum(int(actions[v]) for v in edge[graph.gi:] if v != focal))
        for edge in graph.edges if focal in edge
    )


def reward(omega, action, g_c, w, productivity):
    """式 (3.8)–(3.11)。I、N、T、U 唯一确定本人角色。"""
    if action not in ('I', 'N', 'T', 'U') or not omega:
        raise ValueError('需要有效动作和至少一条关联超边')
    if action == 'N':
        return F(0)
    total = F(0)
    for n, h in omega:
        # n 是其他投资人数，只有焦点本人投资时才加一。
        count = n + int(action == 'I')
        output = sum((w**j for j in range(count)), F(0))
        if action == 'I':
            total += F(h, g_c) * (1 + productivity * output / count) - 1
        else:
            total += (productivity if action == 'T' else 1) * output / g_c
    return total / len(omega)


def profiles(graph):
    """仅适用于小图。True 表示投资或守信，False 表示不投资或失信。"""
    return np.array(list(product([False, True], repeat=graph.n)), dtype=bool)


def compare(graph, w, productivity=F(3, 5)):
    """对每个联合动作、焦点和候选动作，用两条计算路径结算。"""
    joint = profiles(graph)
    model = SharedLearning(w=float(w), r=float(productivity), eta=.1, tau=1.)
    sim = model.simulator(graph)
    max_error, count = 0., 0
    for i in range(graph.n):
        configs = [configuration(graph, i, row) for row in joint]
        for first, action in zip((True, False), 'IN' if i < graph.ni else 'TU'):
            # 从原联合动作提取构型。另一条路径只改本人动作，调用第二章模拟器。
            actual = joint.copy()
            actual[:, i] = first
            direct = sim.reward(actual)[:, i]
            via_counts = np.array([float(reward(o, action, graph.gt, w, productivity))
                                   for o in configs])
            np.testing.assert_allclose(direct, via_counts, rtol=0, atol=1e-12)
            max_error = max(max_error, float(np.max(np.abs(direct-via_counts))))
            count += len(joint)
    return count, max_error


def contrast(w, productivity=F(3, 5)):
    # 两种情形只交换 C1、C2 的动作，C3 始终失信。
    graph = contrast_graph()
    return tuple(reward(configuration(graph, 0, row), 'I', graph.gt, w, productivity)
                 for row in [(1, 1, 0, 1, 0, 0), (1, 1, 0, 0, 1, 0)])


def main():
    graph = example()
    for i, name in [(0, 'B1'), (3, 'C1')]:
        counts = {configuration(graph, i, row) for row in profiles(graph)}
        size = ((graph.gi + int(i >= graph.ni)) *
                (graph.gt + int(i < graph.ni))) ** int(graph.degree[i])
        omega = configuration(graph, i, (1, 1, 0, 1, 0))
        values = {a: str(reward(omega, a, graph.gt, F(3,2), F(3,5)))
                  for a in ('IN' if i < graph.ni else 'TU')}
        print(name, '可实现数 / 逐边取值数', len(counts), '/', size, omega, values)
    checks, errors = 0, []
    for w in (F(1, 2), F(1), F(3, 2)):
        for g in [graph, contrast_graph()]:
            n, err = compare(g, w)
            checks += n
            errors.append(err)
        a, b = contrast(w)
        if a-b != F(3,5)*(w-1)/4:
            raise ArithmeticError('收益差核对失败')
        print(f'w={w}  情形一={a}  情形二={b}  差={a-b}')
    print(f'逐项对照 {checks} 次，最大绝对误差 {max(errors):.4g}')


if __name__ == '__main__':
    main()
