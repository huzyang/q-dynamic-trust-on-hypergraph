"""第 3.5 节。枚举小图的联合动作，验证条件增量、方差与连续轮次速度。"""
from itertools import product
from math import exp

import numpy as np

from experiments.configurations.check_rewards import profiles, contrast_graph
from experiments.preliminaries.check_hypergraph import example
from src.individual_dynamics import fixed_round_drift, mean_field_round_drift
from src.shared_learning import SharedLearning
from src.trust import policy


def enumerate_step(q, g, model):
    """复用实际模拟器。指定抽样数实现每个正概率动作，按该动作的真实概率加权。"""
    game = model.game()
    sim = model.simulator(g)
    p = policy(q, g.ni, game)
    rows = profiles(g)
    mass = np.prod(np.where(rows, p, 1-p), axis=1)
    keep = mass > 0
    rows, mass = rows[keep], mass[keep]
    np.testing.assert_allclose(mass.sum(), 1, atol=1e-13, rtol=0)
    draws = np.where(rows, p/2, p+(1-p)/2)
    initial = np.broadcast_to(q, (len(rows), *q.shape))
    after = sim.step(initial, draws)
    delta = after-initial
    mean = np.einsum('r,rij->ij', mass, delta)
    variance = np.einsum('r,rij->ij', mass, (delta-mean)**2)
    rewards = sim.reward(rows)
    variance_formula = np.zeros_like(mean)
    for i, first in enumerate(p):
        for k, prob in enumerate((first, 1-first)):
            mask = rows[:, i] == (k == 0)
            if prob == 0:
                continue
            weights = mass[mask]/prob
            values = rewards[mask, i]
            mu = weights @ values
            v = weights @ ((values-mu)**2)
            variance_formula[i, k] = model.eta**2*prob*(v+(1-prob)*(mu-q[i, k])**2)
    return mean, variance, variance_formula, mass @ policy(after, g.ni, game)


def tau_zero(eta, t):
    """五人图零初值，τ=0。C1 守信估值的离散期望与轮次 ODE 解析解。"""
    return .3375*(1-(1-eta/2)**t), .3375*(1-exp(-eta*t/2))


def verify():
    count = 0
    worst = np.zeros(2)
    for g, eta, tau, w in product((example(), contrast_graph()), (.01, .1, 1.),
                                   (0., 1., 3.), (.5, 1., 1.5)):
        model = SharedLearning(eta=eta, tau=tau, w=w, r=.6)
        for q in (np.zeros((g.n, 2)), np.linspace(-.7, .9, 2*g.n).reshape(g.n, 2)):
            mean, var, var_formula, _ = enumerate_step(q, g, model)
            exact = fixed_round_drift(q, g, model)
            worst = np.maximum(worst, [abs(mean-exact).max(), abs(var-var_formula).max()])
            if tau == 0 or not q.any():
                mf = mean_field_round_drift(q, g, model, x=.5, y=.5)
                np.testing.assert_allclose(mf, exact, atol=1e-12, rtol=0)
            count += q.size
    np.testing.assert_allclose(worst, 0, atol=1e-12, rtol=0)
    return count, worst


if __name__ == '__main__':
    graph = example()
    initial = np.zeros((graph.n, 2))
    params = SharedLearning(eta=.1, tau=1., w=1.5, r=.6)
    delta, var, _, prob = enumerate_step(initial, graph, params)
    print('五人图初始漂移、条件方差、E[p]、p(E[Q])')
    for i, name in [(0, 'B1'), (3, 'C1')]:
        print(name, delta[i], var[i], prob[i], policy(initial+delta, graph.ni, params.game())[i])
    for eta, t in [(.1, 10), (.05, 20), (.01, 100)]:
        disc, ode = tau_zero(eta, t)
        print(f'τ=0  η={eta}  t={t}  离散期望={disc:.9f}  ODE={ode:.9f}  差={disc-ode:.9f}')
    n, err = verify()
    print(f'均值、方差各核对 {n} 个坐标，最大绝对误差 {err[0]:.5g}、{err[1]:.5g}')
