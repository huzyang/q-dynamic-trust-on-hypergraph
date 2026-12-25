"""用手算、直接指数比及五人全部联合动作检查第 2.4 节。"""
from itertools import product
import unittest

import numpy as np

from experiments.preliminaries.check_hypergraph import example
from experiments.preliminaries.check_learning import one_round
from src.shared_learning import SharedLearning
from src.trust import policy


class LearningRoundTests(unittest.TestCase):
    def test_five_agent_example(self):
        _, before, first, rewards, q, after = one_round()
        np.testing.assert_allclose(before, .5)
        np.testing.assert_array_equal(first, [True, True, False, True, False])
        np.testing.assert_allclose(rewards, [-.1625, -.1625, 0., .45, .75])
        expected = np.array([[-.01625, 0], [-.01625, 0], [0, 0], [.045, 0], [0, .075]])
        np.testing.assert_allclose(q, expected)
        weights = np.exp(expected)
        np.testing.assert_allclose(after, weights[:, 0] / weights.sum(axis=1))

    def test_all_joint_actions(self):
        # 用非零初值避免未选动作被意外清零也能通过检查。
        graph = example()
        actions = np.array(list(product([False, True], repeat=5)))
        q = np.broadcast_to([[.3,-.1], [-.2,.1], [.1,.4], [.5,.2], [-.3,.2]], (32,5,2)).copy()
        for eta, tau in ((.1,1.), (1.,0.), (.4,2.)):
            sim = SharedLearning(w=1.5, r=.6, eta=eta, tau=tau).simulator(graph)
            # 直接用两项指数的比值构造抽样数，强制实现各行的指定动作。
            weights = np.exp(tau*q)
            p = weights[:,:,0] / weights.sum(axis=2)
            draws = np.where(actions, p/2, (1+p)/2)
            expected = q.copy()
            rewards = sim.reward(actions)
            for row, profile in enumerate(actions):
                for i, first in enumerate(profile):
                    a = 0 if first else 1
                    expected[row,i,a] = (1-eta)*q[row,i,a] + eta*rewards[row,i]
            np.testing.assert_allclose(sim.step(q, draws), expected, atol=1e-14)

    def test_positive_reward_can_lower_trustworthiness(self):
        # C1 守信获得 0.45，但原先的守信估值为 0.60，更新后选择守信的概率下降。
        graph = example()
        sim = SharedLearning(w=1.5, r=.6, eta=.1, tau=1.).simulator(graph)
        q = np.zeros((1,5,2))
        q[0,3,0] = .60
        updated = sim.step(q, np.array([[.1, .2, .8, .3, .9]]))
        self.assertAlmostEqual(updated[0,3,0], .585)
        self.assertLess(policy(updated,3,sim.game)[0,3], policy(q,3,sim.game)[0,3])

    def test_frequency_from_groups(self):
        # 固定角色构成且角色内正则，逐人计数与统计全部参组席位得到相同的比例。
        g = example()
        actions = np.array(list(product([False, True], repeat=g.n)))
        for people, slots in [(actions[:, :g.ni], g.edges[:, :g.gi]),
                              (actions[:, g.ni:], g.edges[:, g.gi:])]:
            group_counts = actions[:, slots].sum(axis=2)
            np.testing.assert_allclose(group_counts.sum(axis=1)/slots.size,
                                       people.mean(axis=1))

    def test_frequency_conditional_expectation(self):
        # 固定异质策略，精确枚举联合动作，用条件概率加权，不引入模拟抽样误差。
        g = example()
        p = np.array([.125, .50, .75, .25, .875])
        actions = np.array(list(product([False, True], repeat=g.n)))
        weights = np.prod(np.where(actions, p, 1-p), axis=1)
        self.assertAlmostEqual(weights.sum(), 1.)
        for role in (slice(0, g.ni), slice(g.ni, g.n)):
            freq = actions[:, role].mean(axis=1)
            self.assertAlmostEqual(weights @ freq, p[role].mean())
