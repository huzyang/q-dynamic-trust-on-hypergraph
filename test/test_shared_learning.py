"""第二章模型检查。所有抽样输入均固定，结果可手算。"""
import unittest
import numpy as np

from experiments.preliminaries.check_payoffs import example, one_round
from src.shared_learning import SharedLearning
from src.trust import Graph, policy


class SharedLearningTests(unittest.TestCase):
    def test_figure(self):
        np.testing.assert_allclose(example(), [[-.2, 0., .3, .5], [-.125, -.125, .75, 1.25]])

    def test_four_agent_round(self):
        expected = [[-.0125, 0.], [-.0125, 0.], [.075, 0.], [0., .125]]
        np.testing.assert_allclose(one_round(), expected)

    def test_shared_parameters_and_selected_update(self):
        graph = Graph(ni=1, nt=1, gi=1, edges=[[0, 1]])
        sim = SharedLearning(w=1., r=.6, eta=.1, tau=2.).simulator(graph)
        np.testing.assert_allclose(sim.eta, [.1, .1])
        q = np.array([[[1., 0.], [1., 0.]]])
        np.testing.assert_allclose(policy(q, 1, sim.game), [[1/(1+np.exp(-2))]*2])
        # 投资者投资，受托人失信。净收益为 -1、1。双方只改动选中坐标。
        updated = sim.step(q, np.array([[.1, .95]]))
        np.testing.assert_allclose(updated, [[[.8, 0.], [1., .1]]])

    def test_no_investment_and_no_exploration_bias(self):
        graph = Graph(ni=2, nt=2, gi=2, edges=[[0, 1, 2, 3]])
        sim = SharedLearning(w=1., r=.6, eta=1., tau=0.).simulator(graph)
        np.testing.assert_allclose(policy(np.arange(8.).reshape(4, 2), 2, sim.game), .5)
        np.testing.assert_allclose(sim.reward(np.array([[False, False, True, False]])), 0.)

    def test_reject_role_pairs_and_bad_ranges(self):
        base = dict(w=1., r=.6, eta=.1, tau=2.)
        for key, value in [('eta', (.1, .2)), ('tau', (2., 1.)), ('eta', 0.),
                           ('eta', 1.1), ('tau', -1.), ('tau', np.inf), ('w', 0.), ('r', 1.)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                SharedLearning(**(base | {key: value}))
