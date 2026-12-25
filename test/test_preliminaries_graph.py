"""图 2-2 的超边构成、共同参组次数和组均收益。"""
import unittest
import numpy as np

from experiments.preliminaries.check_hypergraph import example, incidence, rewards
from src.trust import Graph


class HypergraphExampleTests(unittest.TestCase):
    def test_counts(self):
        g = example()
        b = incidence(g)
        np.testing.assert_array_equal(b.sum(axis=1), [2, 2, 2, 3, 3])
        np.testing.assert_array_equal(b[:g.ni].sum(axis=0), [2, 2, 2])
        np.testing.assert_array_equal(b[g.ni:].sum(axis=0), [2, 2, 2])
        np.testing.assert_array_equal((b @ b.T)[0], [2, 1, 1, 2, 2])

    def test_one_action_across_groups(self):
        expected = [-.1625, -.1625, 0., .45, .75]
        np.testing.assert_allclose(rewards(example()), expected)

    def test_same_counts_cannot_justify_repeated_edge(self):
        # 每个角色都满足 N_R k_R = L g_R，但两列完全相同。
        with self.assertRaisesRegex(ValueError, "Repeated"):
            Graph(ni=2, nt=2, gi=2, edges=[[0, 1, 2, 3], [1, 0, 3, 2]])
