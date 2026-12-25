"""第 3.3 节的概率、引理 2 和均值替换算例。"""
from fractions import Fraction as F
import unittest

from experiments.configurations.check_probabilities import (
    HALF, UNIFORM, MIXED, count_law, full_mean, group_laws, group_mean,
    joint_law, mean_field_law, verify,
)
from experiments.configurations.check_rewards import contrast_graph
from experiments.preliminaries.check_hypergraph import example
from src.trust import Graph


class ProbabilityTests(unittest.TestCase):
    def test_shared_trustees(self):
        g = example()
        law = joint_law(g, 0, UNIFORM)
        self.assertEqual(len(law), 12)
        self.assertTrue(all(a[1] == b[1] for a, b in law))
        self.assertEqual(law[((1, 1), (0, 1))], F(1, 8))
        first, second = group_laws(g, 0, UNIFORM)
        self.assertEqual(first[1, 1] * second[0, 1], F(1, 16))
        impossible = sum(p*q for (_, h), p in first.items()
                         for (_, k), q in second.items() if h != k)
        self.assertEqual(impossible, F(5, 8))

    def test_no_focal_probability_in_conditional_reward(self):
        g = example()
        for i in range(g.n):
            changed = list(MIXED)
            changed[i] = F(1, 7)
            self.assertEqual(joint_law(g, i, MIXED), joint_law(g, i, changed))

    def test_poisson_binomial_and_empty_set(self):
        self.assertEqual(count_law([]), [1])
        self.assertEqual(count_law([F(4, 5), F(3, 10)]),
                         [F(14, 100), F(62, 100), F(24, 100)])

    def test_lemma_two(self):
        cases = [(example(), UNIFORM), (example(), MIXED),
                 (example(), tuple(F(i, 6) for i in range(1, 6))),
                 (contrast_graph(), tuple(F(i, 7) for i in range(1, 7)))]
        for g, p in cases:
            for w in (HALF, F(1), F(3, 2)):
                n, error = verify(g, p, w)
                self.assertEqual(n, 2*g.n)
                self.assertLess(error, 1e-12)

    def test_common_role_probabilities(self):
        pair = Graph(ni=1, nt=1, gi=1, edges=[[0, 1]])
        for g in (example(), contrast_graph(), pair):
            for x, y in [(F(0), F(1)), (F(1), F(0)), (HALF, F(4, 7))]:
                p = (x,)*g.ni + (y,)*g.nt
                for i in range(g.n):
                    mf = mean_field_law(g, i, x, y)
                    self.assertEqual(sum(mf.values()), 1)
                    self.assertTrue(all(law == mf for law in group_laws(g, i, p)))

    def test_tabulated_values(self):
        g = example()
        for p, exact, proxy in [
            (UNIFORM, [-F(13,80), 0, F(27,80), F(9,16)], [-F(13,80), 0, F(27,80), F(9,16)]),
            (MIXED, [-F(7,50), 0, F(51,125), F(17,25)], [-F(31,200), 0, F(207,500), F(69,100)]),
        ]:
            for idx, (i, a) in enumerate([(0,'I'), (0,'N'), (3,'T'), (3,'U')]):
                law = mean_field_law(g, i, sum(p[:3])/3, sum(p[3:])/2)
                self.assertEqual(full_mean(joint_law(g, i, p), a, 2), exact[idx])
                self.assertEqual(group_mean([law], a, 2), proxy[idx])
