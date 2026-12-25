"""第三章构型和收益重写的手算值、结构约束与逐项交叉核对。"""
from fractions import Fraction as F
import unittest

from experiments.configurations.check_rewards import (
    compare, configuration, contrast, contrast_graph, profiles, reward,
)
from experiments.preliminaries.check_hypergraph import example
from src.trust import Graph


class ConfigurationTests(unittest.TestCase):
    def test_focal_examples_and_candidates(self):
        g = example()
        actions = (1, 1, 0, 1, 0)
        for i, omega, labels, expected in [
            (0, ((1,1),(0,1)), 'IN', [F(-13,80), F(0)]),
            (3, ((2,0),(1,0),(1,0)), 'TU', [F(9,20), F(3,4)]),
        ]:
            self.assertEqual(configuration(g,i,actions), omega)
            self.assertEqual([reward(omega,a,2,F(3,2),F(3,5)) for a in labels], expected)

    def test_support_and_focal_exclusion(self):
        g = example()
        for i in range(g.n):
            feasible = set()
            for row in profiles(g):
                o = configuration(g,i,row)
                feasible.add(o)
                row[i] = not row[i]
                self.assertEqual(o,configuration(g,i,row))
                self.assertEqual(len({h for n,h in o}), 1)
            self.assertEqual(len(feasible), 12 if i < g.ni else 16)

    def test_rewrite(self):
        for g in (example(),contrast_graph()):
            for w in (F(1,2),F(1),F(3,2)):
                compare(g,w)

    def test_contrast(self):
        for w in (F(1,2),F(1),F(3,2)):
            for lam in (F(1,3),F(3,5),F(4,5)):
                a,b = contrast(w,lam)
                self.assertEqual(a-b,lam*(w-1)/4)
        self.assertEqual(contrast(F(3,2)), (F(-1,8), F(-1,5)))

    def test_single_investor_and_no_investments(self):
        g = Graph(ni=1, nt=1, gi=1, edges=[[0,1]])
        for w in (F(1,2),F(1),F(3,2)):
            compare(g,w)
            self.assertEqual(reward(((0,1),),'I',1,w,F(3,5)),F(3,5))
            for a in 'NTU':
                self.assertEqual(reward(((0,0),),a,1,w,F(3,5)),0)

    def test_permuting_groups_and_dropping_trustee_counts(self):
        g = example()
        for row in profiles(g):
            for i in (0,3):
                o = configuration(g,i,row)
                for a in ('IN' if i==0 else 'TU'):
                    args = a, g.gt, F(3,2), F(3,5)
                    self.assertEqual(reward(o,*args), reward(o[::-1],*args))
                    if i == 3:
                        self.assertEqual(reward(o,*args), reward([(n,0) for n,h in o],*args))
