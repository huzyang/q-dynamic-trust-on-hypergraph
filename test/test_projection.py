from itertools import product
from fractions import Fraction as F
import unittest
import numpy as np
from experiments.projection import parity,trustee_partitions,exact_rewards,one_step
from src.trust import Game,Simulator


def pair_counts(g):
    a = np.zeros((g.n,g.n),dtype=int)
    for row in g.edges:
        a[np.ix_(row,row)] += 1
    return a


class Projection(unittest.TestCase):
    def test_parity_counts_and_contrasts(self):
        np.testing.assert_array_equal(pair_counts(parity(0)),pair_counts(parity(1)))
        p = [F(j,10) for j in (9,2,3,1,7,4)]
        for w in (F(1,2),1,3,6):
            a,b = [exact_rewards(parity(i),w,p) for i in (0,1)]
            self.assertEqual(a[0][0]-b[0][0],F(1,5)*(w-1)*(p[2]-p[3])*(p[4]-p[5]))
            self.assertEqual(a[4][1]-b[4][1],F(1,2)*(w-1)*(p[0]-p[1])*(p[2]-p[3]))

    def test_same_realized_payoffs(self):
        for build,ws in [(trustee_partitions,(.5,1.,3.,6.)),(parity,(1.,))]:
            a,b = build(0),build(1)
            self.assertFalse(np.array_equal(a.edges,b.edges))
            joint = np.array(list(product((False,True),repeat=a.n)))
            for w in ws:
                sims = [Simulator(g,Game(w,.8,(4.,1.)),.01) for g in (a,b)]
                np.testing.assert_allclose(sims[0].reward(joint),sims[1].reward(joint),rtol=0,atol=1e-14)

    def test_initial_reversal(self):
        for d in (0,1):
            row = one_step(parity(d),6,.001)
            for k in ('derivative','finite_step'):
                self.assertGreater((-1)**d*row[k][0],0)
            self.assertAlmostEqual(row['derivative'][0],(.0216999152,-.0359000848)[d],places=9)
