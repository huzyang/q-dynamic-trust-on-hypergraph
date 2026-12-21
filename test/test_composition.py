import unittest
from itertools import combinations, product
import numpy as np
from numpy.testing import assert_allclose
from src.trust import Game, Simulator
from src.composition import composition_graph,crossover
from src.equilibria import payoff_sensitivity
from experiments.sensitivity import equilibrium
from experiments.composition import DESIGN,graph,N,R,TAUI


class Composition(unittest.TestCase):
    def test_incidence(self):
        for name,(m,n,ni) in DESIGN.items():
            g=graph(name)
            self.assertEqual((g.gi,g.gt,g.ni,g.n),(m,n,ni,N))
            self.assertEqual(g.degree.sum(),8*N)
            assert_allclose(g.degree[:ni],len(g.edges)*m/ni)
            assert_allclose(g.degree[ni:],len(g.edges)*n/(N-ni))
            pairs=[p for e in g.edges for p in combinations(e,2)]
            self.assertEqual(len(pairs),len(set(pairs)))
            assert_allclose(g.overlap(),(m+n-1)/g.degree)
        for args in [(1,2,1,2,0),(5,5,2,2,10),(6,6,2,2,4),(6,6,2,2,9)]:
            with self.assertRaises(ValueError):
                composition_graph(*args)

    def test_invariance(self):
        for design in ('equal1','local1'):
            g=graph(design)
            rng=np.random.default_rng(37)
            q=rng.normal(size=(3,N,2))
            u=rng.random((3,N))
            outputs=[Simulator(g,Game(w,R,(TAUI,3.)),.02).step(q,u) for w in [.3,1,2]]
            for other in outputs[1:]:
                np.testing.assert_array_equal(outputs[0],other)

    def test_crossover(self):
        for r,t,m,n in product([.25,.6,.85],[.3,1.5,3.],(2,3,4),(1,2,4)):
            threshold=crossover(r,t)*n/m
            for scale in (.95,1.,1.05):
                g=Game(1.,r,(t,threshold*scale))
                x,_=equilibrium(m,n,g)
                dx,dy=payoff_sensitivity(x,m,n,g)
                self.assertLess(dy,0)
                if scale==1.:
                    self.assertLess(abs(dx),1e-13)
                    for w in (.99,1.01):
                        self.assertLess(equilibrium(m,n,Game(w,r,g.tau))[0],x)
                else:
                    self.assertGreater((1-scale)*dx,0)

    def test_equal_ratio_scaling(self):
        for tau in (.5,3,6):
            g=Game(1.,R,(TAUI,tau))
            x,y=equilibrium(2,2,g)
            slopes=np.array(payoff_sensitivity(x,2,2,g))
            for m in (1,2,3,4):
                assert_allclose(equilibrium(m,m,g),(x,y),atol=1e-14,rtol=0)
                assert_allclose(payoff_sensitivity(x,m,m,g),slopes*(m-1),atol=1e-14,rtol=0)
