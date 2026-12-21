from itertools import combinations
import unittest
import numpy as np
from numpy.testing import assert_allclose
from src.validation import cyclic_graph, two_atom_w1
from src.trust import transport, policy, Game
from experiments.validation import ATOMS, WEIGHTS, SPREAD, design


class Validation(unittest.TestCase):
    def test_cyclic_design(self):
        for m,k in {(cfg[0],cfg[1]) for cfg in design()}:
            g = cyclic_graph(m,k)
            assert_allclose(g.overlap(),2/k)
            assert_allclose(g.degree,k)
            pairs=[p for edge in g.edges for p in combinations(edge,2)]
            self.assertEqual(len(set(pairs)),3*m*k)
        for m,k in ((4,2),(5,6),(5,0)):
            with self.assertRaises(ValueError):
                cyclic_graph(m,k)

    def test_exact_transport_cost(self):
        # Assign two half-units of each observation by exhaustive search.
        rng = np.random.default_rng(918)
        for size in (1,3,4):
            p = rng.normal(size=(6,size,2))
            a = rng.normal(size=(2,2))
            doubled = np.repeat(p,2,axis=1)
            for j in range(2*size+1):
                costs=[]
                for ids in combinations(range(2*size),j):
                    assignment = np.ones(2*size,dtype=int)
                    assignment[list(ids)] = 0
                    costs.append(np.linalg.norm(doubled-a[assignment],axis=-1).mean(1))
                assert_allclose(two_atom_w1(p,a,j/(2*size)),np.min(costs,axis=0))
        with self.assertRaises(ValueError):
            two_atom_w1(p,a,1.1)

    def test_transport_triangle(self):
        a = np.array([[0.,0.],[3.,4.]])
        points = np.array([[a[0],a[0],a[1]],[a[1],a[1],a[1]]])
        assert_allclose(two_atom_w1(points,a,[2/3,0]),0)
        assert_allclose(two_atom_w1(points,a,.5),[5/6,5/2])

    def test_initial_slopes(self):
        h = 1e-4
        for w in (.5,1.,2.,3.):
            game = Game(w,.8,(4.,1.))
            for fi,ft in SPREAD.values():
                q0=ATOMS*np.repeat([fi,ft],2)[:,None]
                q=transport(q0,2,WEIGHTS,2,1,game,2*h,2)
                means=policy(q,2,game).reshape(3,2,2).mean(2)
                assert_allclose(means[0],.5)
                deriv=(-3*means[0]+4*means[1]-means[2])/(2*h)
                x=.9 if fi else .5
                y=.75 if ft else .5
                di=4*x*(1-x)*(.05*(w-2)-(x-.5)*ATOMS[1,0])
                dt=y*(1-y)*(-.1*(3+w)/4-(y-.5)*ATOMS[3,0])
                assert_allclose(deriv,[di,dt],rtol=0,atol=2e-9)

    def test_cross_role_curvature(self):
        # One-sided four-point check independent of the analytic second derivatives.
        h = .0005
        for w in (.5,1.,2.,3.):
            game=Game(w,.8,(4.,1.))
            curvatures={}
            slopes={}
            for code,(fi,ft) in SPREAD.items():
                q0=ATOMS*np.repeat([fi,ft],2)[:,None]
                q=transport(q0,2,WEIGHTS,2,1,game,3*h,3)
                means=policy(q,2,game).reshape(4,2,2).mean(2)
                curvatures[code]=np.array([2,-5,4,-1])@means/h**2
                slopes[code]=np.array([-3,4,-1,0])@means/(2*h)
            a=(3+w)/4
            assert_allclose(curvatures[2][1]-curvatures[0][1],
                            -.2*(1+w)/8*(slopes[2][0]-slopes[0][0]),atol=1e-7)
            assert_allclose(curvatures[3][0]-curvatures[0][0],
                            4*(1+.8*a)/8*(slopes[3][1]-slopes[0][1]),atol=1e-7)
