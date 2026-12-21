import unittest
import numpy as np
from numpy.testing import assert_allclose
from src.graph_drift import quartet_graph, contacts
from src.network_stability import graph_velocity, graph_jacobian
from src.trust import Game, Graph, Simulator, policy, partner_graph
from src.equilibria import state, factors, jacobian
from experiments.sensitivity import equilibrium
from experiments.quartets import read_root, M


class FixedGraphTests(unittest.TestCase):
    def test_conditional_drift_by_joint_enumeration(self):
        rng = np.random.default_rng(4827)
        for g in [partner_graph(2,True), Graph(2,4,1,[[0,2,3],[1,4,5]]),
                  Graph(4,4,4,[list(range(8))])]:
            q = rng.normal(0,.2,(g.n,2))
            actions = (np.arange(2**g.n)[:,None] >> np.arange(g.n))%2 == 1
            for w in (.3,1.,1.5):
                game = Game(w,.8,(3.,1.2),(.7,1.2))
                p = policy(q,g.ni,game)
                mass = np.where(actions,p,1-p).prod(1)
                sim = Simulator(g,game,.01)
                change = sim.step(np.broadcast_to(q,(len(actions),g.n,2)),(~actions).astype(float))-q
                field = np.einsum('r,rij->ij',mass,change)/.01
                assert_allclose(field.ravel(),graph_velocity(q,g,game),atol=1e-13,rtol=0)

    def test_jacobian_general_contacts(self):
        for g in [partner_graph(3,True), Graph(2,4,1,[[0,2,3],[1,4,5]]),
                  Graph(3,3,2,[[0,1,3],[1,2,4],[2,0,5]])]:
            for w in (.4,1.,1.25):
                game = Game(w,.6,(2.,1.5),(.75,1.2))
                x,_ = equilibrium(g.gi,g.gt,game)
                base = np.repeat(state(x,g.gi,g.gt,game).reshape(2,2),[g.ni,g.nt],axis=0).ravel()
                j = graph_jacobian(x,g,game)
                func = lambda v:graph_velocity(v,g,game)
                num = np.column_stack([(func(base+d)-func(base-d))/2e-6
                                       for d in 1e-6*np.eye(2*g.n)])
                assert_allclose(num,j,atol=5e-10,rtol=0)
                self.assertLess(np.linalg.eigvals(j).real.max(),0)

    def test_spectrum_of_matched_designs(self):
        for m in (11,13):
            for fixed in (True,False):
                g = quartet_graph(m,fixed)
                w,u,v = contacts(g)
                assert_allclose(u,1/(4*m))
                assert_allclose(v,1/(4*m))
                assert_allclose(g.degree,m)
                assert_allclose(g.overlap()[:g.ni],3+4/m if fixed else 7/m)
                assert_allclose(g.overlap()[g.ni:],7/m)
                spec = [-1/3]*(3*m)+[1]*m if fixed else [-1/3]*3+[0]*(4*m-4)+[1]
                assert_allclose(np.linalg.eigvalsh(w),spec,atol=1e-13)
        with self.assertRaises(ValueError):
            quartet_graph(14,True)

    def test_network_rates(self):
        for fixed in (True,False):
            g = quartet_graph(M,fixed)
            for root in ('low','high'):
                x = read_root(root)
                for r in (.7,1.):
                    game = Game(1.5,.8,(30.,1.),(r,1.))
                    p = factors(x,4,4,game)[0]
                    homog = np.linalg.eigvals(jacobian(x,4,4,game)).real.max()
                    expected = max(homog,-r*x*p if fixed else -r*x)
                    spectrum = np.linalg.eigvals(graph_jacobian(x,g,game))
                    assert_allclose(spectrum.real.max(),expected,atol=1e-11)
                    self.assertEqual(sum(spectrum.real>1e-9),
                                     (int(fixed)*(M-1)+2*int(r==1.)) if root=='high' else 0)

    def test_mixed_quartet_stability(self):
        from experiments.polarized import initial, box_checks
        from math import comb
        box_checks()
        g = quartet_graph(11,True)
        self.assertEqual(sum(comb(11,k) for k in range(2,8)),1804)
        for k in range(2,8):
            q,(lo,hi,y) = initial(k)
            self.assertTrue(0<lo<.05 and .96<hi<1 and .43<y<.49)
            for speed in (.7,1.):
                game = Game(1.5,.8,(30.,1.),(speed,1.))
                fun = lambda v:graph_velocity(v,g,game)
                assert_allclose(fun(q),0,atol=1e-14)
                u = q.ravel()
                num = np.column_stack([(fun(u+d)-fun(u-d))/2e-6
                                       for d in 1e-6*np.eye(len(u))])
                self.assertLess(np.linalg.eigvals(num).real.max(),-1e-5)
