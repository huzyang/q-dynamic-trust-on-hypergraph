"""Compare the reduced test with finite differences of the nonlinear graph field."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from experiments.ensemble import (frozen_graphs, unequal_graphs, mean_zero, GAME, HOLDOUT, scores)
from experiments.threshold_grid import grid
from experiments.quartets import read_root
from src.equilibria import state
from src.network_stability import graph_velocity
from src.graph_drift import contacts


class EnsembleTests(unittest.TestCase):
    def test_nested_partitions_and_centering(self):
        for generator,m,n in ((frozen_graphs,44,44),(unequal_graphs,48,32)):
            q = mean_zero(m)
            assert_allclose(q.T@q,np.eye(m-1),atol=2e-15)
            assert_allclose(q@q.T,np.eye(m)-1/m,atol=2e-15)
            prev = []
            for k,g in generator(120):
                self.assertEqual((g.ni,g.nt),(m,n))
                assert_allclose(g.degree[:m],k)
                assert_allclose(g.degree[m:],k*m/n)
                if len(prev):
                    np.testing.assert_array_equal(g.edges[:len(prev)],prev)
                prev = g.edges
                w,u,v = contacts(g)
                assert_allclose(v,(n/m)*u.T,atol=1e-15)
                assert_allclose(w.sum(1),1.)
                assert_allclose((u@v).sum(1),1.)
                self.assertGreaterEqual(np.linalg.eigvalsh(u@v)[0],-1e-14)

    def test_full_jacobian_independent_derivative(self):
        x = read_root('high')
        for generator,game in ((frozen_graphs,GAME),(unequal_graphs,HOLDOUT)):
            graphs = list(generator(123))
            for k,g in [graphs[0],graphs[-1]]:
                lo,margin,lead,_ = scores(g,x,game)
                q = np.repeat(state(x,4,4,game).reshape(2,2),[g.ni,g.nt],axis=0).ravel()
                def field(v):
                    return graph_velocity(v,g,game)
                assert_allclose(field(q),0.,atol=3e-14)
                j = np.column_stack([(field(q+d)-field(q-d))/2e-6
                                     for d in 1e-6*np.eye(len(q))])
                numerical = np.linalg.eigvals(j).real.max()
                self.assertGreaterEqual(margin,lo-1e-12)
                self.assertLess(margin*numerical,0)
                self.assertAlmostEqual(lead,numerical,places=6)

    def test_threshold_sensitivity(self):
        rows = list(grid())
        self.assertEqual(len(rows),45)
        for r in (.4,.6,.8):
            values = [row[3] for row in rows if row[0]==r and row[2]==6]
            self.assertTrue(values[0]<values[1]<values[2])
        for row in rows:
            self.assertLess(row[-1],1e-8)
            self.assertLess(row[7],0)
            self.assertEqual(row[6]>0,row[2]<row[3])
