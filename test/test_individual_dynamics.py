"""第 3.5 节专项测试。"""
import unittest

import numpy as np

from experiments.individual_dynamics.check_drift import enumerate_step, tau_zero, verify
from experiments.preliminaries.check_hypergraph import example
from src.individual_dynamics import fixed_round_drift, mean_field_round_drift
from src.shared_learning import SharedLearning
from src.trust import Graph


def model(eta=.1, tau=1.):
    return SharedLearning(w=1.5, r=.6, eta=eta, tau=tau)


class IndividualTests(unittest.TestCase):
    def test_conditional_moments(self):
        n, err = verify()
        self.assertEqual(n, 1188)
        self.assertTrue(np.all(err < 1e-12))

    def test_zero_initial(self):
        q = np.zeros((5, 2))
        mean, var, _, prob = enumerate_step(q, example(), model())
        np.testing.assert_allclose(mean, [[-.008125, 0]]*3 + [[.016875, .028125]]*2)
        np.testing.assert_allclose(prob[[0, 3]], [.4979705603512214, .4971908947054612])
        self.assertEqual(var[0, 1], 0)
        self.assertGreater(var[3, 0], 0)

    def test_heterogeneous_neighbors(self):
        g = example()
        q = np.zeros((5, 2))
        q[:3, 0] = np.log([.25, 4, 4])
        exact = fixed_round_drift(q, g, model())
        approx = mean_field_round_drift(q, g, model(), x=.6, y=.5)
        self.assertAlmostEqual(exact[0, 0]-approx[0, 0], .0003)
        self.assertAlmostEqual(exact[3, 0]-approx[3, 0], -.0003)

    def test_round_time_scaling(self):
        q = np.linspace(-.2, .8, 10).reshape(5, 2)
        for fn, args in [(fixed_round_drift, {}), (mean_field_round_drift, dict(x=.4, y=.6))]:
            a = fn(q, example(), model(.05), **args)
            b = fn(q, example(), model(.1), **args)
            np.testing.assert_allclose(2*a, b)

    def test_tau_zero_recurrence(self):
        errors = []
        for eta, t in [(.1, 10), (.05, 20), (.01, 100)]:
            q = np.zeros((5, 2))
            g = example()
            for _ in range(t):
                q += fixed_round_drift(q, g, model(eta, 0))
            disc, ode = tau_zero(eta, t)
            self.assertAlmostEqual(q[3, 0], disc)
            self.assertAlmostEqual(ode, .132795902, places=8)
            errors.append(abs(disc-ode))
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])

    def test_single_investor_and_nonzero_initial(self):
        for g in (Graph(1, 1, 1, [[0, 1]]), Graph(3, 2, 3, [[0, 1, 2, 3, 4]])):
            q = np.linspace(.8, -.5, g.n*2).reshape(g.n, 2)
            mean, _, _, _ = enumerate_step(q, g, model())
            np.testing.assert_allclose(mean, fixed_round_drift(q, g, model()), atol=1e-13)
