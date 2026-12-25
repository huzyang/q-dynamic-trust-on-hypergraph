"""第 3.4 节。独立检查换元权重、定理 1、边界、阈值和收益导数。"""
from fractions import Fraction as F
from itertools import product
import unittest

from experiments.expected_rewards.check_analytic import (
    analytic, binomial, phi, quotient, verify,
)


def output(m, w):
    return sum((w**j for j in range(m)), F(0))


def expectation_derivative(m, x, values):
    """对二项分布的期望直接求导。相邻项合并后得到一阶差分的加权平均。"""
    if not m:
        return F(0)
    return m*sum(p*(values[j+1]-values[j])
                 for j, p in enumerate(binomial(m-1, x)))


class AnalyticRewardsTests(unittest.TestCase):
    def test_all_actions(self):
        count, error = verify()
        self.assertEqual(count, 12000)
        self.assertLess(error, 1e-12)

    def test_conditional_weights(self):
        for b, x in product((1, 2, 3, 8), (F(1, 5), F(1, 2), F(1))):
            group = binomial(b, x)
            focal = binomial(b-1, x)
            self.assertEqual(focal, [m*group[m]/(b*x) for m in range(1, b+1)])

    def test_examples(self):
        w, x, y, lam = F(3, 2), F(1, 2), F(1, 2), F(3, 5)
        self.assertEqual(analytic(2, 2, w, x, y, lam),
                         (-F(13, 80), 0, F(27, 80), F(9, 16)))
        self.assertEqual(phi(3, w, x), F(61, 48))
        self.assertEqual(analytic(3, 2, w, x, y, lam),
                         (-F(19, 160), 0, F(183, 320), F(61, 64)))

    def test_boundaries_and_threshold(self):
        lam = F(3, 5)
        for b, w, x in product((1, 2, 3, 8), (F(1, 2), F(1), F(3, 2)),
                               (F(0), F(1, 10**12), F(1, 2), F(1))):
            a = phi(b, w, x)
            self.assertEqual(a, quotient(b, w, x))
            if b == 1 or w == 1 or x == 0:
                self.assertEqual(a, 1)
            if x == 1:
                self.assertEqual(a, output(b, w)/b)
            crit = 1/(1+lam*a)
            self.assertEqual(analytic(b, 2, w, x, crit, lam)[0], 0)
            self.assertLess(analytic(b, 2, w, x, crit/2, lam)[0], 0)
            self.assertGreater(analytic(b, 2, w, x, (1+crit)/2, lam)[0], 0)

    def test_derivatives(self):
        # 直接对单组产出的二项期望求导，和式 (3.56)、(3.60)–(3.63) 比较。
        c, lam = 2, F(3, 5)
        for b, w, x in product((1, 2, 3, 8), (F(1, 2), F(1), F(3, 2)),
                               (F(0), F(1, 3), F(1))):
            z = 1+(w-1)*x
            totals = [output(m, w) for m in range(b+1)]
            per_person = [totals[m]/m for m in range(1, b+1)]
            slope = expectation_derivative(b-1, x, per_person)
            self.assertEqual(slope, (w-1)/b*sum(j*z**(j-1) for j in range(1, b)))
            for factor in (1, lam, lam-1):
                values = [factor*v/c for v in totals]
                self.assertEqual(expectation_derivative(b, x, values),
                                 factor*F(b, c)*z**(b-1))
