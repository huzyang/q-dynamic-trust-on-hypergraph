"""One-step mathematical checks for work/trust_dynamics.tex. No simulation data."""
from fractions import Fraction as F
from itertools import product
from math import prod
import unittest


def draws(probabilities):
    """Independent actions of distinct agents. Slots must not be passed here."""
    for bits in product((0, 1), repeat=len(probabilities)):
        yield bits, prod(p if bit else 1 - p for bit, p in zip(bits, probabilities))


def local(action, investments, trustworthy, trustees, w, r):
    value = sum(w**j for j in range(investments))
    if action == "in":
        assert investments > 0
        return F(trustworthy, trustees) * (1 + r * value / investments) - 1
    if action == "no":
        return F(0)
    return {"tr": r, "un": F(1)}[action] * value / trustees


def expected(m, n, w, r, x, y):
    a = sum((1 - x + w*x)**j for j in range(m)) / F(m)
    d = F(m, n) * x * a
    return {"in": (1 + r*a)*y - 1, "no": F(0), "tr": r*d, "un": d}


def overlap():
    # Investor indices 0..2, trustee indices 3..5
    return [(j, (j+d) % 3, 3+j) for j in range(3) for d in (1, 2)]


class Audit(unittest.TestCase):
    def test_focal_counts_and_closed_means(self):
        r = F(3, 5)
        for m, n, w, x, y in product((1, 2, 4), (1, 3), (F(1, 2), F(1), F(3, 2)),
                                      (F(0), F(2, 5), F(1)), (F(0), F(3, 7), F(1))):
            for a, target in expected(m, n, w, r, x, y).items():
                investors = m - int(a in ("in", "no"))
                trustees = m+n-1-investors
                mean = mass = 0
                for bits, p in draws([x]*investors + [y]*trustees):
                    c = sum(bits[:investors]) + (a == "in")
                    h = sum(bits[investors:]) + (a == "tr")
                    mass += p
                    mean += p * local(a, c, h, n, w, r)
                self.assertEqual(mass, 1)
                self.assertEqual(mean, target, (m, n, w, x, y, a))

    def test_overlap(self):
        edges = overlap()
        self.assertEqual(len(set(map(frozenset, edges))), 6)
        self.assertEqual([sum(i in e for e in edges) for i in range(6)], [4]*3+[2]*3)
        r, y = F(2, 3), F(2, 5)
        for weights, factor in [([1]*4, 4), ([sum(j in e and 0 in e for e in edges)
                                                  for j in range(3, 6)], 6)]:
            moment1 = moment2 = 0
            for bits, p in draws([y]*len(weights)):
                u = sum(k*local("in", 1, h, 1, F(1), r)
                        for k, h in zip(weights, bits)) / 4
                moment1 += p*u
                moment2 += p*u*u
            self.assertEqual(moment1, (1+r)*y-1)
            self.assertEqual(moment2-moment1**2, F(factor, 16)*(1+r)**2*y*(1-y))

    def test_conditional_drift_with_heterogeneous_policies(self):
        # For I0, compare full joint enumeration to per-edge marginal calculations.
        ps = [F(i, 7) for i in range(1, 7)]
        w, r, eta = F(5, 4), F(3, 4), F(1, 9)
        q = {1: F(-1, 5), 0: F(1, 5)}
        edges = overlap()
        incident = [e for e in edges if 0 in e]
        drift = [F(0), F(0)]
        for bits, p in draws(ps):
            a = bits[0]
            u = sum(local("in" if a else "no", bits[i]+bits[j], bits[t], 1, w, r)
                    for i, j, t in incident) / len(incident)
            drift[a] += p*eta*(u-q[a])
        mu = sum(expected(2, 1, w, r, ps[i+j], ps[t])["in"]
                 for i, j, t in incident) / len(incident)
        self.assertEqual(drift[1], eta*ps[0]*(mu-q[1]))
        self.assertEqual(drift[0], eta*(1-ps[0])*(-q[0]))
        self.assertNotEqual(mu, expected(2, 1, w, r, sum(ps[:3])/3, sum(ps[3:])/3)["in"])

    def test_pairwise(self):
        r = F(4, 5)
        for i, h, payoffs in [(1, 1, (r, r)), (1, 0, (-1, 1)),
                              (0, 0, (0, 0)), (0, 1, (0, 0))]:
            actions = ("in" if i else "no", "tr" if h else "un")
            self.assertEqual(tuple(local(a, i, h, 1, F(3), r) for a in actions), payoffs)


if __name__ == "__main__":
    unittest.main()
