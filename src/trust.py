"""Fixed-role hypergraphs. Investors precede trustees in the vertex array.
Columns of each edge contain investors first. Q coordinates are (in,no)/(tr,un).
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Game:
    w: float
    r: float
    tau: tuple[float, float]
    alpha: tuple[float, float] = (1., 1.)

    def __post_init__(self):
        if (len(self.tau) != 2 or len(self.alpha) != 2
                or not np.isfinite([self.w, self.r, *self.tau, *self.alpha]).all()
                or self.w <= 0 or not 0 < self.r < 1 or min(self.tau) < 0
                or min(self.alpha) <= 0):
            raise ValueError("Invalid game parameters")


class Graph:
    def __init__(self, ni, nt, gi, edges):
        e = np.asarray(edges)
        if (e.ndim != 2 or not e.size or e.dtype.kind not in 'iu'
                or not 0 < gi < e.shape[1] or min(ni, nt) < 1):
            raise ValueError("Invalid dimensions")
        self.ni, self.nt, self.gi, self.gt = ni, nt, gi, e.shape[1]-gi
        self.n = ni+nt
        if (e.min() < 0 or e.max() >= self.n or (e[:, :gi] >= ni).any()
                or (e[:, gi:] < ni).any()):
            raise ValueError("Edge has invalid indices or incorrect roles")
        self.edges = np.sort(e.astype(np.intp), axis=1)
        if (not np.diff(self.edges, axis=1).all()
                or len(np.unique(self.edges, axis=0)) != len(e)):
            raise ValueError("Repeated vertex or hyperedge")
        self.degree = np.bincount(self.edges.ravel(), minlength=self.n)
        if (self.degree.min() == 0 or np.ptp(self.degree[:ni]) or np.ptp(self.degree[ni:])):
            raise ValueError("Graph must be regular within each role with positive degrees")
        self.edges.flags.writeable = self.degree.flags.writeable = False

    def overlap(self):
        """Per-vertex sum of squared normalized codegrees, without dense N by N storage."""
        counts = np.zeros(self.n)
        for part in (self.edges[:, :self.gi], self.edges[:, self.gi:]):
            for other in (self.edges[:, :self.gi], self.edges[:, self.gi:]):
                keys = (part[:, :, None] * self.n + other[:, None, :]).ravel()
                u, mult = np.unique(keys, return_counts=True)
                u, v = divmod(u, self.n)
                counts += np.bincount(u, weights=(u != v)*mult.astype(float)**2,
                                      minlength=self.n)
        return counts / self.degree**2


def partner_graph(m, fixed):
    if m < 2:
        raise ValueError("m must be at least two")
    j, l = np.indices((m, m)).reshape(2, -1)
    return Graph(2*m, m, 2, np.column_stack((j, m+(j if fixed else (j+l) % m), 2*m+l)))


def policy(q, ni, game):
    z = q[..., 0]-q[..., 1]
    z[..., :ni] *= game.tau[0]
    z[..., ni:] *= game.tau[1]
    return np.exp(-np.logaddexp(0., -z))


def targets(x, y, gi, gt, game):
    a = sum((1 + (game.w-1)*x)**j for j in range(gi))/gi
    d = (gi/gt)*x*a
    return np.array([[(1+game.r*a)*y-1, 0.], [game.r*d, d]])


def transport(q0, ni, weights, gi, gt, game, horizon, steps):
    """RK4 on a finite atomic distribution. Weights sum to one separately by role."""
    q = np.array(q0, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (q.shape != (len(weights), 2) or weights.ndim != 1 or not np.isfinite(q).all()
            or (weights < 0).any() or min(gi, gt, steps, horizon) <= 0
            or not np.allclose([weights[:ni].sum(), weights[ni:].sum()], 1., rtol=1e-12, atol=1e-12)):
        raise ValueError("Check initial atoms, weights, groups and time")
    role = (np.arange(len(q)) >= ni).astype(int)
    speed = np.array(game.alpha)[role, None]

    def drift(state):
        p = policy(state, ni, game)
        t = targets(weights[:ni] @ p[:ni], weights[ni:] @ p[ni:], gi, gt, game)
        return speed * np.column_stack((p, 1-p)) * (t[role]-state)

    out = [q.copy()]
    dt = horizon/steps
    for _ in range(steps):
        a = drift(q)
        b = drift(q+dt*a/2)
        c = drift(q+dt*b/2)
        d = drift(q+dt*c)
        q += dt*(a+2*b+2*c+d)/6
        out.append(q.copy())
    return np.asarray(out)


class Simulator:
    """Synchronous microscopic process, vectorized over independent runs."""
    def __init__(self, graph, game, eps):
        self.g, self.game = graph, game
        self.eta = eps * np.repeat(game.alpha, [graph.ni, graph.nt])
        if not np.all((0 < self.eta) & (self.eta <= 1)):
            raise ValueError("Learning rate outside (0,1]")
        f = np.cumsum(np.r_[0., game.w**np.arange(graph.gi, dtype=float)])
        self.trustee = f/graph.gt
        self.gain = 1 + game.r*f/np.maximum(1, np.arange(graph.gi+1))

    def reward(self, actions):
        g = self.g
        # Input is Boolean, shape (runs, vertices), True means in or tr.
        if actions.ndim != 2 or actions.shape[1] != g.n or actions.dtype != bool:
            raise ValueError("Expected Boolean joint actions")
        e = g.edges
        c = sum(actions[:, col].astype(np.int64) for col in e[:, :g.gi].T)
        h = sum(actions[:, col].astype(np.int64) for col in e[:, g.gi:].T)
        gain = self.gain[c]*(h/g.gt)-1
        share = self.trustee[c]
        u = np.zeros(actions.shape)
        for j, col in enumerate(e.T):
            pay = gain if j < g.gi else share
            for row, sample in zip(u, pay):
                row += np.bincount(col, weights=sample, minlength=g.n)
        u[:, :g.ni] *= actions[:, :g.ni]
        u[:, g.ni:] *= np.where(actions[:, g.ni:], self.game.r, 1.)
        return u/g.degree

    def step(self, q, uniforms):
        if q.shape != uniforms.shape+(2,):
            raise ValueError("Incompatible Q and draw arrays")
        a = uniforms < policy(q, self.g.ni, self.game)
        u = self.reward(a)
        return q + self.eta[None, :, None]*np.stack((a, ~a), axis=-1)*(u[..., None]-q)
