"""Fixed-graph conditional-mean field, independent of the distributional closure."""
import numpy as np
from src.graph_drift import contacts
from src.trust import policy
from src.equilibria import response


def _pmf(prob):
    """Poisson-binomial laws, one row per edge."""
    v = np.ones((len(prob), 1))
    for p in prob.T:
        tmp = np.zeros((len(prob), v.shape[1]+1))
        tmp[:, :-1] = v*(1-p[:, None])
        tmp[:, 1:] += v*p[:, None]
        v = tmp
    return v


def graph_velocity(q,g,game):
    """Coordinates ordered by vertex with two Q-values per vertex."""
    q = np.asarray(q, dtype=float).reshape(g.n, 2)
    p = policy(q, g.ni, game)
    inv = p[g.edges[:, :g.gi]]
    tr = p[g.edges[:, g.gi:]].mean(axis=1)
    f = np.cumsum(np.r_[0., game.w**np.arange(g.gi, dtype=float)])
    share = _pmf(inv) @ f/g.gt
    target = np.zeros_like(q)
    for a, ids in enumerate(g.edges.T):
        if a < g.gi:
            # One investment is forced by conditioning on the focal action.
            counts = _pmf(np.delete(inv, a, axis=1))
            unit = counts @ (f[1:]/np.arange(1,g.gi+1))
            np.add.at(target[:, 0], ids, (1+game.r*unit)*tr-1)
        else:
            np.add.at(target[:, 0], ids, game.r*share)
            np.add.at(target[:, 1], ids, share)
    target /= g.degree[:,None]
    speed = np.repeat(game.alpha, [g.ni,g.nt])
    return (speed[:,None]*np.column_stack((p,1-p))*(target-q)).ravel()


def graph_jacobian(x,g,game):
    """Analytic derivative at a homogeneous equilibrium, in slow time."""
    a,ap,_,dp,y,_ = response(x,g.gi,g.gt,game)
    ux = game.tau[0]*x*(1-x)
    vy = game.tau[1]*y*(1-y)
    w,u,v = contacts(g)
    ii = game.r*y*ap*ux*w
    it = (1+game.r*a)*vy*u
    ti = dp*ux*v
    z = np.zeros_like(ii)
    tt = np.zeros((g.nt,g.nt))
    jac = np.block([[ii, -ii, it, -it], [z,z,0*it,0*it],
                    [game.r*ti,-game.r*ti,tt,tt],[ti,-ti,tt,tt]])
    ai,at = game.alpha
    rates = np.repeat([ai*x, ai*(1-x), at*y, at*(1-y)], [g.ni,g.ni,g.nt,g.nt])
    jac = rates[:, None]*(jac-np.eye(2*g.n))
    # From grouped coordinates to vertex order.
    order = np.r_[np.arange(2*g.ni).reshape(2,-1).T.ravel(),
                  2*g.ni+np.arange(2*g.nt).reshape(2,-1).T.ravel()]
    return jac[np.ix_(order,order)]
