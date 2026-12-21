"""Homogeneous characteristic, equilibrium curve and linear stability.
All rates are in slow time. The analytic cubic uses trustee time.
"""
import math
import numpy as np
from src.trust import policy, targets


def response(x, gi, gt, game):
    """All functions are evaluated along the trustee nullcline."""
    x = np.asarray(x, dtype=float)
    z = 1+(game.w-1)*x
    a = sum(z**j for j in range(gi))/gi
    ap = (game.w-1)*sum(j*z**(j-1) for j in range(1,gi))/gi
    d = gi/gt*x*a
    dp = gi/gt*z**(gi-1)
    y = np.exp(-np.logaddexp(0.,game.tau[1]*(1-game.r)*d))
    f = (1+game.r*a)*y-1
    return a, ap, d, dp, y, f


def residual(x, gi, gt, game):
    f = response(x,gi,gt,game)[-1]
    return x-np.exp(-np.logaddexp(0.,-game.tau[0]*f))


def state(x,gi,gt,game):
    _,_,d,_,_,f=response(x,gi,gt,game)
    return np.array([f,0.,game.r*d,d],float)


def velocity(q,gi,gt,game):
    q = np.asarray(q,dtype=float).reshape(2,2)
    p = policy(q,1,game)
    return (np.array(game.alpha)[:,None]*np.column_stack((p,1-p))*
            (targets(*p,gi,gt,game)-q)).ravel()


def jacobian(x,gi,gt,game):
    """For a self-consistent policy x only, in (in,no,tr,un) order."""
    a,ap,d,dp,y,_=response(x,gi,gt,game)
    u,v=game.tau[0]*x*(1-x),game.tau[1]*y*(1-y)
    b,c=game.r*y*ap*u,(1+game.r*a)*v
    ai,at=game.alpha
    return np.diag([ai*x,ai*(1-x),at*y,at*(1-y)]) @ np.array([
        [b-1,-b,c,-c],[0.,-1.,0.,0.],[game.r*dp*u,-game.r*dp*u,-1.,0.],
        [dp*u,-dp*u,0.,-1.]])


def factors(x,gi,gt,game):
    a,ap,_,dp,y,_=response(x,gi,gt,game)
    u,v=game.tau[0]*x*(1-x),game.tau[1]*y*(1-y)
    p=1-game.r*y*ap*u
    f=(1+game.r*a)*v*dp*u
    return p, p+f*(1-y-game.r*y), p+f*(1-game.r), y*(1-y)


def cubic(x,gi,gt,game):
    p,b,c,l=factors(x,gi,gt,game)
    z=x*game.alpha[0]/game.alpha[1]
    return np.array([1.,1+z*p,l+z*b,z*l*c])


def critical_ratio(x,gi,gt,game):
    """Return infinity for unconditional stability, None if C is nonpositive."""
    p,b,c,l=factors(x,gi,gt,game)
    if c<=0:
        return None
    if p>=0:
        return math.inf
    low,high=0.,-1/p
    for _ in range(90):
        z=(low+high)/2
        if (1+z*p)*(l+z*b)-z*l*c>0:
            low=z
        else:
            high=z
    return (low+high)/(2*x)


def payoff_sensitivity(x,gi,gt,game):
    """Implicit derivatives along a simple equilibrium branch at fixed speeds."""
    a,_,_,_,y,_=response(x,gi,gt,game)
    c=factors(x,gi,gt,game)[2]
    if c==0:
        raise ValueError("Singular root")
    z=1+(game.w-1)*x
    aw=x*sum(j*z**(j-1) for j in range(1,gi))/gi
    u,v=game.tau[0]*x*(1-x),game.tau[1]*y*(1-y)
    k=gi/gt
    dx=u*aw*(game.r*y-(1+game.r*a)*v*(1-game.r)*k*x)/c
    dy=-(1-game.r)*v*k*aw*(x+game.r*y*u*a)/c
    return dx,dy
