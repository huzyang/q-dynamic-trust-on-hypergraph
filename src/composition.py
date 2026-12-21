"""Regular cyclic designs with role counts and role degrees specified separately."""
from math import gcd
from numbers import Integral
import numpy as np
from src.trust import Graph


def composition_graph(ni,nt,gi,gt,edges):
    """Partition each role into one numbered class per within-edge slot.

    Each offset l selects one copy inside each class. The common base index j
    then traverses that copy. Check the sufficient no-repeated-pair condition.
    """
    if not all(isinstance(x,Integral) and x>0 for x in (ni,nt,gi,gt,edges)):
        raise ValueError('Positive integers required')
    if ni%gi or nt%gt or edges%(ni//gi) or edges%(nt//gt):
        raise ValueError('Incompatible partition or degrees')
    sizes=[ni//gi]*gi+[nt//gt]*gt
    d=gcd(sizes[0],sizes[-1])
    h=edges//d
    if any(d//gcd(d,step)<h for step in range(1,gi+gt)):
        raise ValueError('Cannot guarantee distinct vertex pairs')
    j,l=np.indices((d,h)).reshape(2,-1)
    cols=[]
    start=0
    for s,size in enumerate(sizes):
        cols.append(start+(l%(size//d))*d+(j+s*l)%d)
        start+=size
    return Graph(ni,nt,gi,np.column_stack(cols))


def crossover(r,tau_i):
    """Critical value of (gI/gT)*tau_T at w=1 and tau_I>0."""
    from math import exp
    if not 0 < r < 1 or not 0 < tau_i < float('inf'):
        raise ValueError('Require 0 < r < 1 and finite positive tau_i')
    lo,hi=0.,1.
    for _ in range(64):
        t=(lo+hi)/2
        if t/(1+exp(-t))<r/(1+r):
            lo=t
        else:
            hi=t
    y=1/(1+exp(t))
    return t*(1+exp(tau_i*(1-(1+r)*y)))/(1-r)
