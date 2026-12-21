"""Balanced cross-role designs and the exact conditional drift on a fixed graph."""
import numpy as np
from src.trust import Graph


def quartet_graph(m, fixed):
    """Eight classes indexed by Z_m. Slopes 4 through 7 belong to trustees."""
    if m < 11 or any(m % a == 0 for a in (2, 3, 5, 7)):
        raise ValueError('Use a modulus >= 11 coprime to all slope differences')
    j, l = np.indices((m, m)).reshape(2, -1)
    return Graph(4*m, 4*m, 4, np.column_stack([
        a*m+(j+(0 if fixed and a < 4 else a)*l) % m for a in range(8)]))


def contacts(g):
    """Normalized investor-investor, investor-trustee, trustee-investor contacts."""
    inc = np.zeros((g.n, len(g.edges)))
    inc[g.edges, np.arange(len(g.edges))[:, None]] = 1
    ii, tt = inc[:g.ni], inc[g.ni:]
    if g.gi == 1:
        w = np.zeros((g.ni,g.ni))
    else:
        w = (ii @ ii.T/g.degree[0]-np.eye(g.ni))/(g.gi-1)
    ct = ii @ tt.T
    return w, ct/(g.degree[0]*g.gt), ct.T/(g.degree[-1]*g.gi)
