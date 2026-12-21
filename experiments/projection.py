"""Conditional drift and finite one-step means by exhaustive joint action sums."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import hashlib
import sys
import numpy as np
from src.trust import Game, Graph, Simulator, policy
from src.network_stability import graph_velocity
from src.graph_drift import contacts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/projection'


def parity(d):
    return Graph(4,2,2,[[i,2+j,4+(i^j^d)] for i,j in product(range(2),repeat=2)])


def trustee_partitions(d):
    # For each investor pair the partition of the trustees may change.
    edges = []
    for i in range(2):
        pairs = [(4,5),(6,7)] if i == 0 or d == 0 else [(4,6),(5,7)]
        edges.extend([[2*i,2*i+1,a,b] for a,b in pairs])
    return Graph(4,4,2,edges)


def exact_rewards(g,w,prob):
    """Average over all actions of the other vertices, forcing each focal choice."""
    r = F(4,5)
    pay = [[F(0),F(0)] for _ in prob]
    for act in product((0,1),repeat=g.n):
        mass = F(1)
        for p,a in zip(prob,act):
            mass *= p if a else 1-p
        for ids in g.edges:
            investors = [int(i) for i in ids[:g.gi]]
            trustees = [int(i) for i in ids[g.gi:]]
            n = sum(act[i] for i in investors)
            y = F(sum(act[i] for i in trustees),g.gt)
            value = sum((F(w)**i for i in range(n)),F(0))
            for i in investors+trustees:
                a = act[i]
                if i < g.ni:
                    reward = y*(1+r*value/n)-1 if a else F(0)
                else:
                    reward = value*(r if a else 1)/g.gt
                pay[i][1-a] += reward*mass/(prob[i] if a else 1-prob[i])/int(g.degree[i])
    return pay


def one_step(g,w,eps):
    prob = [F(9,10),F(1,10)]*2+[F(3,4),F(1,4)]
    game = Game(w,.8,(4.,1.))
    q = np.zeros((6,2))
    q[:,0] = [np.log(9)/4,-np.log(9)/4]*2+[np.log(3),-np.log(3)]
    p = policy(q,g.ni,game)
    np.testing.assert_allclose(p,list(map(float,prob)),atol=1e-15,rtol=0)
    reward = exact_rewards(g,w,prob)
    drift = (np.array(reward,dtype=float)-q)*np.column_stack((p,1-p))
    np.testing.assert_allclose(drift.ravel(),graph_velocity(q,g,game),atol=2e-15,rtol=0)
    slopes = p*(1-p)*(drift[:,0]-drift[:,1])*np.array([4]*4+[1]*2)
    actions = np.array(list(product((False,True),repeat=6)))
    mass = np.where(actions,p,1-p).prod(1)
    q1 = Simulator(g,game,eps).step(np.broadcast_to(q,(64,6,2)),(~actions).astype(float))
    scaled = mass@((policy(q1,4,game)-p)/eps)
    assert abs(mass.sum()-1)<1e-14
    return dict(conditional=[[str(v) for v in row] for row in reward],
                derivative=[slopes[:4].mean(),slopes[4:].mean()],
                finite_step=[scaled[:4].mean(),scaled[4:].mean()])


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    graphs = [parity(0),parity(1)]
    for a,b in zip(contacts(graphs[0]),contacts(graphs[1])):
        np.testing.assert_array_equal(a,b)
    data = []
    for w in (1,3,6):
        for eps in (.01,.001,.0001):
            rows = [one_step(g,w,eps) for g in graphs]
            x,y = np.subtract(rows[0]['derivative'],rows[1]['derivative'])
            np.testing.assert_allclose([x,y],[(w-1)*.01152,(w-1)*.027],atol=5e-15,rtol=0)
            data.append(dict(w=w,eps=eps,even=rows[0],odd=rows[1]))
    paths = [Path(__file__).resolve(),*[ROOT/'src'/n for n in
                                        ('trust.py','graph_drift.py','network_stability.py','equilibria.py')]]
    out = dict(python=sys.version,numpy=np.__version__,cases=data,
               sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (OUT/'enumeration.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__ == '__main__':
    main()
