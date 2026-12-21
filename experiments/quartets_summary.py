"""Paired stochastic diagnostics and finite-difference verification of graph spectra."""
import csv
import json
from itertools import product
from pathlib import Path
import numpy as np
from src.equilibria import factors, jacobian, state
from src.network_stability import graph_velocity, graph_jacobian
from src.graph_drift import quartet_graph
from src.trust import Game
from experiments.quartets import (OUT, ROOT, M, TIMES, ROOTS, STEPS, RATIOS, FIELDS,
                                  REPS, read_root, write, digest)


def load():
    meta = json.loads((OUT/'run.json').read_text())
    for path, h in meta['sha256'].items():
        if digest(ROOT/path) != h:
            raise ValueError('Hash mismatch: '+path)
    with (OUT/'paths.csv').open() as f:
        records = list(csv.DictReader(f))
    data = {(v['root'],float(v['ratio']),float(v['eps']),v['graph'],int(v['time']),int(v['rep'])):
            [float(v[k]) for k in FIELDS] for v in records}
    assert len(records) == len(data)
    assert set(data) == set(product(ROOTS,RATIOS,STEPS,('fixed','varied'),TIMES,range(REPS)))
    out = {}
    for k in product(ROOTS,RATIOS,STEPS,('fixed','varied'),TIMES):
        samples = np.array([data[k+(r,)] for r in range(REPS)])
        assert np.isfinite(samples).all()
        assert np.all((samples[:,:2]>=0)&(samples[:,:2]<=1))
        assert np.all(samples[:,2:]>=0)
        if k[-1]==0:
            assert np.max(samples[:,2:]) < 1e-14
        out[k] = samples
    return out


def stats(a):
    return [*a.mean(0),*(a.std(axis=0,ddof=1)/np.sqrt(REPS))]


def summary(data):
    for key,r,e,t in product(ROOTS,RATIOS,STEPS,TIMES):
        f = data[key,r,e,'fixed',t]
        v = data[key,r,e,'varied',t]
        for label, a in [('fixed',f),('varied',v),('fixed-varied',f-v)]:
            yield [key,r,e,t,label,*stats(a)]
    for key,e,t,graph in product(ROOTS,STEPS,TIMES,('fixed','varied')):
        d = data[key,1.,e,graph,t]-data[key,.7,e,graph,t]
        yield [key,'1-0.7',e,t,graph,*stats(d)]


def check_spectrum(key,ratio,fixed):
    g = quartet_graph(M,fixed)
    game = Game(1.5,.8,(30.,1.),(ratio,1.))
    x = read_root(key)
    qstar = np.repeat(state(x,4,4,game).reshape(2,2), g.ni, axis=0).ravel()
    fun = lambda q: graph_velocity(q,g,game)
    residual = abs(fun(qstar)).max()
    j = graph_jacobian(x,g,game)
    h = 1e-6
    numerical = np.column_stack([(fun(qstar+d)-fun(qstar-d))/(2*h)
                                 for d in h*np.eye(len(qstar))])
    mismatch = abs(j-numerical).max()
    spec = np.linalg.eigvals(j)
    homogeneous = np.linalg.eigvals(jacobian(x,4,4,game)).real.max()
    p = factors(x,4,4,game)[0]
    transverse = -ratio*x*(p if fixed else 1.)
    predicted = max(homogeneous,transverse)
    full = spec.real.max()
    num = np.linalg.eigvals(numerical).real.max()
    assert residual < 1e-12 and mismatch < 1e-8 and abs(full-predicted) < 1e-10
    assert abs(num-predicted)<1e-7
    return [key,ratio,'fixed' if fixed else 'varied',residual,mismatch,homogeneous,
            transverse,full,num,(spec.real>1e-8).sum()]


def main():
    data = load()
    header = 'root ratio eps time graph '+' '.join(FIELDS+['se_'+k for k in FIELDS])
    write(OUT/'summary.csv',header,summary(data))
    write(OUT/'spectra.csv','root ratio graph residual J_diff homogeneous investor_mode full numerical positive',
          (check_spectrum(*k) for k in product(ROOTS,RATIOS,(True,False))))
    files = [OUT/n for n in ('run.json','summary.csv','spectra.csv')]
    files.extend([Path(__file__).resolve(),ROOT/'src/network_stability.py'])
    meta = {str(f.relative_to(ROOT)):digest(f) for f in files}
    (OUT/'analysis.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    main()
