"""Recompute local spectra and integrate perturbed role distributions."""
import csv
import json
import sys
import hashlib
from pathlib import Path
import numpy as np
from src.equilibria import response, state, jacobian, critical_ratio, residual
from src.trust import Game, transport, policy
from experiments.certify import OUT, main as certify


def rows():
    return json.loads((OUT/'certificate.json').read_text())


def write(name, header, data):
    with (OUT/name).open('w', newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(data)


def spectrum(x,ratio):
    game=Game(1.5,.8,(30.,1.),(ratio,1.))
    eig=np.linalg.eigvals(jacobian(x,4,4,game))
    leading=eig[eig.real.argmax()]
    return [ratio,leading.real,abs(leading.imag),*eig.real,*eig.imag]


def perturb(x,ratio,steps):
    """Small displacement of both investor atoms plus within-role dispersion."""
    game=Game(1.5,.8,(30.,1.),(ratio,1.))
    qstar=state(x,4,4,game).reshape(2,2)
    center=np.repeat(qstar,2,axis=0)
    q0=center+1e-5*np.array([[1.5,0.],[.5,0.],[.5,0.],[-.5,0.]])
    q=transport(q0,2,[.5]*4,4,4,game,60.,steps)
    h=policy(q,2,game).reshape(len(q),2,2).mean(2)
    # W1 to a Dirac law is the average Euclidean distance.
    distance=np.linalg.norm(q-center,axis=-1).reshape(len(q),2,2).mean(2)
    return np.column_stack((h,distance,distance.sum(axis=1)))


def main():
    certify()
    roots=[float(r['x'][0]) for r in rows()]
    game=Game(1.5,.8,(30.,1.))
    critical=critical_ratio(roots[-1],4,4,game)
    print('critical',critical,'frequencies',spectrum(roots[-1],critical)[:3])
    grid=np.linspace(0,1,1001)
    write('response.csv','x y residual',zip(grid,response(grid,4,4,game)[4],residual(grid,4,4,game)))
    write('spectra.csv','root ratio real frequency re1 re2 re3 re4 im1 im2 im3 im4',
          ([j,*spectrum(x,i/1000)] for j,x in enumerate(roots,1) for i in range(100,1201)))
    results=[]
    diffs=[]
    for ratio in (.7,1.):
        q=perturb(roots[-1],ratio,6000)
        p=perturb(roots[-1],ratio,3000)
        diffs.append(float(abs(p-q[::2]).max()))
        print('ratio',ratio,'maximum change',diffs[-1],'W1 sum at 0,60',q[0,-1],q[-1,-1])
        results.extend([[ratio,j/100,*q[j]] for j in range(0,6001,10)])
    write('perturb.csv','ratio time x y W1_I W1_T distance',results)
    paths = [Path(p) for p in ['src/trust.py','src/equilibria.py','experiments/certify.py','experiments/stability.py']]
    paths.extend(OUT/name for name in ['response.csv','spectra.csv','perturb.csv','cover.csv'])
    paths.append(OUT/'certificate.json')
    info=dict(numpy=np.__version__,python=sys.version,ratio=critical,rk4_max_abs_change=max(diffs),
              sha256={str(p.relative_to(OUT.parents[1]) if p.is_absolute() else p):
                      hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (OUT/'run.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    main()
