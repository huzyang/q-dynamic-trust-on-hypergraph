"""Independent random layers of fixed-composition groups, frozen before play.

This experiment concerns the exact conditional-drift ODE. Each replicate builds
one sequence of partitions. The smaller graphs are prefixes of the larger ones.
"""
from pathlib import Path
import hashlib
import json
import sys
import csv
import numpy as np
from src.graph_drift import contacts
from src.network_stability import graph_jacobian
from src.equilibria import factors, jacobian, response
from src.trust import Game, Graph

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/ensemble'
CERT = ROOT/'outputs/equilibria/certificate.json'
GAME = Game(1.5,.8,(30.,1.),(.7,1.))
NROLE, SEED, REPS = 44, 1947631, 100
DEGREES = (4,6,8,10,12,16,24)
HOLDOUT = Game(1.5,.8,(30.,1.),(.84,1.))
NEW_SEED = 7340610
NEW_DEGREES = (6,8,10)


def unequal_graphs(rep):
    """Two random partitions of the investors, three of the trustees, per block."""
    rng = np.random.default_rng([NEW_SEED,rep])
    edges = []
    seen = set()
    for k in range(2,max(NEW_DEGREES)+1,2):
        while True:
            inv = np.vstack([rng.permutation(48).reshape(-1,4) for _ in range(2)])
            tr = np.vstack([rng.permutation(32).reshape(-1,4) for _ in range(3)])
            rng.shuffle(tr,axis=0)
            block = [tuple(row) for row in np.column_stack(
                (np.sort(inv,axis=1),48+np.sort(tr,axis=1)))]
            if len(set(block)) == len(block) and seen.isdisjoint(block):
                break
        edges.extend(block)
        seen.update(block)
        if k in NEW_DEGREES:
            yield k, Graph(48,32,4,edges)



def frozen_graphs(rep):
    rng = np.random.default_rng([SEED,rep])
    rows = []
    seen = set()
    for k in range(1,max(DEGREES)+1):
        while True:
            # Match two independent partitions by row. Reject a whole layer
            # if it repeats a previous edge. No outcome-dependent exclusions.
            inv, tr = [np.sort(rng.permutation(NROLE).reshape(-1,4),axis=1) for _ in range(2)]
            layer = [tuple(x) for x in np.column_stack((inv,NROLE+tr))]
            if seen.isdisjoint(layer):
                break
        rows.extend(layer)
        seen.update(layer)
        if k in DEGREES:
            yield k, Graph(NROLE,NROLE,4,rows)


def mean_zero(n):
    """Orthonormal Helmert contrasts, one column per centered dimension."""
    i,j = np.indices((n,n-1))
    return np.where(i<=j,1.,np.where(i==j+1,-j-1.,0.))/np.sqrt((j+1.)*(j+2.))


def scores(g,x,game):
    w,u,v = contacts(g)
    p,_,c,_ = factors(x,g.gi,g.gt,game)
    basis = mean_zero(g.ni)
    block = np.eye(g.ni)-(1-p)*w
    augmented = block+(c-p)*(u@v)
    lo = np.linalg.eigvalsh(basis.T@block@basis)[0]
    hi = np.linalg.eigvalsh(basis.T@augmented@basis)[0]
    spectrum = np.linalg.eigvals(graph_jacobian(x,g,game))
    leading = spectrum[spectrum.real.argmax()]
    if np.sign(hi) != -np.sign(leading.real):
        raise ArithmeticError('Sign mismatch between full and reduced tests')
    if min(abs(hi),abs(leading.real))<1e-9 or hi+1e-10<lo:
        raise ArithmeticError('Unresolved margin')
    return lo,hi,leading.real,abs(leading.imag)


def write(name,fields,rows):
    with (OUT/name).open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    x = float(json.loads(CERT.read_text())[2]['x'][0])
    if GAME.r < (1+GAME.r)*response(x,4,4,GAME)[4]:
        raise ArithmeticError('Feedback sign assumption fails')
    graphs,rows,summary,meta = [],[],[],{}
    designs = [('balanced',GAME,SEED,DEGREES,frozen_graphs,11),
               ('unequal',HOLDOUT,NEW_SEED,NEW_DEGREES,unequal_graphs,24)]
    for name,game,seed,degrees,build,block_size in designs:
        hz = np.linalg.eigvals(jacobian(x,4,4,game)).real.max()
        if hz>=0:
            raise ArithmeticError('Homogeneous root unstable')
        for rep in range(REPS):
            for k,g in build(rep):
                if k==max(degrees):
                    graphs.extend([name,rep,idx//block_size+1,*e] for idx,e in enumerate(g.edges))
                rows.append([name,k,int(g.degree[-1]),rep,g.overlap().max(),*scores(g,x,game)])
        for k in degrees:
            values = np.array([r[4:] for r in rows if r[0]==name and r[1]==k])
            chi,lo,hi,abscissa,freq = values.T
            summary.append([name,k,len(lo),sum(lo>0),sum(hi>0),sum(abscissa<0),sum(abscissa>0),
                            np.median(chi),np.median(abscissa),min(abs(abscissa)),min(abs(hi))])
        meta[name] = dict(seed=seed, degrees=degrees, alpha=game.alpha,
                          role_sizes=[g.ni,g.nt],homogeneous=hz)
    write('layers.csv','design rep block I1 I2 I3 I4 T1 T2 T3 T4',graphs)
    write('spectra.csv','design degree kT rep chi margin augmented abscissa frequency',rows)
    write('summary.csv','design degree graphs sufficient_stable augmented_stable stable unstable median_chi median_real min_abs_real min_abs_augmented',summary)
    files=[Path(__file__).resolve(),CERT]
    files += [ROOT/'src'/n for n in ('trust.py','equilibria.py','network_stability.py','graph_drift.py')]
    files += [OUT/n for n in ('layers.csv','spectra.csv','summary.csv')]
    meta.update(reps=REPS,python=sys.version,numpy=np.__version__,
                sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT/'ensemble.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    main()
