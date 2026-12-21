"""Synchronous stochastic paths near two roots on degree-matched static graphs."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from src.trust import Game, Simulator, policy
from src.graph_drift import quartet_graph
from src.equilibria import state

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/quartets'
CERT = ROOT/'outputs/equilibria/certificate.json'
REPS, SEED, M = 48, 826733, 11
TIMES = (0, 1, 2, 4, 8, 12, 20, 30, 40)
RATIOS = (.7, 1.)
STEPS = (.002, .0005)
ROOTS = ('low', 'high')
FIELDS = 'x y abs_x sd_x sd_quartet W1_I W1_T'.split()


def read_root(key):
    row = json.loads(CERT.read_text())[{'low':0, 'high':2}[key]]
    return float(row['x'][0])


def metrics(q, g, game, xstar, base):
    p = policy(q, g.ni, game)
    inv = p[:, :g.ni]
    means = inv.mean(axis=1)
    blocks = inv.reshape(len(q), 4, -1).mean(axis=1)
    d = np.linalg.norm(q-base, axis=-1)
    return np.column_stack((means, p[:,g.ni:].mean(1), np.abs(means-xstar),
                            inv.std(1), blocks.std(1), d[:,:g.ni].mean(1), d[:,g.ni:].mean(1)))


def simulate(config):
    key, ratio, eps, fixed = config
    g = quartet_graph(M, fixed)
    game = Game(1.5, .8, (30., 1.), (ratio, 1.))
    sim = Simulator(g, game, eps)
    rng = np.random.default_rng([SEED, ROOTS.index(key), STEPS.index(eps)])
    xstar = read_root(key)
    base = np.repeat(state(xstar,4,4,game).reshape(2,2), g.ni, axis=0)
    q = np.broadcast_to(base, (REPS, g.n, 2)).copy()
    rows = []
    last = 0
    for t in TIMES:
        for _ in range(last,round(t/eps)):
            q = sim.step(q,rng.random((REPS,g.n)))
        last = round(t/eps)
        v = metrics(q,g,game,xstar,base)
        assert np.isfinite(v).all()
        rows.extend([key,ratio,eps,'fixed' if fixed else 'varied',t,r,*row]
                    for r,row in enumerate(v))
    print('done',config,flush=True)
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, header, rows):
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    configs = [(k,r,e,f) for e in STEPS for k in ROOTS for r in RATIOS for f in (True,False)]
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(simulate,configs))
    write(OUT/'paths.csv','root ratio eps graph time rep '+' '.join(FIELDS),
          (row for group in results for row in group))
    files = [ROOT/'src'/n for n in ('trust.py','equilibria.py','graph_drift.py')]
    files += [Path(__file__).resolve(),CERT,OUT/'paths.csv']
    meta = dict(seed=SEED, m=M, reps=REPS, times=TIMES, ratios=RATIOS, eps=STEPS,
                python=sys.version, numpy=np.__version__,
                sha256={str(p.relative_to(ROOT)):digest(p) for p in files})
    (OUT/'run.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    main()
