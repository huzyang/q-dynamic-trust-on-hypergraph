"""Sensitivity of the crossover and its two local derivatives at linearity."""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path
import sys
import numpy as np
from src.trust import Game
from src.equilibria import payoff_sensitivity
from src.composition import crossover
from experiments.sensitivity import equilibrium

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/composition'


def grid():
    for r, tau_i, tau_t in product((.4,.6,.8),(.5,1.5,3.),(1.,3.,6.,9.,15.)):
        threshold = crossover(r,tau_i)
        def eq(w):
            return equilibrium(4,4,Game(w,r,(tau_i,tau_t)))
        x,y = eq(1.)
        dx,dy = payoff_sensitivity(x,4,4,Game(1.,r,(tau_i,tau_t)))
        h = 1e-4
        d = (np.array(eq(1+h))-np.array(eq(1-h)))/(2*h)
        err = max(abs(d - [dx,dy]))
        if dx*(threshold-tau_t)<=0 or dy>=0 or err>1e-7:
            raise ArithmeticError((r,tau_i,tau_t,err))
        yield [r,tau_i,tau_t,threshold,x,y,dx,dy,*d,err]


def main():
    path = OUT/'threshold_grid.csv'
    OUT.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('r tau_i tau_t threshold x y dx_dw dy_dw dx_numeric dy_numeric max_error'.split())
        writer.writerows(grid())
    files = [path,Path(__file__).resolve(),ROOT/'experiments/sensitivity.py']
    files += [ROOT/'src'/n for n in ('trust.py','equilibria.py','composition.py')]
    meta = dict(stepsize=.0001,gi=4,gt=4,python=sys.version,numpy=np.__version__,
                sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT/'threshold_grid.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    main()
