"""Size and composition controls. Run from the repository root as a module."""
from pathlib import Path
from math import gcd
import csv
import json
import hashlib
import sys
import time
import numpy as np
from src.trust import Game, Simulator, policy, transport
from src.composition import composition_graph, crossover
from src.equilibria import payoff_sensitivity, residual
from experiments.sensitivity import equilibrium

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'/'composition'
N=264
DESIGN={'equal1':(1,1,132),'equal2':(2,2,132),'equal3':(3,3,132),'equal4':(4,4,132),
        'local1':(1,3,132),'local3':(3,1,132),'global1':(2,2,88),'global2':(2,2,176)}
SEED,REPS=874319,32
R,TAUI=.6,1.5
TAUT=(.5,3.,6.)
W=(.8,1.,1.2)
H,STEPS=32,1600
EPS=H/STEPS


def graph(name):
    gi,gt,ni=DESIGN[name]
    return composition_graph(ni,N-ni,gi,gt,8*N//(gi+gt))


def generate(name,tau):
    g=graph(name)
    seed=[SEED,list(DESIGN).index(name),TAUT.index(tau)]
    sims=[Simulator(g,Game(w,R,(TAUI,tau)),EPS) for w in W]
    qs=[np.zeros((REPS,g.n,2)) for _ in W]
    rng=np.random.default_rng(seed)
    avg=np.zeros((len(W),REPS,2))
    for step in range(1,STEPS+1):
        u=rng.random((REPS,g.n))
        for j,sim in enumerate(sims):
            qs[j]=sim.step(qs[j],u)
            if step>STEPS*3//4:
                p=policy(qs[j],g.ni,sim.game)
                avg[j,:,0]+=p[:,:g.ni].mean(1)
                avg[j,:,1]+=p[:,g.ni:].mean(1)
    avg/=STEPS//4
    for j,sim in enumerate(sims):
        if g.gi==1 and not np.array_equal(avg[j],avg[0]):
            raise ArithmeticError('nonlinear effect with only one investor')
        for rep,(x,y) in enumerate(avg[j]):
            yield name,tau,W[j],rep,x,y


def reference(gi,gt,tau,w):
    gm=Game(w,R,(TAUI,tau))
    x,y=equilibrium(gi,gt,gm)
    if abs(residual(x,gi,gt,gm))>1e-12:
        raise ArithmeticError('root residual')
    dx,dy=payoff_sensitivity(x,gi,gt,gm)
    def solve(steps):
        q=transport(np.zeros((2,2)),1,[1.,1.],gi,gt,gm,H,steps)
        return policy(q[::steps//STEPS],1,gm)
    base=solve(STEPS*2)
    fine=solve(STEPS*4)
    diff=abs(base-fine).max()
    return gi,gt,tau,w,x,y,dx,dy,*fine[3*STEPS//4+1:].mean(0),diff


def write(path,names,rows):
    with path.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(names.split())
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    def designs():
        for name in DESIGN:
            g=graph(name)
            yield (name,g.gi,g.gt,g.ni,g.nt,len(g.edges),g.degree[0],g.degree[-1],
                   gcd(g.ni//g.gi,g.nt//g.gt),g.overlap().max())
    write(OUT/'graphs.csv','name gi gt ni nt L ki kt d chi',designs())
    start=time.perf_counter()
    def runs():
        for name in DESIGN:
            for tau in TAUT:
                yield from generate(name,tau)
                print(name,tau,round(time.perf_counter()-start,1),flush=True)
    write(OUT/'runs.csv','name tau w rep x y',runs())
    unique=sorted({(m,n) for m,n,_ in DESIGN.values()})
    write(OUT/'reference.csv','gi gt tau w x_star y_star dx_dw dy_dw x_window y_window grid_diff',
          (reference(m,n,tau,w) for m,n in unique for tau in TAUT for w in W))
    files=[Path(__file__).resolve(), ROOT/'src/trust.py',ROOT/'src/equilibria.py',ROOT/'src/composition.py',
           ROOT/'experiments/sensitivity.py',OUT/'graphs.csv',OUT/'runs.csv',OUT/'reference.csv']
    meta=dict(seed=SEED,reps=REPS,design=DESIGN,tau_i=TAUI,tau_t=TAUT,r=R,w=W,horizon=H,
              steps=STEPS,threshold=crossover(R,TAUI),python=sys.version,numpy=np.__version__,
              sha256={str(p.relative_to(ROOT)):digest(p) for p in files})
    (OUT/'run.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    main()
