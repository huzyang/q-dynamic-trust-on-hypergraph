"""Follow-ups chosen after the factorial experiment. New random streams."""
import json
import sys
import numpy as np
from experiments.composition import OUT, ROOT, R, TAUI, graph, write, digest
from src.composition import crossover
from src.trust import transport, policy, Game, Simulator
from experiments.sensitivity import equilibrium

SEED=874320
REPS=48
CASES={'peak':('equal4',crossover(R,TAUI),(.6,1.,1.4),32),
       'delay':('local3',6.,(.8,1.2),128)}


def run(key,eps):
    name,tau,ws,horizon=CASES[key]
    steps=round(horizon/eps)
    g=graph(name)
    rng=np.random.default_rng([SEED,list(CASES).index(key),steps])
    sims=[Simulator(g,Game(w,R,(TAUI,tau)),eps) for w in ws]
    qs=[np.zeros((REPS,g.n,2)) for _ in ws]
    times=[32] if key=='peak' else [32,64,128]
    averages={end:np.zeros((len(ws),REPS,2)) for end in times}
    count=round(8/eps)
    for step in range(1,steps+1):
        draw=rng.random((REPS,g.n))
        for j,sim in enumerate(sims):
            qs[j]=sim.step(qs[j],draw)
            for end in times:
                if round(end/eps)-count < step <= round(end/eps):
                    p=policy(qs[j],g.ni,sim.game)
                    averages[end][j,:,0]+=p[:,:g.ni].mean(axis=1)/count
                    averages[end][j,:,1]+=p[:,g.ni:].mean(axis=1)/count
    for j,sim in enumerate(sims):
        ode=transport(np.zeros((2,2)),1,[1.,1.],g.gi,g.gt,sim.game,horizon,steps*2)
        h=policy(ode[::2],1,sim.game)
        star=equilibrium(g.gi,g.gt,sim.game)
        for end in times:
            loc=round(end/eps)
            ref=h[loc-count+1:loc+1].mean(0)
            for rep,(x,y) in enumerate(averages[end][j]):
                yield key,eps,end,ws[j],rep,x,y,*ref,*star


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data=[]
    changes=[]
    for key,eps in [('peak',.02),('peak',.005),('delay',.02)]:
        print(key,eps,flush=True)
        rows=list(run(key,eps))
        data.extend(rows)
        for end in sorted({r[2] for r in rows}):
            def sample(w):
                sub=sorted([r for r in rows if r[2]==end and r[3]==w],key=lambda r:r[4])
                assert [r[4] for r in sub]==list(range(REPS))
                return np.array([r[5:] for r in sub])
            for w,base in ([(.6,1.),(1.4,1.)] if key=='peak' else [(1.2,.8)]):
                v=sample(w)-sample(base)
                changes.append([key,eps,end,w,base,*v.mean(0),*(v[:,:2].std(0,ddof=1)/np.sqrt(REPS))])
    write(OUT/'checks.csv','case eps end w rep x y ode_x ode_y star_x star_y',data)
    write(OUT/'checks_summary.csv','case eps end w base dx dy ode_dx ode_dy star_dx star_dy se_dx se_dy',changes)
    files=[ROOT/'experiments'/f for f in ['composition.py','composition_checks.py','composition_summary.py','sensitivity.py']]
    files.extend([ROOT/'src/trust.py',ROOT/'src/composition.py',OUT/'checks.csv',OUT/'checks_summary.csv'])
    meta=dict(seed=SEED,reps=REPS,cases=CASES,numpy=np.__version__,python=sys.version,
              sha256={str(p.relative_to(ROOT)):digest(p) for p in files})
    (OUT/'checks.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    main()
