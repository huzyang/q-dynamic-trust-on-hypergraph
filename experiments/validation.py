"""Validate role distributions under separate population and degree controls."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from src.trust import Game, Simulator, policy, transport
from src.validation import cyclic_graph, two_atom_w1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs'/'validation'
SEED, RUNS, H = 724023, 48, 4
LEVELS = (17, 51, 153)
DEGREES = (4, 8, 16)
STEP = 160
SPREAD = {0:(0,0), 1:(1,1), 2:(1,0), 3:(0,1)}
# Same initial mean policies (1/2) in both treatments, different Q dispersion.
ATOMS = np.array([[-np.log(9)/4, 0.], [np.log(9)/4, 0.],
                  [-np.log(3), 0.], [np.log(3), 0.]])
WEIGHTS = np.full(4, .5)


def design():
    # 3 x 3 full crossing at the main setting; independent parameter checks at m=51.
    for m in LEVELS:
        for k in DEGREES:
            yield m,k,3.,1,STEP
    for w in (.5,1.,3.):
        for spread in SPREAD:
            if not (spread == 1 and w == 3.):
                yield 51,16,w,spread,STEP
    for steps in (40,640):
        for spread in (0,1):
            yield 51,16,3.,spread,steps


def reference(w, spread):
    game = Game(w,.8,(4.,1.))
    atoms = ATOMS*np.repeat(SPREAD[spread], 2)[:, None]
    solutions = [transport(atoms,2,WEIGHTS,2,1,game,H,s) for s in (1280,2560)]
    err = float(np.max(np.abs(solutions[0]-solutions[1][::2])))
    if err >= 1e-9:
        raise ArithmeticError(err)
    return game, solutions[1], err


def simulate(config, game, ref):
    m,k,w,spread,steps = config
    graph = cyclic_graph(m,k)
    sim = Simulator(graph, game, H/steps)
    # Paired initial labels for all settings at fixed M.
    labels = np.random.default_rng([SEED, m, 0]).integers(0, 2, (RUNS,graph.n))
    labels[:,graph.ni:] += 2
    rng = np.random.default_rng([SEED, m, 1, steps])
    q = ref[0, labels]
    for n in range(steps+1):
        if n % (steps//8) == 0:
            target = ref[n*(len(ref)-1)//steps]
            h = policy(q,graph.ni,game)
            p = policy(target,2,game)
            for role,sl,a in [('I',slice(None,graph.ni),0),('T',slice(graph.ni,None),2)]:
                ids = labels[:,sl]
                qt = q[:,sl]
                pair = target[a:a+2]
                frac = (ids==a).mean(axis=1)
                avg = h[:,sl].mean(axis=1)
                mean_ref = p[a:a+2].mean()
                w_pop = two_atom_w1(qt,pair,.5)
                w_sample = two_atom_w1(qt,pair,frac)
                w_init = abs(frac-.5)*np.linalg.norm(pair[0]-pair[1])
                cost = np.linalg.norm(qt-target[ids],axis=-1)
                if (np.any(w_sample > cost.mean(axis=1)+1e-11)
                        or np.any(abs(w_pop-w_init)>w_sample+1e-11)):
                    raise ArithmeticError("Transport check failed")
                for r in range(RUNS):
                    yield [m,k,w,int(spread),steps,n*H/steps,role,r,avg[r],mean_ref,
                           frac[r],w_pop[r],w_sample[r],w_init[r],np.mean(cost[r]**2)]
        if n < steps:
            q = sim.step(q,rng.random(labels.shape))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    refs = {}
    with (OUT/'paths.csv').open('w', newline='') as f:
        writer=csv.writer(f)
        writer.writerow('M k w spread steps time role rep policy ref first_mass W1 Wsample Wweight mse'.split())
        for cfg in design():
            key = cfg[2:4]
            if key not in refs:
                refs[key] = reference(*key)
            game,ref,err = refs[key]
            writer.writerows(simulate(cfg,game,ref))
            print('done',cfg,flush=True)
    with (OUT/'atoms.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('w spread time atom qplus qminus'.split())
        for (w,spread),(_,ref,_) in refs.items():
            for n,qt in enumerate(ref[::320]):
                for j,q in enumerate(qt):
                    writer.writerow([w,int(spread),n/2,j,*q])
    files = [Path(__file__).resolve(), ROOT/'src/trust.py', ROOT/'src/validation.py',
             OUT/'paths.csv', OUT/'atoms.csv']
    meta = dict(seed=SEED, horizon=H, runs=RUNS, config=list(design()), spread_codes=SPREAD,
                r=.8,tau=[4,1],alpha=[1,1], group=[2,1],atoms=ATOMS.tolist(),
                weights=WEIGHTS.tolist(), max_rk4_change=max(r[-1] for r in refs.values()),
                python=sys.version, numpy=np.__version__,
                sha256={str(p.relative_to(ROOT)):digest(p) for p in files})
    (OUT/'run.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    main()
