"""Run from repository root: python3 -B -m experiments.overlap"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from src.trust import Game, Simulator, partner_graph, transport, policy

OUT = Path(__file__).resolve().parents[1]/'outputs'/'overlap'
SEED, REPS, H = 918273, 64, 2
GAME = Game(3., .8, (4., 1.))
SIZES, STEPS = [4, 16, 32], [20, 80, 320]
Q0 = np.array([[-np.log(9)/4, 0.], [np.log(9)/4, 0.], [0., 0.]])
W = np.array([.5, .5, 1.])


def run(m, steps, ref):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, m, steps]))
    atoms = np.full((REPS, 3*m), 2)
    atoms[:, :2*m] = rng.integers(0, 2, (REPS, 2*m))
    sims = [Simulator(partner_graph(m, k), GAME, H/steps) for k in [True, False]]
    qs = [Q0[atoms] for _ in sims]
    for n in range(steps+1):
        if n % (steps//4) == 0:
            target = ref[n*(len(ref)-1)//steps]
            p = policy(target, 2, GAME)
            x, y = W[:2] @ p[:2], p[2]
            for name, q in zip(['fixed', 'rotating'], qs):
                h = policy(q, 2*m, GAME)
                mse = ((q-target[atoms])**2).sum(axis=-1)
                values = np.column_stack([mse[:, :2*m].mean(1), mse[:, 2*m:].mean(1),
                                          h[:, :2*m].mean(1), h[:, 2*m:].mean(1)])
                for rep, row in enumerate(values):
                    yield [m, H/steps, name, n*H/steps, rep, *row, x, y]
        if n < steps:
            u = rng.random(atoms.shape)
            qs = [sim.step(q, u) for sim, q in zip(sims, qs)]


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    ref = transport(Q0, 2, W, 2, 1, GAME, H, 1280)
    coarse = transport(Q0, 2, W, 2, 1, GAME, H, 640)
    error = float(abs(ref[::2]-coarse).max())
    assert error < 1e-9
    with (OUT/'paths.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['M','eps','family','time','rep','mse_i','mse_t','x','y','x_ref','y_ref'])
        for m in SIZES:
            for steps in STEPS:
                writer.writerows(run(m, steps, ref))
    files = [Path(__file__), Path('src/trust.py'), OUT/'paths.csv']
    meta = dict(seed=SEED, reps=REPS, horizon=H, initial_atoms=Q0.tolist(), weights=W.tolist(),
                game=vars(GAME), sizes=SIZES, steps=STEPS, rk4_max_change=error,
                numpy=np.__version__, python=sys.version, sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT/'run.json').write_text(json.dumps(meta, indent=2)+'\n')
