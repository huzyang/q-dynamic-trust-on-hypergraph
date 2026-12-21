"""Targeted follow-up with the same heterogeneous initial array on both graphs."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
import sys
from pathlib import Path
import numpy as np
from experiments.quartets import ROOT, M, REPS, TIMES, STEPS, digest, write
from experiments.certify import iv
from src.graph_drift import quartet_graph
from src.network_stability import graph_velocity
from src.trust import Game, Simulator, policy, transport

OUT = ROOT/'outputs/polarized'
GAME = Game(1.5,.8,(30.,1.),(.7,1.))
SEED = 826734
K = 5
FIELDS = 'x y sd_x q_error_graph q_error_transport'.split()


def box_checks():
    """Enclose the images of the four extreme faces and bound beta from above."""
    def a(x):
        return (
            1+(1+x/2)+(1+x/2)*(1+x/2)+(1+x/2)*(1+x/2)*(1+x/2))/4
    def investor(x,y):
        return iv(1)/(1+(-30*((1+iv('.8')*a(x))*y-1)).exp())
    lo,hi = iv('.05'),iv('.96')
    bounds = dict(low_max=investor(lo,iv('.49')),high_min=investor(hi,iv('.43')),
                  y_min=iv(1)/(1+((2*a(iv(1))+lo*a(lo))/15).exp()),
                  y_max=iv(1)/(1+(hi*a(hi)/40).exp()),
                  beta_max=iv('.8')*iv('.49')*30*lo*iv(43)/32)
    assert bounds['low_max'].hi < lo.lo and bounds['high_min'].lo > hi.hi
    assert bounds['y_min'].lo > iv('.43').lo and bounds['y_max'].hi < iv('.49').lo
    assert bounds['beta_max'].hi < 1
    return {k:v.pair() for k,v in bounds.items()}


def initial(k):
    """Solve for trustee policy, with k of M quartets on the upper branch."""
    def a(x):
        z = 1+x/2
        return (1+z+z*z+z*z*z)/4
    def investor(x,y):
        return 1/(1+np.exp(-30*((1+.8*a(x))*y-1)))
    def branch(left,right,y):
        for _ in range(60):
            mid = (left+right)/2
            if mid < investor(mid,y):
                left = mid
            else:
                right = mid
        return (left+right)/2
    if not 1/8 <= k/M <= 2/3:
        raise ValueError('Outside certified range')
    left,right = .43,.49
    for _ in range(60):
        y = (left+right)/2
        x0,x1 = branch(0.,.05,y),branch(.96,1.,y)
        d = ((M-k)*x0*a(x0)+k*x1*a(x1))/M
        if y < 1/(1+np.exp(.2*d)):
            left = y
        else:
            right = y
    x = np.tile(np.where(np.arange(M)<k,x1,x0),4)
    q = np.zeros((8*M,2))
    q[:4*M,0] = (1+.8*a(x))*y-1
    q[4*M:] = [.8*d,d]
    return q,(x0,x1,y)


def integrate(g,q0,substeps):
    f = lambda q: graph_velocity(q,g,GAME)
    q = q0.ravel().copy()
    out = [q.copy()]
    h = 1/substeps
    for n in range(1,TIMES[-1]*substeps+1):
        a = f(q)
        b = f(q+h*a/2)
        c = f(q+h*b/2)
        d = f(q+h*c)
        q += h*(a+2*b+2*c+d)/6
        if n in [t*substeps for t in TIMES]:
            out.append(q.copy())
    return np.array(out).reshape(len(TIMES),g.n,2)


def simulate(config):
    fixed,eps,ref,mf = config
    g = quartet_graph(M,fixed)
    sim = Simulator(g,GAME,eps)
    q = np.broadcast_to(ref[0], (REPS,g.n,2)).copy()
    rng = np.random.default_rng([SEED,STEPS.index(eps)])
    rows = []
    last = 0
    for i,t in enumerate(TIMES):
        for _ in range(last, round(t/eps)):
            q = sim.step(q,rng.random((REPS,g.n)))
        last = round(t/eps)
        p = policy(q,g.ni,GAME)
        v = np.column_stack((p[:,:g.ni].mean(1),p[:,g.ni:].mean(1),p[:,:g.ni].std(1),
                             ((q-ref[i])**2).sum(2).mean(1)**.5,
                             ((q-mf[i])**2).sum(2).mean(1)**.5))
        assert np.isfinite(v).all()
        rows.extend(['fixed' if fixed else 'varied',eps,t,r,*row] for r,row in enumerate(v))
    print('done',fixed,eps,flush=True)
    return np.array([r[4:] for r in rows]).reshape(len(TIMES),REPS,-1), rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    proof = box_checks()
    fixed,varied = [quartet_graph(M,f) for f in (True,False)]
    roots = []
    for k in range(2,8):
        q,values = initial(k)
        res = abs(graph_velocity(q,fixed,GAME)).max()
        assert res < 2e-14
        roots.append([k,*values,res])
    write(OUT/'branches.csv','high x_low x_high y residual',roots)
    q0,_ = initial(K)
    def mf(n):
        return transport(q0,4*M,np.full(8*M,1/(4*M)),4,4,GAME,TIMES[-1],TIMES[-1]*n)[np.array(TIMES)*n]
    approx = mf(100)
    alt = integrate(varied,q0,100)
    changes = [abs(approx-mf(50)).max(),abs(alt-integrate(varied,q0,50)).max()]
    ref = np.broadcast_to(q0,alt.shape).copy()
    rows = []
    for name,path in [('fixed',ref),('varied',alt),('transport',approx)]:
        for t,q in zip(TIMES,path):
            p = policy(q,4*M,GAME)
            rows.append([name,t,p[:4*M].mean(),p[4*M:].mean(),p[:4*M].std()])
    write(OUT/'reference.csv','model time x y sd_x',rows)
    configs = [(f,e,ref if f else alt,approx) for e in STEPS for f in (True,False)]
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(simulate,configs))
    write(OUT/'paths.csv','graph eps time rep '+' '.join(FIELDS),
          (row for _,group in results for row in group))
    stats = []
    for j,e in enumerate(STEPS):
        u,v = results[2*j][0],results[2*j+1][0]
        for name,data in [('fixed',u),('varied',v),('fixed-varied',u-v)]:
            for t,obs in zip(TIMES,data):
                stats.append([name,e,t,*obs.mean(0),*(obs.std(0,ddof=1)/np.sqrt(REPS))])
    write(OUT/'summary.csv','graph eps time '+' '.join(FIELDS+['se_'+k for k in FIELDS]),stats)
    files = [Path(__file__).resolve(),ROOT/'experiments/quartets.py',ROOT/'experiments/certify.py']
    files += [ROOT/'src'/n for n in ('trust.py','graph_drift.py','equilibria.py','network_stability.py')]
    files += [OUT/n for n in ('paths.csv','summary.csv','reference.csv','branches.csv')]
    meta = dict(seed=SEED, m=M, k=K, reps=REPS, times=TIMES, eps=STEPS, alpha=GAME.alpha,
                python=sys.version,numpy=np.__version__,certificate=proof,
                refinement=dict(transport=changes[0],varied=changes[1]),
                sha256={str(p.relative_to(ROOT)):digest(p) for p in files})
    (OUT/'run.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    main()
