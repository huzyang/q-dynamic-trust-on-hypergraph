"""Pair by run index across w, never across graphs or temperatures."""
import csv
import json
from itertools import product
import numpy as np
from experiments.composition import DESIGN, OUT, ROOT, W, TAUT, REPS, digest, write


def read():
    meta=json.loads((OUT/'run.json').read_text())
    for path,h in meta['sha256'].items():
        if digest(ROOT/path)!=h:
            raise ValueError(f'Hash mismatch for {path}')
    with (OUT/'runs.csv').open() as f:
        records=list(csv.DictReader(f))
    data={(r['name'],float(r['tau']),float(r['w']),int(r['rep'])):
          np.array([float(r['x']),float(r['y'])]) for r in records}
    assert len(data)==len(records) and set(data)==set(product(DESIGN,TAUT,W,range(REPS)))
    with (OUT/'reference.csv').open() as f:
        ref={(int(r['gi']),int(r['gt']),float(r['tau']),float(r['w'])):
             np.array([float(r[k]) for k in ('x_window','y_window','x_star','y_star','dx_dw','dy_dw')])
             for r in csv.DictReader(f)}
    return data,ref


def stats(values):
    return *values.mean(0),*(values.std(0,ddof=1)/np.sqrt(len(values)))


def main():
    data,ref=read()
    summary,changes=[],[]
    for name,t in product(DESIGN,TAUT):
        m,n,ni=DESIGN[name]
        values=np.array([[data[name,t,w,r] for r in range(REPS)] for w in W])
        pred=np.array([ref[m,n,t,w] for w in W])
        for w,v,p in zip(W,values,pred):
            summary.append([name,t,w,*stats(v),*p])
        diff=pred[2]-pred[0]
        changes.append([name,t,*stats(values[2]-values[0]),*diff[:4],*pred[1,4:]])
    write(OUT/'summary.csv','name tau w x y se_x se_y ode_x ode_y star_x star_y slope_x slope_y',summary)
    write(OUT/'contrasts.csv','name tau dx dy se_dx se_dy ode_dx ode_dy star_dx star_dy slope_x slope_y',changes)


if __name__=='__main__':
    main()
