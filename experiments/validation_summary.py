"""Aggregate run-level statistics and explicitly paired contrasts."""
import csv
import json
from statistics import mean, stdev
from math import sqrt
from experiments.validation import OUT, RUNS, design, digest, ROOT

METRICS = ['policy','ref','bias','abs_bias','W1','Wsample','Wweight','mse']
KEY = ['M','k','w','spread','steps','time','role']


def load():
    meta = json.loads((OUT/'run.json').read_text())
    for path, sha in meta['sha256'].items():
        if digest(ROOT/path) != sha:
            raise RuntimeError(f'Simulation input or output changed: {path}')
    data = {}
    with (OUT/'paths.csv').open() as f:
        for r in csv.DictReader(f):
            key = (int(r['M']),int(r['k']),float(r['w']),int(r['spread']),
                   int(r['steps']),float(r['time']),r['role'])
            group = data.setdefault(key, {})
            rep = int(r['rep'])
            assert rep not in group
            row = {name:float(r[name]) for name in METRICS if name in r}
            row['bias'] = row['policy']-row['ref']
            row['abs_bias'] = abs(row['bias'])
            group[rep] = row
    expected = {(*cfg, j/2, role) for cfg in design() for j in range(9) for role in 'IT'}
    assert set(data) == expected
    assert all(set(g)==set(range(RUNS)) for g in data.values())
    return data


def stats(group,baseline=None):
    result = {}
    for name in METRICS:
        v = [group[r][name]-(baseline[r][name] if baseline else 0.) for r in range(RUNS)]
        result[name] = mean(v)
        result[name+'_se'] = stdev(v)/sqrt(len(v))
    return result


def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    data = load()
    summary, contrasts = [],[]
    for key, group in data.items():
        info = dict(zip(KEY,key))
        info['spread']=int(info['spread'])
        summary.append({**info,**stats(group)})
        m,k,w,spread,steps,t,role = key
        # Only contrasts with common initial labels and action uniforms.
        alternatives = []
        if spread:
            alternatives.append(('spread', (m,k,w,0,steps,t,role)))
        if k != 4:
            alternatives.append(('k', (m,4,w,spread,steps,t,role)))
        if w != 1.:
            alternatives.append(('w', (m,k,1.,spread,steps,t,role)))
        for factor,other in alternatives:
            if other in data:
                contrasts.append({**info,'change':factor,**stats(group,data[other])})
        if spread==1 and (m,k,w,2,steps,t,role) in data:
            def g(code):
                return data[m,k,w,code,steps,t,role]
            interaction = {i:{c:group[i][c]-g(2)[i][c]-g(3)[i][c]+g(0)[i][c]
                              for c in METRICS} for i in range(RUNS)}
            contrasts.append({**info,'change':'interaction',**stats(interaction)})
    write('summary.csv',summary)
    write('contrasts.csv',contrasts)


if __name__=='__main__':
    main()
