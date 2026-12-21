"""Read-only checks. Reconstruct manuscript tables without importing simulation code."""
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path
import re
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(name):
    with (OUT/name).open(newline='') as f:
        yield from csv.DictReader(f)


def hashes():
    files = sorted(OUT.glob('*/run.json'))
    files += [OUT/'quartets/analysis.json', OUT/'composition/checks.json',
              OUT/'projection/enumeration.json', OUT/'ensemble/ensemble.json',
              OUT/'composition/threshold_grid.json']
    require(len(files)==11,'Expected eleven metadata files')
    n = 0
    for path in files:
        data = json.loads(path.read_text())
        for name, expected in data.get('sha256',data).items():
            if path.parent.name=='overlap':
                name = {'overlap.py':'experiments/overlap.py','trust.py':'src/trust.py',
                        'paths.csv':'outputs/overlap/paths.csv'}[name]
            file = (ROOT/name).resolve()
            require(file.is_relative_to(ROOT) and sha256(file.read_bytes()).hexdigest()==expected,
                    f'Hash mismatch for {name}')
            n += 1
    print(f'Checked {n} recorded SHA-256 entries in {len(files)} metadata files.')


def samples():
    designs = [('overlap/paths','M eps family rep',1152),
               ('validation/paths','M k w spread steps rep',1152),
               ('composition/runs','name tau w rep',2304),
               ('composition/checks','case eps w rep',384),
               ('quartets/paths','root ratio eps graph rep',768),
               ('polarized/paths','graph eps rep',192)]
    count = 0
    for path, keys, expected in designs:
        trajectories = {tuple(row[k] for k in keys.split()) for row in records(path+'.csv')}
        require(len(trajectories)==expected,path)
        count += len(trajectories)
    print(f'Identified {count} distinct simulated paths across the six designs.')


def partners():
    obs = {}
    for r in records('overlap/paths.csv'):
        if float(r['time'])==2:
            key = int(r['M']),float(r['eps']),r['family'],int(r['rep'])
            require(key not in obs,key)
            obs[key] = float(r['mse_i'])
    for m,eps in product([4,16,32],[.1,.025,.00625]):
        a,b = [[obs[m,eps,k,j] for j in range(64)] for k in ('fixed','rotating')]
        delta = [x-y for x,y in zip(a,b)]
        yield [str(m),str(eps)]+[f'{1000*x:.3f}' for x in
                                (mean(a),mean(b),mean(delta),stdev(delta)/sqrt(64))]


def distance():
    data = defaultdict(dict)
    for r in records('validation/paths.csv'):
        if (float(r['w']),int(r['spread']),int(r['steps']),float(r['time']))!=(3,1,160,4):
            continue
        key = int(r['M']),int(r['k']),r['role']
        require(r['rep'] not in data[key],key)
        data[key][r['rep']] = [float(r[field]) for field in ('W1','Wsample','Wweight')]
    for m,k in product([17,51,153],[4,8,16]):
        values = [str(3*m),str(k)]
        for role in ('I','T'):
            group = data[m,k,role]
            require(len(group)==48,(m,k,role))
            values.extend(f'{mean(col):.4f}' for col in zip(*group.values()))
        yield values


def roots():
    intervals = json.loads((OUT/'equilibria/certificate.json').read_text())
    abscissa = {(int(r['root']),float(r['ratio'])):max(float(r[f're{i}']) for i in range(1,5))
                for r in records('equilibria/spectra.csv')}
    for j,r in enumerate(intervals,1):
        values = []
        for field,n in [('x',6),('y',6),('P',3),('C',3)]:
            a,b = [format(float(x),f'.{n}f') for x in r[field]]
            require(a==b,field)
            values.append(a)
        yield values+[f'{abscissa[j,t]:.5f}' for t in (.2,1.)]


def groups():
    obs = {(r['name'],float(r['tau']),float(r['w']),int(r['rep'])):float(r['x'])
           for r in records('composition/runs.csv')}
    for g in records('composition/graphs.csv'):
        line = ["({gi},{gt})".format(**g),str(Fraction(int(g['ni']),int(g['ni'])+int(g['nt']))),
                "({ki},{kt})".format(**g)]
        for t in (.5,3.,6.):
            n = g['name']
            delta = [obs[n,t,1.2,j]-obs[n,t,.8,j] for j in range(32)]
            line.append(f'{100*mean(delta):.3f}')
        yield line


def random_graphs():
    meta = json.loads((OUT/'ensemble/ensemble.json').read_text())
    cases = defaultdict(dict)
    for r in records('ensemble/spectra.csv'):
        design = r['design']
        k,j = int(r['degree']),int(r['rep'])
        n,m = meta[design]['role_sizes']
        require(k*n==int(r['kT'])*m,'Incorrect incidence balance')
        require(j not in cases[design,k],'Duplicate graph record')
        lo,hi,lead = [float(r[col]) for col in ('margin','augmented','abscissa')]
        require(hi*lead<0 and lo<=hi+1e-10 and abs(hi)>6e-5 and abs(lead)>3e-5,
                'Inconsistent spectral signs or reported margins')
        cases[design,k][j] = (lo>0,hi>0,lead<0)
    require(len(cases)==10,'Missing or extra graph setting')
    for design in ('balanced','unequal'):
        cfg = meta[design]
        n,m = cfg['role_sizes']
        speed = cfg['alpha'][0]/cfg['alpha'][1]
        for k in cfg['degrees']:
            values = cases[design,k]
            require(set(values)==set(range(100)),(design,k))
            yield [f'({n},{m})',f'{speed:.2f}',f'({k},{k*n//m})',
                   *[str(sum(col)) for col in zip(*values.values())]]


def thresholds():
    rows = list(records('composition/threshold_grid.csv'))
    keys = {(float(r['r']),float(r['tau_i']),float(r['tau_t'])) for r in rows}
    require(len(rows)==45 and keys==set(product((.4,.6,.8),(.5,1.5,3.),(1.,3.,6.,9.,15.))),
            'Incomplete sensitivity grid')
    for r in rows:
        for col in ('x','y'):
            require(abs(float(r['d'+col+'_dw'])-float(r['d'+col+'_numeric']))<6e-10,
                    'Derivative discrepancy')
        require((float(r['threshold'])-float(r['tau_t']))*float(r['dx_numeric'])>0,
                'Crossover sign')
    print('Checked both derivatives at 45 parameter settings.')


def check_table(source,gen):
    key = 'random' if gen is random_graphs else gen.__name__
    expected = list(gen())
    if source:
        block = source.split(r'\label{tab:'+key+'}',1)[1].split(r'\end{tabular}',1)[0]
        lines = [s.replace('$','').strip() for s in block.splitlines()]
        actual = [[s.strip() for s in line.rstrip(chr(92)).split('&')]
                  for line in lines if re.match(r'^[(]?[0-9]',line)]
        require(len(actual)==len(expected),(key,len(actual),len(expected)))
        for row,truth in zip(actual,expected):
            require(row==truth,(key,row,truth))
        print(f'{key}: matched {len(expected)} complete rows.')
    else:
        print(key)
        for line in expected:
            print(' & '.join(line))


if __name__=='__main__':
    hashes()
    samples()
    thresholds()
    tex = Path(sys.argv[1]).read_text() if len(sys.argv)>1 else None
    for func in (partners,distance,roots,groups,random_graphs):
        check_table(tex,func)
