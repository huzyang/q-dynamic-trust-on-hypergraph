"""Summarize independent runs and paired differences. Run after experiments.overlap."""
import csv
import json
from math import sqrt
from statistics import mean, stdev
from experiments.overlap import OUT

def summarize():
    meta = json.loads((OUT/'run.json').read_text())
    with (OUT/'paths.csv').open() as f:
        rows = list(csv.DictReader(f))
    data = {(int(r['M']), float(r['eps']), float(r['time']), r['family'], int(r['rep'])): r
            for r in rows}
    assert len(data) == len(rows) == 10*len(meta['sizes'])*len(meta['steps'])*meta['reps']
    for m in meta['sizes']:
        for steps in meta['steps']:
            for k in range(5):
                t, eps = k*meta['horizon']/4, meta['horizon']/steps
                values = dict(M=m, eps=eps, time=t)
                for col in ['mse_i','mse_t','x','y','x_error2','y_error2']:
                    samples = {}
                    for family in ['fixed','rotating']:
                        samples[family] = []
                        for r in range(meta['reps']):
                            row = data[m,eps,t,family,r]
                            if col.endswith('_error2'):
                                val = (float(row[col[0]])-float(row[col[0]+'_ref']))**2
                            else:
                                val = float(row[col])
                            samples[family].append(val)
                    samples['delta'] = [a-b for a,b in zip(samples['fixed'], samples['rotating'])]
                    for name, v in samples.items():
                        values[col+'_'+name] = mean(v)
                        values[col+'_'+name+'_se'] = stdev(v)/sqrt(len(v))
                values.update(x_ref=row['x_ref'],y_ref=row['y_ref'])
                yield values

if __name__ == '__main__':
    result = list(summarize())
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    for r in result:
        if r['time']==2:
            print(' '.join(f'{r[key]:.6g}' for key in ['M','eps','mse_i_fixed','mse_i_rotating',
                'mse_i_delta','mse_i_delta_se','mse_t_fixed','mse_t_rotating','x_fixed',
                'x_rotating','x_delta_se','y_fixed','y_rotating','y_delta_se']),r['x_ref'],r['y_ref'])
