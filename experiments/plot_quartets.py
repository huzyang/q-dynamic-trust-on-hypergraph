"""Three tests of the stability predictions. Points display archived run means."""
import argparse
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1]/'outputs/quartets'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial'],
    'font.size':7.1,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':3,
    'xtick.color':'#374556','ytick.color':'#374556','ytick.major.size':3,
    'text.color':'#182736','axes.edgecolor':'#495966','axes.labelcolor':'#182736',
    'path.simplify':False})
ink,teal,rust = '#405167','#007881','#B44B22'


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def trace(ax,data,metric,color,marker,label,connect=True):
    rows = sorted(data,key=lambda r:int(r['time']))
    times = [int(row['time']) for row in rows]
    assert times == [0,1,2,4,8,12,20,30,40]
    val = [float(row[metric]) for row in rows]
    se = [float(row['se_'+metric]) for row in rows]
    ax.errorbar(times,val,yerr=se,ls='-' if connect else 'none',color=color,
                marker=marker,mfc='white',ms=3.2,mew=.85,lw=1.,elinewidth=.8,
                capsize=1.7,label=label)


def make(audit):
    fig,axes = plt.subplots(1,3,figsize=(7.02,2.34))
    fig.subplots_adjust(left=.088,right=.983,top=.82,bottom=.23,wspace=.47)
    for i,ax in enumerate(axes):
        ax.text(-.31,1.115,'abc'[i],transform=ax.transAxes,fontsize=10,weight='bold')
        ax.text(.5,1.115,['Investor dispersion','Varying the speed ratio','Mixed initial policies'][i],
                transform=ax.transAxes,ha='center',weight='bold',size=7.8)
        ax.set(xlim=(-1,41),xticks=[0,10,20,30,40],xlabel='Slow time')
        ax.set_axisbelow(True)
        if i == 1: ax.grid(axis='y',lw=.5,color='#e0e5e8')
    a,b,c = axes
    a.set(ylim=(-.025,.535),yticks=np.arange(0,.51,.1),ylabel='SD of investment probability')
    b.set(ylim=(0,.81),yticks=[0,.2,.4,.6,.8],ylabel='Mean investment probability')
    c.set(ylim=(0,.51),yticks=np.arange(0,.51,.1),ylabel='Mean investment probability')
    data = [r for r in read(OUT/'summary.csv') if r['eps']=='0.0005' and r['root']=='high']
    extra = OUT.parent/'polarized'
    other = [r for r in read(extra/'summary.csv') if r['eps']=='0.0005']
    reference = read(extra/'reference.csv')
    for name,color,marker,label in [('fixed',rust,'s','Fixed'),('varied',teal,'o','Varied')]:
        trace(a,[r for r in data if r['ratio']=='0.7' and r['graph']==name],
              'sd_x',color,marker,label)
        ref = [r for r in reference if r['model']==name]
        c.plot([int(r['time']) for r in ref],[float(r['x']) for r in ref],color=color,lw=1.)
        trace(c,[r for r in other if r['graph']==name],'x',color,marker,label,False)
    for ratio,color,marker in [('0.7',teal,'o'),('1.0',ink,'^')]:
        trace(b,[r for r in data if r['graph']=='varied' and r['ratio']==ratio],
              'x',color,marker,'Ratio '+ratio)
    for ax,loc in zip(axes,('center right','lower left','center right')):
        ax.legend(loc=loc,fontsize=7.,handlelength=1.65,borderaxespad=.35)
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=OUT/'quartets.alignment.json',
            overlay_svg=OUT/'quartets.alignment.svg',strict=True,require_panel_labels=True)
    fig.savefig(OUT/'quartets.pdf',metadata={'CreationDate':None})
    fig.savefig(OUT/'quartets.svg',metadata={'Date':None})
    fig.savefig(OUT/'quartets.png',dpi=320)
    fig.savefig(OUT/'quartets.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit',action='store_true')
    make(parser.parse_args().audit)
