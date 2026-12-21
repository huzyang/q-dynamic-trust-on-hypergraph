"""Quantitative grid: changing relative speed destabilizes the high branch
while preserving its location. Show full residual, local growth rate on that
branch, then nonlinear evolution of an identical distributional perturbation.
"""
import argparse
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT=Path(__file__).resolve().parents[1]/'outputs'/'equilibria'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],
    'font.size':7.4,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':3,
    'ytick.major.size':3,'text.color':'#182736','axes.edgecolor':'#495966',
    'xtick.color':'#374556','ytick.color':'#374556','axes.labelcolor':'#182736',
    'path.simplify':False})
ink,teal,rust='#405167','#007881','#B44B22'


def make(audit):
    resp,sp,pert=[np.loadtxt(OUT/(name+'.csv'),delimiter=',',skiprows=1) for name in
                  ('response','spectra','perturb')]
    roots=json.loads((OUT/'certificate.json').read_text())
    xs=[float(item['x'][0]) for item in roots]
    crit=float(roots[-1]['critical_ratio'][0])
    fig, axes=plt.subplots(1,3,figsize=(7.02,2.37))
    fig.subplots_adjust(left=.098,right=.978,bottom=.235,top=.83,wspace=.57)
    for i,ax in enumerate(axes):
        ax.text(-.32,1.115,'abc'[i],transform=ax.transAxes,fontsize=10,
                fontweight='bold',ha='left',va='baseline')
        ax.text(-.06,1.115,['Equilibrium roots','High-investment root','Q-value perturbations'][i],
                transform=ax.transAxes,ha='left',va='baseline',weight='bold',size=7.7)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.5,color='#e0e5e8')
        ax.axhline(0,color='#798693',lw=.7)
    a,b,c=axes
    a.plot(resp[:,0],resp[:,2],color=ink,lw=1.25)
    a.scatter(xs,[0]*3,color=[ink,ink,teal],s=15,zorder=4)
    a.set(xlabel='Investment probability',ylabel='Policy residual',xlim=(-.025,1.025),
          xticks=[0,.25,.5,.75,1],ylim=(-.063,.201),yticks=[-.05,0,.05,.10,.15,.20])
    branch=sp[sp[:,0]==3]
    b.axvline(crit,color='#6d7e8b',ls=':',lw=.9)
    b.plot(branch[:,1],branch[:,2],color=teal,lw=1.25)
    b.scatter([crit],[0],color=teal,s=14,zorder=4)
    b.text(.05,.76,'Threshold 0.854',transform=b.transAxes,size=7.1)
    b.set(xlabel='Learning speed ratio',ylabel='Largest real part',
          xlim=(.08,1.22),xticks=[.1,.4,.7,1.0],ylim=(-.112,.23),yticks=[-.1,0,.1,.2])
    for speed,col,ls in [(.7,teal,'-'),(1.,rust,'--')]:
        sub=pert[pert[:,0]==speed]
        assert (sub[:,-1]>0).all()
        c.plot(sub[:,1],np.log10(sub[:,-1]/sub[0,-1]),color=col,label=f'{speed:.1f}',lw=1.,ls=ls)
    c.set(xlabel='Slow time',ylabel='log₁₀ distance ratio',
          xlim=(-1,61),xticks=[0,20,40,60],ylim=(-2.7,3.65),yticks=[-2,0,2,3])
    c.legend(loc='upper left',handlelength=1.5,handletextpad=.5,fontsize=7.1,borderaxespad=.15)
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=OUT/'stability.alignment.json',
            overlay_svg=OUT/'stability.alignment.svg',strict=True,require_panel_labels=True)
    fig.savefig(OUT/'stability.pdf',metadata={'CreationDate':None})
    fig.savefig(OUT/'stability.svg',metadata={'Date':None})
    fig.savefig(OUT/'stability.png',dpi=320)
    fig.savefig(OUT/'stability.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit',action='store_true')
    make(parser.parse_args().audit)
