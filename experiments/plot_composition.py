"""Full-width quantitative grid. A single feedback index controls the sign near
linearity, group size amplifies it, and two follow-up panels check the peak and
the scope of the long-time interpretation. Central estimates and SEs come from
within-replicate differences. Equilibrium values are deterministic.
"""
import argparse
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.trust import Game
from src.composition import crossover
from src.equilibria import payoff_sensitivity
from experiments.sensitivity import equilibrium

OUT=Path(__file__).resolve().parents[1]/'outputs'/'composition'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial','Helvetica'],
    'font.size':7.4,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':3,
    'xtick.color':'#374556','ytick.color':'#374556','ytick.major.size':3,
    'text.color':'#182736','axes.edgecolor':'#495966','axes.labelcolor':'#182736',
    'path.simplify':False})
ink,teal,rust='#405167','#007881','#B44B22'


def get(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def dots(ax,x,y,err,col,mark,label):
    return ax.errorbar(x,y,yerr=err,fmt=mark,ms=3.8,ls='none',mfc='white',
                       color=col,mew=.9,lw=.9,capsize=2.5,label=label,zorder=3)


def make(audit):
    crit=crossover(.6,1.5)
    fig,axes=plt.subplots(2,2,figsize=(7.02,4.58))
    fig.subplots_adjust(left=.107,right=.974,top=.906,bottom=.108,wspace=.37,hspace=.61)
    for i,ax in enumerate(axes.flat):
        ax.text(-.203,1.091,'abcd'[i],transform=ax.transAxes,fontsize=10,
                fontweight='bold',ha='left',va='baseline')
        ax.text(0,1.091,['Sign of the local response','Group size at equal role shares',
                'Peak at the predicted threshold','Effect of observation time'][i],
                transform=ax.transAxes,ha='left',va='baseline',weight='bold',size=8)
        ax.set_axisbelow(True)
        if i==0: ax.grid(axis='y',lw=.5,color='#e0e5e8')
        if i<3:
            ax.axhline(0,color='#798693',lw=.7)
    a,b,c,d=axes.flat
    z=np.linspace(0,18,361)
    slope=[]
    for val in z:
        game=Game(1.,.6,(1.5,val))
        x,_=equilibrium(2,2,game)
        slope.append(100*payoff_sensitivity(x,2,2,game)[0])
    a.plot(z,slope,c=ink,lw=1.35)
    a.axvline(crit,color=teal,ls='--',lw=1)
    a.scatter([crit],[0],s=15,color=teal,zorder=3)
    a.text(.34,.85,'Threshold = 4.232',color=teal,transform=a.transAxes)
    a.set(xlim=(0,18),xticks=[0,3,6,9,12,15,18],ylim=(-.95,2.7),
          xlabel='Local role ratio × trustee inverse temperature',
          ylabel='Scaled slope (pp per unit w)')
    data=get('contrasts')
    for tau,col,mark in zip((.5,3.,6.),[teal,ink,rust],['o','s','^']):
        rr=sorted([r for r in data if r['name'].startswith('equal') and float(r['tau'])==tau],
                  key=lambda r:r['name'])
        assert len(rr)==4
        x=np.array([2,4,6,8])
        b.plot(x,[100*float(r['star_dx']) for r in rr],color=col,lw=1.)
        dots(b,x,[100*float(r['dx']) for r in rr],[100*float(r['se_dx']) for r in rr],col,mark,str(tau))
    b.set(xticks=x,xlim=(1.6,8.4),ylim=(-.65,2.62),yticks=[-.5,0,.5,1,1.5,2,2.5],
          xlabel='Group size',ylabel='Investment change (pp)')
    b.legend(loc='upper left',handlelength=1,handletextpad=.45,borderaxespad=.15,
             title='Trustee inverse temperature',title_fontsize=7.1,fontsize=7.1,
             ncol=3,columnspacing=.8)
    trials=get('checks_summary')
    w=np.linspace(.6,1.4,161)
    eq=[equilibrium(4,4,Game(val,.6,(1.5,crit)))[0] for val in w]
    c.plot(w,100*(np.array(eq)-eq[80]),c=ink,lw=1.35,label='Equilibrium')
    for step,col,mark in [(.02,rust,'s'),(.005,teal,'o')]:
        rr=[r for r in trials if r['case']=='peak' and float(r['eps'])==step]
        assert len(rr)==2
        dots(c,[float(r['w']) for r in rr],[100*float(r['dx']) for r in rr],
             [100*float(r['se_dx']) for r in rr],col,mark,f'Step {step}')
    c.set(xticks=[.6,.8,1,1.2,1.4],xlim=(.55,1.45),ylim=(-.10,.013),
          xlabel='Nonlinearity, w',ylabel='Change from w = 1 (pp)')
    c.legend(loc='lower center',fontsize=7.1,handlelength=1.4,ncol=1,borderaxespad=.25)
    rr=[r for r in trials if r['case']=='delay']
    assert len(rr)==3
    x=[int(r['end']) for r in rr]
    d.axhline(100*float(rr[0]['star_dx']),c=ink,lw=1.,ls='--',label='Equilibrium')
    d.plot(x,[100*float(r['ode_dx']) for r in rr],c=teal,lw=1.25,label='Transport')
    dots(d,x,[100*float(r['dx']) for r in rr],[100*float(r['se_dx']) for r in rr],
         rust,'o','Simulation')
    d.set(xticks=x,xlim=(25,135),ylim=(-.94,-.42),xlabel='End of observation window',
          ylabel='Investment change (pp)')
    d.legend(loc='lower right',fontsize=7.1,borderaxespad=.35,handlelength=2.)
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=OUT/'composition.alignment.json',
            overlay_svg=OUT/'composition.alignment.svg',strict=True,require_panel_labels=True)
    fig.savefig(OUT/'composition.pdf',metadata={'CreationDate':None})
    fig.savefig(OUT/'composition.svg',metadata={'Date':None})
    fig.savefig(OUT/'composition.png',dpi=320)
    fig.savefig(OUT/'composition.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit',action='store_true')
    make(parser.parse_args().audit)
