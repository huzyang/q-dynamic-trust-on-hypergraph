"""A quantitative grid testing how dispersion propagates between roles.

Top: reference paths and mean trajectory checks. Bottom: paired role-specific
contrasts against zero initial values across three nonlinearities. Every run in
the M=51, k=16, 160-step initialization experiment contributes to the figure.
The full-width vector PDF targets the manuscript's two-column layout.
"""
import argparse
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parents[1]/'outputs'/'validation'
mpl.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['DejaVu Sans','Arial','Helvetica'],'font.size':7.5,'legend.frameon':False,
    'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.65,'xtick.major.width':.65,'ytick.major.width':.65,
    'xtick.major.size':3,'ytick.major.size':3, 'axes.labelcolor':'#182736',
    'text.color':'#182736','axes.edgecolor':'#495966','xtick.color':'#374556',
    'ytick.color':'#374556'})
colors=['#405167','#007881','#B44B22','#6653A1']
marks=['o','s','^','D']
labels=['Neither','Both roles','Investors only','Trustees only']


def rows(name, **kwargs):
    with (OUT/(name+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[key]==str(val)
                for key,val in dict(M=51,k=16,steps=160,**kwargs).items())]


def make(audit):
    fig, axes = plt.subplots(2,2,figsize=(7.02,4.62))
    fig.subplots_adjust(left=.10,right=.975,top=.840,bottom=.103,wspace=.30,hspace=.59)
    for idx,ax in enumerate(axes.flat):
        ax.text(-.185,1.08,'abcd'[idx],transform=ax.transAxes,fontsize=10,
                fontweight='bold',ha='left',va='baseline')
        ax.text(0,1.08,['Investment','Trustworthiness','Change in investment',
                'Change in trustworthiness'][idx],transform=ax.transAxes,
                fontsize=8.5,fontweight='bold',ha='left',va='baseline')
        ax.grid(axis='y',color='#e0e5e8',linewidth=.5)
        ax.set_axisbelow(True)
    handles=[Line2D([],[],marker=marks[j],ms=4,lw=0,color=colors[j],label=labels[j])
             for j in [0,2,3,1]]
    fig.legend(handles=handles,loc='upper center',ncol=4,handletextpad=.2,columnspacing=2.6,
               bbox_to_anchor=(.5,1.01),title='Roles with dispersed initial Q-values',
               title_fontsize=8)
    for col,role in enumerate('IT'):
        ax=axes[0,col]
        for code in (0,1):
            rr=sorted(rows('summary',role=role,w=3.,spread=code),key=lambda r:float(r['time']))
            assert len(rr)==9
            t,ref,avg,se = np.array([[float(r[k]) for k in ('time','ref','policy','policy_se')]
                                     for r in rr]).T
            ax.plot(t,ref,color=colors[code],lw=1.25,ls='-' if code==0 else '--')
            ax.errorbar(t,avg,yerr=se,color=colors[code],ls='none',marker=marks[code],
                        ms=3.1,capsize=2,lw=.85,mec=colors[code],mew=.75,mfc='white',zorder=3)
        ax.set(xlabel='Slow time',ylabel='Mean probability',xticks=[0,1,2,3,4],xlim=(-.12,4.12))
        if col==0:
            ax.set(yticks=np.arange(.30,.56,.05),ylim=(.284,.555))
        else:
            ax.set(yticks=np.arange(.40,.53,.03),ylim=(.389,.526))
        ax=axes[1,col]
        ax.axhline(0,lw=.7,c='#6b7379')
        for j,code in enumerate([2,3,1]):
            rr=sorted(rows('contrasts',change='spread',time=4.,role=role,spread=code),
                      key=lambda r:float(r['w']))
            assert [float(r['w']) for r in rr]==[.5,1.,3.]
            avg,se=np.array([[float(r[k])*100 for k in ('policy','policy_se')] for r in rr]).T
            ax.errorbar(np.arange(3)+(j-1)*.21,avg,yerr=se,marker=marks[code],ms=3.8,
                        ls='none',color=colors[code],lw=.9,capsize=2.6,mew=.8)
        ax.set(xlim=(-.45,2.45),xticks=[0,1,2],xticklabels=['0.5','1','3'],
               xlabel='Nonlinearity, w',ylabel='Percentage points')
        if col==0:
            ax.set(ylim=(-16,1),yticks=[-15,-10,-5,0])
        else:
            ax.set(ylim=(-4.65,3.2),yticks=[-4,-2,0,2])
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=OUT/'initial.alignment.json',
            overlay_svg=OUT/'initial.alignment.svg',strict=True,require_panel_labels=True)
    fig.savefig(OUT/'initial.pdf',metadata={'CreationDate':None})
    fig.savefig(OUT/'initial.svg',metadata={'Date':None})
    fig.savefig(OUT/'initial.png',dpi=320)
    fig.savefig(OUT/'initial.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit',action='store_true')
    make(parser.parse_args().audit)
