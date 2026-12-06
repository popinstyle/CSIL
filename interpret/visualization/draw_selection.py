
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ROSE, GOLD, INK = '#4777A3', '#B8758E', '#AD7828', '#26323D'
NAMES = ['M0*  Ketone side chain\n         (stereocenter)',
         'M1    Pendant phenyl', 'M2    4-hydroxycoumarin\n         scaffold']

def draw(fig, states, axes_positions, full_names=False, font=14, topks=(1,2)):
    data=states[states.condition=='Controlled R/S']
    for index,(k,pos) in enumerate(zip(topks,axes_positions)):
        rows=data[data.top_k==k].set_index('motif').loc[['M0*','M1','M2']]
        assert np.allclose(rows[['both_percent','R_only_percent','S_only_percent','neither_percent']].sum(axis=1),100)
        ax=fig.add_axes(pos)
        ax.axhspan(-.46,.46,color='#FAF4E8',zorder=0)
        ax.barh(np.arange(3),-rows.S_only_percent,height=.40,color=ROSE,zorder=3)
        ax.barh(np.arange(3),rows.R_only_percent,height=.40,color=BLUE,zorder=3)
        ax.axvline(0,color='#87939D',lw=.8,zorder=2)
        limit=max(44,10*np.ceil((rows[['R_only_percent','S_only_percent']].to_numpy().max()+8)/10))
        ax.set_xlim(-limit,limit);ax.set_ylim(2.55,-.65)
        tick_max=40 if limit==44 else int(limit-10)
        ticks=[-tick_max,-tick_max/2,0,tick_max/2,tick_max]
        ax.set_xticks(ticks);ax.set_xticklabels([f'{abs(t):g}' for t in ticks],fontsize=font-1)
        ax.grid(axis='x',color='#E7EBEF',lw=.6,zorder=0)
        ax.set_yticks(range(3))
        labels=(NAMES if full_names else ['M0*','M1','M2']) if index==0 else []
        ax.set_yticklabels(labels,fontsize=font,ha='right')
        ax.tick_params(axis='y',length=0,pad=10)
        if labels:ax.get_yticklabels()[0].set_color(GOLD)
        for j,(_,row) in enumerate(rows.iterrows()):
            ax.text(-row.S_only_percent-1.8,j,f'{row.S_only_percent:.1f}',ha='right',va='center',fontsize=font,color=INK)
            ax.text(row.R_only_percent+1.8,j,f'{row.R_only_percent:.1f}',ha='left',va='center',fontsize=font,color=INK)
        ax.spines['left'].set_visible(False)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.text(.5,1.19,f'Top-{k}',transform=ax.transAxes,ha='center',fontsize=font+2,weight='bold')
        ax.text(.25,1.055,'S only',transform=ax.transAxes,ha='center',color=ROSE,fontsize=font)
        ax.text(.75,1.055,'R only',transform=ax.transAxes,ha='center',color=BLUE,fontsize=font)
    return data
