#!/usr/bin/env python3
"""Create a standalone scientific figure from completed experiment outputs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
r=json.loads((ROOT/'measured_results.json').read_text())
assert r['all_five_conditions_complete']
prompts=r['protocol']['prompts_fixed_before_evaluation']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(12.8,5.35),gridspec_kw={'width_ratios':[1,1.3]})
colors={'low':'#6595ba','high':'#145c70'}
for j,label in enumerate(['low','high']):
    xs=[];ys=[]
    for k in range(1,6):
        rows=json.loads((ROOT/f'run/direction_{k:02d}/initial_{label}.json').read_text())
        for i,p in enumerate(prompts):
            row=next(x for x in rows if x['prompt_id']==p['id'])
            xs.append(i+(-.16 if j==0 else .16)+(k-3)*.035)
            ys.append(100*row['total_variation'])
    axes[0].scatter(xs,ys,s=34,alpha=.84,color=colors[label],edgecolor='white',linewidth=.45,
                    label='0.03% radius' if j==0 else '0.09% radius',zorder=3)
axes[0].set_xticks(range(5),['Morning','Village','Math','Ocean','Door'])
axes[0].set_ylabel('Initial next-token total variation (%)')
axes[0].set_ylim(bottom=0)
axes[0].grid(axis='y',alpha=.18,zorder=0)
axes[0].set_title('A. Immediate probability changes are small',loc='left',fontweight='bold',pad=16)
axes[0].legend(frameon=False,loc='upper right')
styles=[('greedy','#145c70','Greedy · 25 pairs','-'),
        ('temperature_one_shared_noise','#bd5d37','T = 1, shared randomness · 50 pairs','-'),
        ('temperature_one_independent_baseline','#8b8b8b','Unchanged model, independent samples · 5 pairs','--')]
for key,color,label,ls in styles:
    curve=r['continuation_summary'][key]['token_survival']
    axes[1].step([x['horizon_tokens'] for x in curve],
                 [100*x['fraction'] for x in curve],where='post',
                 color=color,label=label,lw=2.3,linestyle=ls)
axes[1].set_xlim(0,128);axes[1].set_ylim(-3,103)
axes[1].set_xticks([0,20,50,80,100,128])
axes[1].set_xlabel('Generated tokens (not words)')
axes[1].set_ylabel('Pairs with an identical prefix (%)')
axes[1].grid(alpha=.18)
axes[1].set_title('B. Some continuations separate as they get longer',loc='left',fontweight='bold',pad=16)
axes[1].legend(frameon=False,loc='upper right',fontsize=8.6)
fig.suptitle('Random weight perturbations in Qwen3-0.6B-Base',x=.065,ha='left',fontsize=17,fontweight='bold')
fig.text(.065,.905,'Five fixed prompts × five Gaussian directions; primary global relative L2 radius = 0.09%.',fontsize=10,color='#444444')
fig.text(.065,.025,'A dot is one prompt–direction pair. String disagreement under a coupling is not the distance between full trajectory distributions.\nFixed prompts and reused sampling seeds make these descriptive results, not independent population estimates.',fontsize=9,color='#555555')
fig.subplots_adjust(left=.065,right=.985,bottom=.18,top=.79,wspace=.31)
for suffix in ['png','svg']:
    fig.savefig(ROOT/f'qwen_parameter_sensitivity.{suffix}',dpi=180,facecolor='white')
print('Saved qwen_parameter_sensitivity.png and .svg')
