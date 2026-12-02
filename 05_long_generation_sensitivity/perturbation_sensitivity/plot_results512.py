#!/usr/bin/env python3
"""Plot the completed 512-token extension without recomputing model outputs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
r=json.loads((ROOT/'measured_results512.json').read_text())
assert r['all_five_conditions_complete']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(12.8,5.5))
for key,color,label in [
 ('greedy','#145c70','Greedy · 25 pairs'),
 ('temperature_one_shared_noise','#bd5d37','T = 1, shared randomness · 50 pairs')]:
    curve=r['continuation_summary'][key]['token_survival']
    axes[0].step([x['horizon_tokens'] for x in curve],
                 [100*x['fraction'] for x in curve],where='post',
                 color=color,label=label,lw=2.3)
axes[0].set_xlim(0,512);axes[0].set_ylim(-2,102)
axes[0].set_xticks([0,128,256,384,512])
axes[0].set_xlabel('Generated tokens')
axes[0].set_ylabel('Pairs with an identical prefix (%)')
axes[0].set_title('A. Do the continuations stay identical?',loc='left',fontweight='bold',pad=14)
axes[0].legend(frameon=False,loc='upper right',fontsize=9)
axes[0].axvline(128,color='#777777',linestyle=':',lw=1.2)
axes[0].text(134,97,'Previous limit',fontsize=8,color='#666666',va='top')

horizons=[1,20,50,128,256,384,512]
values=[]
for i in range(1,6):
    refs=json.loads((ROOT/f'run512/direction_{i:02d}/reference_diagnostics.json').read_text())
    sampled=[x for x in refs if x['mode']=='sample']
    y=[np.mean([x['reference_path_kl_sums'][str(h)] for x in sampled]) for h in horizons]
    values.append(y)
    axes[1].plot(horizons,y,color='#9bb9bb',lw=1.4,alpha=.8,
                 label='Individual directions' if i==1 else None)
axes[1].plot(horizons,np.mean(values,axis=0),color='#145c70',lw=2.5,marker='o',ms=4,
             label='Mean across five directions')
axes[1].set_xlim(0,512);axes[1].set_ylim(bottom=0)
axes[1].set_xticks([0,128,256,384,512])
axes[1].set_xlabel('Trajectory horizon (tokens)')
axes[1].set_ylabel('Estimated trajectory KL (nats)')
axes[1].set_title('B. How far do the probability distributions move?',loc='left',fontweight='bold',pad=14)
axes[1].legend(frameon=False,loc='upper left',fontsize=9)
axes[1].axvline(128,color='#777777',linestyle=':',lw=1.2)
for ax in axes:ax.grid(alpha=.18)
fig.suptitle('Extending the same small weight perturbations to 512 tokens',x=.065,ha='left',fontsize=17,fontweight='bold')
fig.text(.065,.905,'Qwen3-0.6B-Base · five prompts · five fixed Gaussian directions · 0.09% global relative L2 displacement',fontsize=10,color='#444444')
fig.text(.065,.032,'Original 128-token prefixes are preserved; generation stops at EOS. Paired string disagreement is not trajectory total variation.\nKL estimates use only ten baseline sampled trajectories, reused across five directions; the faint lines are not confidence intervals.',fontsize=9,color='#555555')
fig.subplots_adjust(left=.065,right=.985,bottom=.18,top=.79,wspace=.31)
for suffix in ['png','svg']:
    fig.savefig(ROOT/f'qwen_parameter_sensitivity_512.{suffix}',dpi=180,facecolor='white')
print('Saved qwen_parameter_sensitivity_512.png and .svg')
