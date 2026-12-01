"""Rebuild the paired tuning-episode figure from local completed metrics (CPU only)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
repo=Path(__file__).resolve().parents[2]
root=repo/'outputs/search_20261130'
variants=[('fast_1b_gaussian','0.5 / 0.5','#6b7280'),('gaussian_1b_balanced_s1','0.8 / 0.2','#c67b18'),('gaussian_1b_external_s1','1.0 / 0.0','#167a68')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
fig,(ax,bar)=plt.subplots(1,2,figsize=(11.3,4.7),gridspec_kw={'width_ratios':[1.8,1]},layout='constrained')
final=[]
for name,label,color in variants:
 m=json.loads((root/name/'trial_00001/metrics.json').read_text())
 distances=np.r_[m['start_distance_m'],m['distance_by_step']]*100
 ax.plot(np.arange(len(distances)),distances,label=label,color=color,lw=2.3,marker='o',ms=3)
 final.append(distances[-1])
ax.axhline(5,color='#374151',ls='--',lw=1,label='5 cm success threshold')
ax.set(xlabel='Executed actions',ylabel='Distance to goal-image pose (cm)',xlim=(0,18),ylim=(0,57),xticks=[0,3,6,9,12,15,18])
ax.set_title('Distance during the episode',loc='left')
ax.grid(axis='y',alpha=.18)
ax.legend(title='External / wrist objective weight',frameon=False,fontsize=9,loc='center left',bbox_to_anchor=(0.02,0.35))
bar.bar(np.arange(3),final,color=[v[2] for v in variants],width=.65)
bar.axhline(5,color='#374151',ls='--',lw=1)
bar.set(xticks=np.arange(3),xticklabels=[v[1] for v in variants],ylabel='Final distance (cm)',xlabel='External / wrist objective weight',ylim=(0,60))
bar.set_title('Final outcome',loc='left')
for i,value in enumerate(final):bar.text(i,value+1.2,f'{value:.2f}',ha='center',fontsize=11,fontweight='bold')
bar.grid(axis='y',alpha=.18);bar.set_axisbelow(True)
fig.suptitle('Camera objective weighting changes the same episode\n1B · N=64 · same Gaussian/best proposer · n=1 paired tuning episode (seed 1)',fontsize=13,fontweight='bold')
fig.savefig(Path(__file__).with_name('paired_camera_weights.png'),dpi=180,facecolor='white')
print('Saved paired_camera_weights.png; final distances (cm):',final)
