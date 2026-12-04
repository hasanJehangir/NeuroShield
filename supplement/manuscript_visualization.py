from pathlib import Path
import re,csv, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
P=Path(__file__).resolve().parent.parent; F=P/'figures'; S=P/'supplement'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':9,'pdf.fonttype':42,'axes.titleweight':'bold','figure.dpi':160})
colors=['#206C91','#D07A39','#387F71']; names=['Binary attention','Multiscale CNN','Four-state attention']
def save(fig,name):
 fig.savefig(F/f'{name}.pdf',bbox_inches='tight',pad_inches=.10); fig.savefig(F/f'{name}.png',dpi=350,bbox_inches='tight',pad_inches=.10); plt.close(fig)
# Rebuild Figures 1–3 using the redesigned vector source.
import subprocess, sys
subprocess.run([sys.executable, str(S/'methodology_visualization.py')], check=True)
# Load the recorded training history.
log_path = next((p for p in (S/'causal_training_log.md', S/'overnight_console_log.md') if p.is_file()), None)
if log_path is None:
 candidates = sorted(Path('/kaggle/input').rglob('causal_training_log.md')) + sorted(Path('/kaggle/input').rglob('overnight_console_log.md'))
 if not candidates: raise FileNotFoundError('Attach the archived causal training log.')
 log_path = candidates[0]
log=log_path.read_text(); chunks=re.split(r'TRAINED (?:binary_attention|chrononet|multiclass_attention)',log); histories=[]
for j,c in enumerate(chunks[:3]):
 rows=[]
 for line in c.splitlines():
  if ' - accuracy:' in line and ' - val_loss:' in line:
   pairs={k:float(v) for k,v in re.findall(r'\b(accuracy|auc|loss|val_accuracy|val_auc|val_loss): ([\d.]+)',line)};rows.append(pairs)
 histories.append(rows)
assert [len(x) for x in histories]==[7,25,8], [len(x) for x in histories]
fig,axs=plt.subplots(1,3,figsize=(10,3.25))
for j,(ax,rows) in enumerate(zip(axs,histories)):
 key='auc' if j<2 else 'loss'; a=[r[key] for r in rows];b=[r['val_'+key] for r in rows]; e=np.arange(1,len(rows)+1);ax.plot(e,a,color=colors[0],label='Train',lw=1.9);ax.plot(e,b,color=colors[1],label='Validation',lw=1.9);idx=np.argmax(b) if j<2 else np.argmin(b);ax.scatter(e[idx],b[idx],s=45,marker='D',color='#263B4A',zorder=4);ax.set(title=names[j],xlabel='Epoch',ylabel='AUROC' if j<2 else 'Cross-entropy');ax.grid(alpha=.18);ax.set_ylim((.45,1) if j<2 else (.9,1.85));ax.legend(loc='best',frameon=False)
fig.tight_layout();save(fig,'fig4_learning')
# Actual threshold grids from phase 3 user output and final log (not interpolated).
ths=[.1,.2,.3,.4,.5,.6,.7,.8,.9,.95];rh=[[17,13,12,14,12,8,2,1,1,0],[16,15,14,12,9,8,6,1,1,0],[16,10,11,8,4,2,1,1,1,0]];rf=[[41.135,35.113,29.363,23.138,18.876,14.140,7.036,2.842,1.082,.880],[44.111,38.225,31.189,24.559,19.755,15.561,9.336,3.924,1.082,.677],[45.126,36.737,27.739,19.958,11.637,6.833,2.436,.947,.135,0.]]
ch=[];cf=[]
for name in ['binary_attention','chrononet','multiclass_attention']:
 a=re.findall(r'VAL '+name+r' (\S+) (\d+) ([\d.]+)',log);assert len(a)==11,a; ch.append([int(x[1]) for x in a[:10]]);cf.append([float(x[2]) for x in a[:10]])
fig,axs=plt.subplots(2,2,figsize=(9,6.8),gridspec_kw={'height_ratios':[1.25,1]})
for col,(hh,ff,title) in enumerate([(rh,rf,'Retrospective cache'),(ch,cf,'Causal follow-up')]):
 for row,ax in enumerate(axs[:,col]):
  for i in range(3):
   x=np.r_[0,np.array(ff[i])[::-1]];y=np.r_[0,np.array(hh[i])[::-1]*100/35]; mask=(x<=5) if row==1 else np.ones(len(x),bool); ax.plot(x[mask],y[mask],color=colors[i],marker=['o','s','^'][i],ms=4,lw=1.35 if row==0 else 0,label=names[i]);
  ax.axvline(3,color='#5C6770',ls='--',lw=1);ax.set(xlabel='Unmatched alarms / 24 h',ylabel='Event sensitivity (%)',xlim=(-.2,52) if row==0 else (-.1,5.2),ylim=(-1,58) if row==0 else (-.3,5.5));ax.grid(alpha=.15);ax.set_title(title if row==0 else 'Low-alarm region')
axs[0,0].legend(frameon=False,fontsize=8,loc='upper left');fig.tight_layout();save(fig,'fig5_tradeoff')
with (S/'validation_threshold_grid_from_logs.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['preprocessing','model','threshold','caught','eligible','unmatched_alarms_per_day']);
 for tag,hh,ff in [('retrospective',rh,rf),('causal',ch,cf)]:
  for i,n in enumerate(names):
   for t,h,a in zip(ths,hh[i],ff[i]):w.writerow([tag,n,t,h,35,a])
   w.writerow([tag,n,'none',0,35,0])
fig,axs=plt.subplots(1,2,figsize=(9,3.9));xx=np.arange(3);w=.34
for ax,a,b,baseline,title in [(axs[0],[.5002,.506530,.471658],[.496164,.514689,.499309],.5,'AUROC'),(axs[1],[.031523,.033260,.027625],[.028273,.029688,.028474],.028961,'Average precision (AUPRC)')]:
 ax.bar(xx-w/2,a,w,color='#8999AA',label='Retrospective');ax.bar(xx+w/2,b,w,color='#206C91',label='Causal');ax.axhline(baseline,ls='--',lw=1.2,color='#263B4A',label='Chance reference');ax.set_xticks(xx,['Binary\nattention','Multiscale\nCNN','Four-state\nattention']);ax.set_title(title);ax.grid(axis='y',alpha=.15);ax.set_ylim(0, .61 if title=='AUROC' else .04);ax.legend(frameon=False,fontsize=8,loc='upper left')
fig.tight_layout();save(fig,'fig6_test_metrics')
fig,axs=plt.subplots(1,2,figsize=(9,3.6));x=np.arange(3);mean=np.array([1.015,.804,.021])/53*100;hi=np.array([.0566,.0566,0])*100
axs[0].vlines(x,0,hi,color='#8999AA',lw=3,label='95% simulation range');axs[0].scatter(x,mean,color='#206C91',s=50,label='Random mean');axs[0].scatter(x+.09,[0]*3,color='#D07A39',marker='D',label='Observed');axs[0].set(xticks=x,xticklabels=['Binary','Multiscale','Four-state'],ylabel='Event sensitivity (%)',title='Retrospective alarm-count null',ylim=(-.4,6.6));axs[0].legend(frameon=False,fontsize=8)
axs[1].bar(x,[.585701,.474279,.700527],color=['#8999AA','#D07A39','#387F71']); # four states shown instead
axs[1].cla();vals=[.585701,.474279,.700527,.649464];bars=axs[1].bar(np.arange(4),vals,color=['#8999AA','#D07A39','#387F71','#206C91']);axs[1].axhline(.5,color='#263B4A',ls='--');axs[1].set(xticks=np.arange(4),xticklabels=['Normal','Preictal','Ictal','Postictal'],ylabel='One-vs-rest AUROC',title='Retrospective state discrimination',ylim=(0,.85));axs[1].bar_label(bars,fmt='%.3f',padding=3,fontsize=8);fig.tight_layout();save(fig,'fig7_baseline_states')
with (S/'causal_training_history_from_log.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['model','epoch','accuracy','auc','loss','val_accuracy','val_auc','val_loss']);
 for n,h in zip(names,histories):
  for i,r in enumerate(h,1): w.writerow([n,i]+[r.get(k,'') for k in ['accuracy','auc','loss','val_accuracy','val_auc','val_loss']])
print('Figures generated',len(list(F.glob('*.pdf'))))
