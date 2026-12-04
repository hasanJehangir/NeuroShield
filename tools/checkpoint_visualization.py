"""Draw figures from a saved run, not synthetic waveforms or invented values.
Original causal checkpoints must match the recorded SHA256 values by default.
Use --allow-retrained only for a clearly labelled new run.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS = ['binary_attention','chrononet','multiclass_attention']
NAMES = ['Binary attention','Multiscale CNN','Four-state attention']
EXPECTED = dict(binary_attention='9262f9a66ca7223086b4d5a24dd27ebe961759697932c41567a76242dcb75745',chrononet='82d3c980dc4a50c778c01c88f13fd613153f7b8aabe5c2febdce342f845c1411',multiclass_attention='1e193aeeb5e53ed43344515576f2be38f2f9699d548add9aaf5d3dd99f496e24')
PARAMS = dict(binary_attention=145537,chrononet=105985,multiclass_attention=145636)
COLORS = ['#286C96','#B96B30','#168078']

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True,type=Path,help='FORECAST_OVERNIGHT or extracted compact archive')
    parser.add_argument('--out-dir',required=True,type=Path)
    parser.add_argument('--cache-dir',type=Path,help='Optional directory containing actual causal .npy recordings')
    parser.add_argument('--allow-retrained',action='store_true',help='Permit different model hashes; label output as new run')
    args=parser.parse_args(); r=args.run_dir; out=args.out_dir; out.mkdir(parents=True,exist_ok=True)
    status=read(r/'FINAL_STATUS.json'); assert status['status']=='COMPLETE'
    protocol=read(r/'PROTOCOL.json'); manifest=read(r/'recording_manifest.json')
    assert digest(r/'PROTOCOL.json')==status['protocol']
    assert digest(r/'recording_manifest.json')==protocol['manifest']
    assert digest(r/'PATIENT_SPLIT_LOCK.json')==protocol['patient_lock']
    ck=r/'checkpoints'; actual={n:digest(ck/f'{n}.keras') for n in MODELS}
    for n in MODELS:
        meta=read(ck/f'{n}_DONE.json'); assert meta['sha256']==actual[n] and meta['protocol']==status['protocol'],n
    original=actual==EXPECTED
    if not original and not args.allow_retrained:
        raise RuntimeError('Original checkpoint hashes not matched. Recover the original experiment outputs, or explicitly use --allow-retrained for a newly trained run.')
    tag='Original saved causal run' if original else 'New reconstructed run (not original weights)'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':160})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/f'{name}.pdf',bbox_inches='tight'); fig.savefig(out/f'{name}.png',dpi=350,bbox_inches='tight'); plt.close(fig)

    # Figure 1: measured cohort counts from the locked manifest.
    roles=['train','val','test']; counts=[]
    for role in roles:
        rows=[x for x in manifest if x['split']==role]
        counts.append([len({x['subject'] for x in rows}),len(rows),sum(len(x['motor_events']) for x in rows),sum(x['hours'] for x in rows)])
    fig,axs=plt.subplots(1,4,figsize=(10,3.1)); counts=np.array(counts)
    for i,(ax,title) in enumerate(zip(axs,['Patients','Recordings','Target seizures','Hours'])):
        bars=ax.bar(['Train','Val','Test'],counts[:,i],color=COLORS); ax.set_title(title); ax.bar_label(bars,fmt='%.1f' if i==3 else '%.0f',padding=3); ax.set_ylim(0,max(counts[:,i])*1.22)
    fig.suptitle(f'Locked cohort composition — {tag}',fontsize=11); save(fig,'cohort_from_manifest')

    # Figure 2: actual seizure-relative annotation, not a simulated EEG trace.
    candidates=sorted(manifest,key=lambda x:x['recording']); chosen=None
    for row in candidates:
        if row['split']!='test': continue
        for e in sorted(row['motor_events'],key=lambda e:e['onset']):
            if e['onset']>=901 and e['offset']+600<=row['n_samples']/50:
                chosen=(row,e); break
        if chosen: break
    assert chosen,'No suitable recorded event with complete context.'
    row,e=chosen; onset=e['onset']; duration=e['duration']; off=e['offset']
    fig,ax=plt.subplots(figsize=(10,2.6)); segments=[(-900,-60,'Preictal','#D6E9F5'),(-60,0,'Buffer','#E6E6E6'),(0,duration,'Ictal','#F2BCB8'),(duration,duration+600,'Postictal','#D4E9DE')]
    for a,b,label,c in segments:
        ax.axvspan(a/60,b/60,color=c,label=label); ax.axvline(a/60,color='0.45',lw=.6)
    ax.axvline(0,color='black',lw=1.2); ax.set(xlim=(-15,(duration+600)/60),yticks=[],xlabel='Minutes relative to annotated seizure onset',title=f'Actual annotated event duration: {duration:.2f} s; nominal state intervals'); ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.3),frameon=False); save(fig,'timeline_from_annotation')

    # Figure 3: native Keras model graphs and layer summaries from saved weights.
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    @keras.utils.register_keras_serializable(package='Forecasting')
    class TemporalAttention(layers.Layer):
        def __init__(self,units=64,**kw): super().__init__(**kw); self.units=units
        def build(self,shape):
            self.W=self.add_weight(name='W',shape=(int(shape[-1]),self.units),initializer='glorot_uniform'); self.b=self.add_weight(name='b',shape=(self.units,),initializer='zeros'); self.v=self.add_weight(name='v',shape=(self.units,1),initializer='glorot_uniform'); super().build(shape)
        def call(self,h):
            e=tf.tanh(tf.tensordot(h,self.W,1)+self.b); a=tf.nn.softmax(tf.tensordot(e,self.v,1),axis=1); return tf.reduce_sum(a*h,axis=1)
        def get_config(self): return {**super().get_config(),'units':self.units}
    models={}
    for n in MODELS:
        m=keras.models.load_model(ck/f'{n}.keras',compile=False); assert m.count_params()==PARAMS[n]; models[n]=m
        with (out/f'{n}_summary.txt').open('w') as f: m.summary(print_fn=lambda s,**kw:f.write(s+'\n'))
        for ext in ('pdf','png'):
            keras.utils.plot_model(m,to_file=str(out/f'{n}_architecture.{ext}'),show_shapes=True,show_layer_names=True,show_layer_activations=True,expand_nested=True,rankdir='TB',dpi=200)

    # Curves from real fit histories and validation threshold tables.
    fig,axs=plt.subplots(1,3,figsize=(10,3.1))
    for i,(n,ax) in enumerate(zip(MODELS,axs)):
        h=pd.read_csv(r/f'{n}_history.csv'); key='auc' if i<2 else 'loss'; ax.plot(h.epoch+1,h[key],label='Training'); ax.plot(h.epoch+1,h['val_'+key],label='Validation'); ax.set(title=NAMES[i],xlabel='Epoch',ylabel=key.upper()); ax.legend(frameon=False)
    fig.suptitle(tag); save(fig,'learning_from_csv')
    grid=pd.read_csv(r/'VALIDATION_THRESHOLD_GRID.csv'); fig,ax=plt.subplots(figsize=(7,4))
    for n,label,c in zip(MODELS,NAMES,COLORS):
        a=grid[grid.model==n].sort_values('far_day'); ax.plot(a.far_day,100*a.sensitivity,'o-',color=c,label=label)
    ax.axvline(3,ls='--',color='.4'); ax.set(xlabel='Unmatched alarms per 24 hours',ylabel='Event sensitivity (%)',title=f'Validation — {tag}'); ax.legend(frameon=False); save(fig,'tradeoff_from_csv')
    d=pd.read_csv(r/'test_WINDOW_METRICS.csv').set_index('model').loc[MODELS]; fig,axs=plt.subplots(1,2,figsize=(9,3.6))
    for ax,key,ref in zip(axs,['auroc','auprc'],[.5,float(d.prevalence.iloc[0])]):
        bars=ax.bar(NAMES,d[key],color=COLORS); ax.axhline(ref,ls='--',color='.35',label='Chance reference'); ax.bar_label(bars,fmt='%.4f',padding=3); ax.set_ylim(0,max(d[key].max(),ref)*1.25); ax.set_title(key.upper()); ax.tick_params(axis='x',labelrotation=12); ax.legend(frameon=False)
    fig.suptitle(tag); save(fig,'test_metrics_from_csv')

    # Optional authentic signal/prediction example. Selection rule is fixed by sorted recording and event order, not model performance.
    cache=args.cache_dir or r/'cache'; f=cache/f"{row['recording']}.npy"
    if f.exists():
        cache_meta=read(r/'CAUSAL_CACHE_STATUS.json')
        assert cache_meta['files'][row['recording']]==digest(f),'Signal cache hash mismatch'
        x=np.load(f,mmap_mode='r',allow_pickle=False); assert x.shape==(row['n_samples'],14)
        starts=np.arange(max(0,int(np.ceil((onset-900-1)*50/25))*25),min(len(x)-49,int((off+600-1)*50)),25,dtype=np.int64)
        t=(starts+50)/50; pred={n:[] for n in MODELS}
        for k in range(0,len(starts),4096):
            xb=x[starts[k:k+4096,None]+np.arange(50)[None,:]].astype(np.float32)
            for n,m in models.items():
                p=m(xb,training=False).numpy(); pred[n].append(p[:,1] if n=='multiclass_attention' else p[:,0])
        fig,axs=plt.subplots(2,1,figsize=(10,5.6),gridspec_kw={'height_ratios':[1,1.4]})
        for n,c,l in zip(MODELS,COLORS,NAMES): axs[1].plot((t-onset)/60,np.concatenate(pred[n]),color=c,label=l,lw=.8)
        axs[1].axvspan(-15,-1,color='#D6E9F5',alpha=.5); axs[1].axvline(0,color='k',ls='--'); axs[1].set(xlabel='Minutes relative to annotated onset',ylabel='Model preictal score',ylim=(0,1)); axs[1].legend(frameon=False,ncol=3,fontsize=8)
        ids=np.arange(max(0,int((onset-5)*50)),min(len(x),int((onset+5)*50))); a=np.asarray(x[ids,:],float)
        for ch in (0,1,8): axs[0].plot(ids/50-onset,a[:,ch],label=['EMG','ECG','Movement'][[0,1,8].index(ch)],lw=.9)
        axs[0].axvline(0,color='k',ls='--'); axs[0].set(xlabel='Seconds relative to onset',ylabel='Normalized signal'); axs[0].legend(frameon=False,ncol=3); fig.suptitle(f'Actual held-out recording and checkpoint inference — {tag}',fontsize=11); save(fig,'real_signal_and_model_scores')
    else:
        print('No verified signal cache present; skipping real waveform and inference example. Architecture and CSV plots are still valid.')
    (out/'FIGURE_PROVENANCE.json').write_text(json.dumps(dict(run_label=tag,protocol=status['protocol'],models=actual,original_weights_verified=original,example_recording=row['recording'],example_onset=onset,example_duration=duration,signal_inference=f.exists()),indent=2))
    print('Figures saved in',out)
if __name__=='__main__': main()
