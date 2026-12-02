# Single-cell Kaggle notebook: causal preprocessing + fixed-split robustness study.
# Keep notebook PRIVATE. Attach cache-neuro and seizeit2-complete-53gb.
# Enable GPU and Internet; launch Save Version -> Save & Run All.
# Optional: set PUBLISH_PRIVATE_CHECKPOINTS=True and enable KAGGLE_API_TOKEN for compact private backups.
import os, sys, re, ast, json, hashlib, shutil, subprocess, gc, time, math, zipfile
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt
from scipy.stats import beta
from sklearn.metrics import roc_auc_score, average_precision_score
try:
    import pyedflib
except ImportError:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','pyedflib==0.1.42'])
    import pyedflib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/kaggle/working'); OUT=ROOT/'FORECAST_OVERNIGHT'; OUT.mkdir(parents=True,exist_ok=True)
CACHE=OUT/'cache'; CACHE.mkdir(exist_ok=True)
CK=OUT/'checkpoints'; CK.mkdir(exist_ok=True)
for role in ('val','test'): (OUT/f'{role}_predictions').mkdir(exist_ok=True)
# Optional recovery: attach a previous run's compact backup dataset, if available.
# Large cache/predictions are regenerated if absent; completed models can be reused.
if not (OUT/'PROTOCOL.json').exists():
    candidates=list(Path('/kaggle/input').rglob('FORECAST_OVERNIGHT_COMPACT.zip'))
    if len(candidates)==1:
        with zipfile.ZipFile(candidates[0]) as z:
            for member in z.infolist():
                dest=(OUT/member.filename).resolve()
                assert dest.is_relative_to(OUT.resolve()), 'Unsafe backup member'
                if member.is_dir(): continue
                dest.parent.mkdir(parents=True,exist_ok=True)
                with z.open(member) as src, dest.open('wb') as dst: shutil.copyfileobj(src,dst)
        print('Compact checkpoint restored; missing signal arrays will be rebuilt.',flush=True)
    elif len(candidates)>1:
        raise RuntimeError('Attach only one version of the overnight compact backup.')
CFG=dict(fs=50,win=50,hop=25,seed=42,batch=512,epochs=30,patience=6,lr=.001,
         train_cap=1400000,val_cap=450000,train_state_cap=120000,val_state_cap=40000,
         k=7,n=10,sustain=30,refractory=1800,lead_min=60,lead_max=900,
         thresholds=[.1,.2,.3,.4,.5,.6,.7,.8,.9,.95],budgets=[1.,3.,5.],primary=3.,
         n_boot=2000,n_sim=2000,normalization_stride=250,clip=20.,version='causal_overnight_v1')
CHANNELS=['EMG SD','ECG SD']+[f'{p} {a}' for p in ('EEG SD','ECGEMG SD') for a in ('ACC X','ACC Y','ACC Z','GYR A','GYR B','GYR C')]
MODS={'emg':CHANNELS[:1],'ecg':CHANNELS[1:2],'mov':CHANNELS[2:]}
RATES={'emg':256,'ecg':256,'mov':25}; FS=50; WIN=50; HOP=25; DT=.5
MODELS=['binary_attention','chrononet','multiclass_attention']
SCORE_KEYS=dict(binary_attention='p_binary',chrononet='p_chrononet',multiclass_attention='p_multiclass_preictal')

def say(*a): print(*a,flush=True)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def clean(x):
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [clean(v) for v in x]
    if isinstance(x,Path): return str(x)
    if isinstance(x,float) and not math.isfinite(x): return None
    return x
def save(p,obj):
    p=Path(p); tmp=p.with_name(p.name+'.tmp'); tmp.write_text(json.dumps(clean(obj),indent=2,allow_nan=False)); tmp.replace(p)
def load(p): return json.loads(Path(p).read_text())
def guard(p,obj):
    if p.exists(): assert load(p)==clean(obj), f'Protocol mismatch: {p}'
    else: save(p,obj)

def input_file(name):
    hits=list(Path('/kaggle/input').rglob(name)); hits=[p for p in hits if p.is_file()]
    assert len(hits)==1, f'Expected exactly one {name}; found {hits}. Attach required dataset only.'
    return hits[0]
idxpath=input_file('cache_index.csv'); OLD=idxpath.parent
raw_candidates=[p for p in Path('/kaggle/input').rglob('seizeit2-complete-53gb') if p.is_dir() and (p/'sub-002').is_dir()]
if not raw_candidates:
    raw_candidates=[p.parent for p in Path('/kaggle/input').rglob('sub-002') if p.is_dir() and (p/'ses-01'/'eeg').is_dir()]
raw_candidates=list(dict.fromkeys(raw_candidates)); assert len(raw_candidates)==1,raw_candidates
RAW=raw_candidates[0]
assert tf.config.list_physical_devices('GPU'), 'Enable GPU in Kaggle notebook settings.'
for g in tf.config.list_physical_devices('GPU'):
    try: tf.config.experimental.set_memory_growth(g,True)
    except RuntimeError: pass
keras.mixed_precision.set_global_policy('mixed_float16')
say('GPU:',tf.config.list_physical_devices('GPU')); say('Inputs:',OLD,RAW)

# Exact cohort recovered from the completed Phase 6A log (354 recording IDs).
# Patient-lock bytes must match the earlier frozen SHA256, not merely counts.
RECOVERED = {'sub-002_ses-01_run-01': ['train', 569000], 'sub-002_ses-01_run-02': ['train', 1199700], 'sub-002_ses-01_run-03': ['train', 1954200], 'sub-003_ses-01_run-06': ['train', 3853200], 'sub-019_ses-01_run-07': ['train', 3960100], 'sub-021_ses-01_run-01': ['train', 684450], 'sub-021_ses-01_run-04': ['train', 3732300], 'sub-028_ses-01_run-01': ['train', 297700], 'sub-028_ses-01_run-04': ['train', 3628150], 'sub-030_ses-01_run-03': ['train', 3779800], 'sub-032_ses-01_run-01': ['train', 1668950], 'sub-032_ses-01_run-05': ['train', 147100], 'sub-032_ses-01_run-11': ['train', 84900], 'sub-033_ses-01_run-01': ['train', 1343950], 'sub-033_ses-01_run-03': ['train', 85750], 'sub-033_ses-01_run-04': ['train', 187250], 'sub-033_ses-01_run-12': ['train', 537150], 'sub-034_ses-01_run-01': ['train', 298200], 'sub-034_ses-01_run-03': ['train', 2087500], 'sub-035_ses-01_run-03': ['train', 1794350], 'sub-035_ses-01_run-04': ['train', 246200], 'sub-035_ses-01_run-06': ['train', 1491800], 'sub-036_ses-01_run-01': ['train', 3617800], 'sub-038_ses-01_run-07': ['train', 4359600], 'sub-039_ses-01_run-01': ['train', 3703600], 'sub-044_ses-01_run-01': ['train', 3518050], 'sub-045_ses-01_run-02': ['train', 704200], 'sub-045_ses-01_run-03': ['train', 139350], 'sub-045_ses-01_run-05': ['train', 964550], 'sub-045_ses-01_run-09': ['train', 255200], 'sub-049_ses-01_run-01': ['train', 2017800], 'sub-050_ses-01_run-05': ['train', 2505000], 'sub-053_ses-01_run-02': ['train', 1677900], 'sub-053_ses-01_run-03': ['train', 1636950], 'sub-058_ses-01_run-01': ['train', 1830400], 'sub-059_ses-01_run-01': ['train', 1656650], 'sub-059_ses-01_run-02': ['train', 2586500], 'sub-067_ses-01_run-05': ['train', 2134900], 'sub-071_ses-01_run-05': ['train', 696400], 'sub-071_ses-01_run-08': ['train', 1048800], 'sub-073_ses-01_run-16': ['train', 443150], 'sub-073_ses-01_run-20': ['train', 27500], 'sub-073_ses-01_run-24': ['train', 1076800], 'sub-073_ses-01_run-26': ['train', 302150], 'sub-073_ses-01_run-27': ['train', 1017200], 'sub-076_ses-01_run-03': ['train', 494750], 'sub-078_ses-01_run-01': ['train', 400450], 'sub-078_ses-01_run-08': ['train', 607100], 'sub-078_ses-01_run-26': ['train', 882000], 'sub-078_ses-01_run-77': ['train', 245450], 'sub-080_ses-01_run-02': ['train', 1049800], 'sub-080_ses-01_run-05': ['train', 416500], 'sub-080_ses-01_run-06': ['train', 1048450], 'sub-083_ses-01_run-01': ['train', 177850], 'sub-083_ses-01_run-02': ['train', 178050], 'sub-083_ses-01_run-03': ['train', 178250], 'sub-083_ses-01_run-04': ['train', 195650], 'sub-083_ses-01_run-05': ['train', 140900], 'sub-083_ses-01_run-06': ['train', 177450], 'sub-083_ses-01_run-07': ['train', 175650], 'sub-083_ses-01_run-08': ['train', 178500], 'sub-083_ses-01_run-09': ['train', 176350], 'sub-083_ses-01_run-10': ['train', 178400], 'sub-083_ses-01_run-11': ['train', 175700], 'sub-083_ses-01_run-32': ['train', 177200], 'sub-084_ses-01_run-01': ['train', 177850], 'sub-084_ses-01_run-02': ['train', 236350], 'sub-084_ses-01_run-03': ['train', 177300], 'sub-084_ses-01_run-04': ['train', 177450], 'sub-084_ses-01_run-05': ['train', 176850], 'sub-084_ses-01_run-06': ['train', 176800], 'sub-084_ses-01_run-07': ['train', 176300], 'sub-084_ses-01_run-08': ['train', 177300], 'sub-084_ses-01_run-09': ['train', 176650], 'sub-084_ses-01_run-10': ['train', 178700], 'sub-084_ses-01_run-11': ['train', 175700], 'sub-084_ses-01_run-13': ['train', 38800], 'sub-084_ses-01_run-20': ['train', 35550], 'sub-084_ses-01_run-21': ['train', 56950], 'sub-084_ses-01_run-26': ['train', 16400], 'sub-085_ses-01_run-03': ['train', 176950], 'sub-085_ses-01_run-05': ['train', 176200], 'sub-085_ses-01_run-06': ['train', 178500], 'sub-085_ses-01_run-07': ['train', 175700], 'sub-085_ses-01_run-08': ['train', 175650], 'sub-085_ses-01_run-09': ['train', 177750], 'sub-085_ses-01_run-10': ['train', 177100], 'sub-085_ses-01_run-11': ['train', 177100], 'sub-085_ses-01_run-12': ['train', 177700], 'sub-085_ses-01_run-13': ['train', 175750], 'sub-085_ses-01_run-34': ['train', 11600], 'sub-085_ses-01_run-40': ['train', 139050], 'sub-085_ses-01_run-42': ['train', 176450], 'sub-089_ses-01_run-01': ['train', 162500], 'sub-089_ses-01_run-02': ['train', 177800], 'sub-089_ses-01_run-03': ['train', 177850], 'sub-089_ses-01_run-04': ['train', 178350], 'sub-089_ses-01_run-05': ['train', 178100], 'sub-089_ses-01_run-06': ['train', 187150], 'sub-089_ses-01_run-07': ['train', 176600], 'sub-089_ses-01_run-105': ['train', 177900], 'sub-089_ses-01_run-18': ['train', 18000], 'sub-089_ses-01_run-36': ['train', 176000], 'sub-089_ses-01_run-57': ['train', 177150], 'sub-089_ses-01_run-61': ['train', 156750], 'sub-089_ses-01_run-62': ['train', 11100], 'sub-089_ses-01_run-68': ['train', 25400], 'sub-089_ses-01_run-80': ['train', 176850], 'sub-092_ses-01_run-01': ['train', 176350], 'sub-092_ses-01_run-02': ['train', 54100], 'sub-092_ses-01_run-03': ['train', 56800], 'sub-092_ses-01_run-04': ['train', 176650], 'sub-092_ses-01_run-05': ['train', 204900], 'sub-092_ses-01_run-06': ['train', 178400], 'sub-092_ses-01_run-07': ['train', 331900], 'sub-092_ses-01_run-105': ['train', 16200], 'sub-092_ses-01_run-108': ['train', 33450], 'sub-092_ses-01_run-120': ['train', 53050], 'sub-092_ses-01_run-18': ['train', 14900], 'sub-092_ses-01_run-44': ['train', 119100], 'sub-092_ses-01_run-50': ['train', 109850], 'sub-092_ses-01_run-53': ['train', 177250], 'sub-092_ses-01_run-63': ['train', 12950], 'sub-092_ses-01_run-68': ['train', 177700], 'sub-092_ses-01_run-69': ['train', 9100], 'sub-092_ses-01_run-74': ['train', 177250], 'sub-092_ses-01_run-79': ['train', 77700], 'sub-103_ses-01_run-01': ['train', 3303600], 'sub-105_ses-01_run-07': ['train', 3741350], 'sub-106_ses-01_run-01': ['train', 923850], 'sub-106_ses-01_run-03': ['train', 713150], 'sub-109_ses-01_run-03': ['train', 3536000], 'sub-112_ses-01_run-03': ['train', 1879300], 'sub-112_ses-01_run-04': ['train', 2700550], 'sub-116_ses-01_run-06': ['train', 637850], 'sub-116_ses-01_run-18': ['train', 950000], 'sub-116_ses-01_run-19': ['train', 480100], 'sub-116_ses-01_run-24': ['train', 347000], 'sub-118_ses-01_run-03': ['train', 745750], 'sub-118_ses-01_run-10': ['train', 1049700], 'sub-118_ses-01_run-21': ['train', 335000], 'sub-125_ses-01_run-01': ['train', 177100], 'sub-125_ses-01_run-02': ['train', 175800], 'sub-125_ses-01_run-03': ['train', 177200], 'sub-125_ses-01_run-04': ['train', 131400], 'sub-125_ses-01_run-05': ['train', 177300], 'sub-125_ses-01_run-06': ['train', 178400], 'sub-125_ses-01_run-07': ['train', 177700], 'sub-125_ses-01_run-08': ['train', 177300], 'sub-125_ses-01_run-09': ['train', 178400], 'sub-125_ses-01_run-10': ['train', 177400], 'sub-125_ses-01_run-21': ['train', 297000], 'sub-125_ses-01_run-23': ['train', 27600], 'sub-125_ses-01_run-37': ['train', 77350], 'sub-125_ses-01_run-71': ['train', 26000], 'sub-006_ses-01_run-01': ['val', 1307950], 'sub-006_ses-01_run-05': ['val', 850450], 'sub-008_ses-01_run-01': ['val', 528000], 'sub-008_ses-01_run-03': ['val', 590300], 'sub-008_ses-01_run-05': ['val', 512950], 'sub-008_ses-01_run-09': ['val', 213900], 'sub-008_ses-01_run-10': ['val', 160200], 'sub-010_ses-01_run-01': ['val', 819700], 'sub-010_ses-01_run-03': ['val', 447400], 'sub-012_ses-01_run-03': ['val', 3869750], 'sub-023_ses-01_run-03': ['val', 3687600], 'sub-029_ses-01_run-08': ['val', 3319900], 'sub-037_ses-01_run-01': ['val', 3803450], 'sub-051_ses-01_run-01': ['val', 2384200], 'sub-056_ses-01_run-02': ['val', 2794950], 'sub-061_ses-01_run-03': ['val', 1538950], 'sub-064_ses-01_run-01': ['val', 1711550], 'sub-068_ses-01_run-05': ['val', 1962650], 'sub-068_ses-01_run-06': ['val', 1220450], 'sub-069_ses-01_run-01': ['val', 1047300], 'sub-069_ses-01_run-33': ['val', 982000], 'sub-070_ses-01_run-12': ['val', 1049600], 'sub-070_ses-01_run-14': ['val', 1017550], 'sub-077_ses-01_run-04': ['val', 305550], 'sub-094_ses-01_run-01': ['val', 83150], 'sub-094_ses-01_run-02': ['val', 306400], 'sub-094_ses-01_run-03': ['val', 178100], 'sub-094_ses-01_run-04': ['val', 177650], 'sub-094_ses-01_run-05': ['val', 132950], 'sub-094_ses-01_run-06': ['val', 176400], 'sub-094_ses-01_run-07': ['val', 30650], 'sub-094_ses-01_run-08': ['val', 176000], 'sub-094_ses-01_run-09': ['val', 176050], 'sub-094_ses-01_run-10': ['val', 175650], 'sub-094_ses-01_run-11': ['val', 176250], 'sub-094_ses-01_run-12': ['val', 46750], 'sub-094_ses-01_run-13': ['val', 177650], 'sub-094_ses-01_run-26': ['val', 98900], 'sub-094_ses-01_run-44': ['val', 20700], 'sub-096_ses-01_run-01': ['val', 175850], 'sub-096_ses-01_run-02': ['val', 184450], 'sub-096_ses-01_run-03': ['val', 177700], 'sub-096_ses-01_run-04': ['val', 175850], 'sub-096_ses-01_run-05': ['val', 178350], 'sub-096_ses-01_run-06': ['val', 176050], 'sub-096_ses-01_run-07': ['val', 197850], 'sub-096_ses-01_run-08': ['val', 175550], 'sub-096_ses-01_run-09': ['val', 176250], 'sub-096_ses-01_run-10': ['val', 176950], 'sub-096_ses-01_run-11': ['val', 177500], 'sub-096_ses-01_run-30': ['val', 145050], 'sub-098_ses-01_run-03': ['val', 3828450], 'sub-099_ses-01_run-01': ['val', 3790850], 'sub-104_ses-01_run-05': ['val', 3525600], 'sub-107_ses-01_run-01': ['val', 344600], 'sub-107_ses-01_run-06': ['val', 4048400], 'sub-113_ses-01_run-02': ['val', 3663000], 'sub-123_ses-01_run-01': ['val', 177150], 'sub-123_ses-01_run-02': ['val', 176800], 'sub-123_ses-01_run-03': ['val', 177900], 'sub-123_ses-01_run-04': ['val', 177850], 'sub-123_ses-01_run-05': ['val', 176850], 'sub-123_ses-01_run-06': ['val', 176450], 'sub-123_ses-01_run-07': ['val', 178400], 'sub-123_ses-01_run-08': ['val', 176250], 'sub-123_ses-01_run-09': ['val', 177650], 'sub-123_ses-01_run-10': ['val', 175850], 'sub-123_ses-01_run-11': ['val', 177250], 'sub-123_ses-01_run-50': ['val', 76700], 'sub-123_ses-01_run-81': ['val', 112850], 'sub-124_ses-01_run-01': ['val', 147400], 'sub-124_ses-01_run-02': ['val', 164150], 'sub-124_ses-01_run-03': ['val', 149200], 'sub-124_ses-01_run-04': ['val', 147050], 'sub-124_ses-01_run-05': ['val', 147900], 'sub-124_ses-01_run-06': ['val', 149900], 'sub-124_ses-01_run-07': ['val', 149000], 'sub-124_ses-01_run-08': ['val', 149450], 'sub-124_ses-01_run-09': ['val', 149900], 'sub-124_ses-01_run-10': ['val', 149300], 'sub-124_ses-01_run-11': ['val', 148450], 'sub-124_ses-01_run-12': ['val', 149600], 'sub-124_ses-01_run-13': ['val', 149050], 'sub-124_ses-01_run-19': ['val', 38850], 'sub-124_ses-01_run-47': ['val', 149950], 'sub-009_ses-01_run-02': ['test', 396700], 'sub-009_ses-01_run-04': ['test', 396600], 'sub-009_ses-01_run-06': ['test', 407550], 'sub-009_ses-01_run-09': ['test', 631850], 'sub-011_ses-01_run-03': ['test', 2054050], 'sub-015_ses-01_run-01': ['test', 3760450], 'sub-016_ses-01_run-03': ['test', 4177600], 'sub-017_ses-01_run-01': ['test', 1101350], 'sub-017_ses-01_run-03': ['test', 744850], 'sub-017_ses-01_run-07': ['test', 81150], 'sub-017_ses-01_run-09': ['test', 170050], 'sub-018_ses-01_run-03': ['test', 2808050], 'sub-022_ses-01_run-03': ['test', 232250], 'sub-022_ses-01_run-04': ['test', 3326850], 'sub-024_ses-01_run-01': ['test', 3888600], 'sub-025_ses-01_run-03': ['test', 252400], 'sub-025_ses-01_run-04': ['test', 3168750], 'sub-026_ses-01_run-01': ['test', 137850], 'sub-026_ses-01_run-03': ['test', 654700], 'sub-026_ses-01_run-04': ['test', 3640300], 'sub-027_ses-01_run-07': ['test', 3527100], 'sub-031_ses-01_run-03': ['test', 3331000], 'sub-040_ses-01_run-04': ['test', 3807550], 'sub-046_ses-01_run-01': ['test', 3292100], 'sub-054_ses-01_run-01': ['test', 1607250], 'sub-057_ses-01_run-06': ['test', 1587300], 'sub-065_ses-01_run-07': ['test', 88550], 'sub-072_ses-01_run-12': ['test', 1049650], 'sub-074_ses-01_run-04': ['test', 682400], 'sub-074_ses-01_run-06': ['test', 1048500], 'sub-075_ses-01_run-01': ['test', 1078150], 'sub-075_ses-01_run-33': ['test', 1077300], 'sub-079_ses-01_run-01': ['test', 1049750], 'sub-079_ses-01_run-02': ['test', 1078400], 'sub-086_ses-01_run-01': ['test', 177800], 'sub-086_ses-01_run-02': ['test', 177850], 'sub-086_ses-01_run-03': ['test', 175650], 'sub-086_ses-01_run-04': ['test', 177450], 'sub-086_ses-01_run-05': ['test', 175800], 'sub-086_ses-01_run-06': ['test', 177900], 'sub-086_ses-01_run-07': ['test', 176000], 'sub-086_ses-01_run-08': ['test', 197150], 'sub-086_ses-01_run-09': ['test', 175850], 'sub-086_ses-01_run-17': ['test', 70850], 'sub-086_ses-01_run-26': ['test', 26200], 'sub-086_ses-01_run-27': ['test', 26050], 'sub-086_ses-01_run-29': ['test', 66200], 'sub-086_ses-01_run-35': ['test', 176450], 'sub-086_ses-01_run-49': ['test', 178450], 'sub-088_ses-01_run-01': ['test', 176200], 'sub-088_ses-01_run-02': ['test', 178050], 'sub-088_ses-01_run-03': ['test', 176950], 'sub-088_ses-01_run-04': ['test', 175800], 'sub-088_ses-01_run-05': ['test', 178350], 'sub-088_ses-01_run-06': ['test', 176400], 'sub-088_ses-01_run-07': ['test', 176300], 'sub-088_ses-01_run-08': ['test', 175800], 'sub-088_ses-01_run-09': ['test', 177550], 'sub-088_ses-01_run-10': ['test', 176900], 'sub-088_ses-01_run-11': ['test', 178200], 'sub-088_ses-01_run-18': ['test', 84900], 'sub-088_ses-01_run-21': ['test', 99300], 'sub-093_ses-01_run-01': ['test', 177350], 'sub-093_ses-01_run-02': ['test', 44050], 'sub-093_ses-01_run-04': ['test', 178150], 'sub-093_ses-01_run-05': ['test', 177400], 'sub-093_ses-01_run-06': ['test', 175550], 'sub-093_ses-01_run-07': ['test', 178500], 'sub-093_ses-01_run-08': ['test', 176250], 'sub-093_ses-01_run-09': ['test', 177350], 'sub-093_ses-01_run-10': ['test', 178150], 'sub-093_ses-01_run-11': ['test', 165250], 'sub-093_ses-01_run-12': ['test', 76500], 'sub-093_ses-01_run-13': ['test', 105700], 'sub-093_ses-01_run-31': ['test', 128100], 'sub-093_ses-01_run-63': ['test', 178050], 'sub-093_ses-01_run-76': ['test', 12500], 'sub-093_ses-01_run-77': ['test', 18000], 'sub-095_ses-01_run-01': ['test', 176950], 'sub-095_ses-01_run-02': ['test', 177950], 'sub-095_ses-01_run-03': ['test', 177150], 'sub-095_ses-01_run-04': ['test', 176400], 'sub-095_ses-01_run-05': ['test', 176650], 'sub-095_ses-01_run-06': ['test', 176100], 'sub-095_ses-01_run-07': ['test', 176000], 'sub-095_ses-01_run-08': ['test', 175650], 'sub-095_ses-01_run-09': ['test', 176400], 'sub-095_ses-01_run-10': ['test', 178450], 'sub-095_ses-01_run-100': ['test', 177150], 'sub-095_ses-01_run-109': ['test', 27400], 'sub-100_ses-01_run-03': ['test', 192750], 'sub-100_ses-01_run-09': ['test', 2288650], 'sub-102_ses-01_run-01': ['test', 3835400], 'sub-110_ses-01_run-08': ['test', 1484200], 'sub-114_ses-01_run-02': ['test', 2136850], 'sub-114_ses-01_run-06': ['test', 1573750], 'sub-115_ses-01_run-09': ['test', 1048350], 'sub-115_ses-01_run-49': ['test', 1048150], 'sub-115_ses-01_run-52': ['test', 305450], 'sub-122_ses-01_run-01': ['test', 177900], 'sub-122_ses-01_run-02': ['test', 177400], 'sub-122_ses-01_run-03': ['test', 176400], 'sub-122_ses-01_run-04': ['test', 176300], 'sub-122_ses-01_run-05': ['test', 178250], 'sub-122_ses-01_run-06': ['test', 177500], 'sub-122_ses-01_run-07': ['test', 177200], 'sub-122_ses-01_run-08': ['test', 176550], 'sub-122_ses-01_run-09': ['test', 178150], 'sub-122_ses-01_run-10': ['test', 162500], 'sub-122_ses-01_run-11': ['test', 177850], 'sub-122_ses-01_run-24': ['test', 22150], 'sub-122_ses-01_run-30': ['test', 64150], 'sub-122_ses-01_run-49': ['test', 108300], 'sub-122_ses-01_run-70': ['test', 18450]}
roles={k:sorted({r.split('_')[0] for r,v in RECOVERED.items() if v[0]==k}) for k in ('train','val','test')}
lock={'status':'RECONSTRUCTED_AND_LOCKED','historical_counts_match':False,'historical_patient_ids_verified':False,'patients':roles}
lockfile=OUT/'PATIENT_SPLIT_LOCK.json'; guard(lockfile,lock)
assert digest(lockfile)=='46bc6a76a4e10efd1e358779ebb0995a9934c1a67e449299c7824d980ee7a665', 'Historical reconstructed patient lock mismatch'
assert len(set(sum(roles.values(),[])))==94
say('EXACT RECONSTRUCTED PATIENT LOCK SHA256: PASSED')

def source_path(r,mod,ext):
    folder=RAW/r['subject']/r['session']/mod
    pattern=rf'{r["run"]}(?:_|\.|$)'
    hits=[p for p in folder.glob(ext) if re.search(pattern,p.name,re.I)]
    assert len(hits)==1,(r['recording'],mod,ext,hits)
    return hits[0]
def parse(v):
    if pd.isna(v): return []
    a=ast.literal_eval(str(v)); return [float(x) for x in (a if isinstance(a,(list,tuple)) else [a])]
def category(t):
    t=t.strip().lower()
    if '_nm' in t: return 'nonmotor'
    if '_um' in t or any(x in t for x in ['_m_','_f2b','_tonic','_clonic','_tc','_atonic','_myoclonic','_hyperkinetic','_automatisms','_motor']): return 'motor'
    return 'unknown'
manifest=[]; index=pd.read_csv(idxpath); assert len(index)==403
for row in index.itertuples(index=False):
    s=f'sub-{int(row.subject):03d}'; se=f'ses-{int(row.session):02d}'; run=f'run-{int(row.run):02d}'; key=f'{s}_{se}_{run}'
    if key not in RECOVERED: continue
    role,n=RECOVERED[key]; assert n==int(row.n_samples)
    r=dict(recording=key,subject=s,session=se,run=run,split=role,n_samples=n,hours=n/180000)
    tab=pd.read_csv(source_path(r,'eeg','*events.tsv'),sep='\t'); typ=tab.eventType.astype(str).str.strip(); on=pd.to_numeric(tab.onset,errors='coerce').to_numpy(); du=pd.to_numeric(tab.duration,errors='coerce').to_numpy()
    ons=parse(row.onsets); dus=parse(row.durations); assert len(ons)==len(dus)==int(row.n_seizures)
    motor=[]; excluded=[]; used=set()
    for j,(o,d) in enumerate(zip(ons,dus)):
        m=np.flatnonzero(np.isclose(on,o,atol=.01,rtol=0)&np.isclose(du,d,atol=.01,rtol=0)&typ.str.lower().str.startswith('sz').to_numpy())
        assert len(m)==1 and int(m[0]) not in used,(key,o,d,m)
        i=int(m[0]); used.add(i); et=typ.iloc[i]; cat=category(et)
        e=dict(recording=key,subject=s,event_index=j,onset=o,duration=d,offset=o+d,event_type=et,category=cat)
        (motor if cat=='motor' else excluded).append(e)
    assert used==set(np.flatnonzero(typ.str.lower().str.startswith('sz').to_numpy()))
    assert motor or not ons
    dur=pd.to_numeric(tab.recordingDuration,errors='coerce').dropna().to_numpy(); assert np.allclose(dur,n/FS,atol=1,rtol=0)
    r.update(motor_events=motor,excluded_events=excluded,path=str(CACHE/f'{key}.npy')); manifest.append(r)
assert len(manifest)==354 and {r['recording'] for r in manifest}==set(RECOVERED)
for role,want in {'train':(39,155,114),'val':(24,85,38),'test':(31,114,56)}.items():
    rows=[r for r in manifest if r['split']==role]; got=(len({r['subject'] for r in rows}),len(rows),sum(len(r['motor_events']) for r in rows)); assert got==want,(role,got,want); say(role,got)
MP=OUT/'recording_manifest.json'; guard(MP,manifest)
protocol=dict(config=CFG,channels=CHANNELS,patient_lock=digest(lockfile),manifest=digest(MP),raw_index=digest(idxpath),prior_test_results_known=True,alignment='released_relative_timeline',unit_method='training_channel_unit_robust_scaling',eeg_waveforms=False)
guard(OUT/'PROTOCOL.json',protocol); PH=digest(OUT/'PROTOCOL.json')

# Optional compact private checkpoint publication. Local copies always kept.
# No credentials printed. No public upload. Large arrays remain in saved notebook output.
PUBLISH_PRIVATE_CHECKPOINTS = False  # Set True only if you want automatic private dataset backups.
TOKEN=os.environ.get('KAGGLE_API_TOKEN') if PUBLISH_PRIVATE_CHECKPOINTS else None
if PUBLISH_PRIVATE_CHECKPOINTS and not TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        TOKEN=UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
    except Exception: TOKEN=None
BACKUP_ID='hasanjehangir/forecast-causal-overnight-v1-checkpoints'
def backup(stage):
    save(OUT/'LATEST_STAGE.json',dict(stage=stage,protocol_sha256=PH))
    p=ROOT/'FORECAST_OVERNIGHT_COMPACT.zip'; tmp=ROOT/'FORECAST_OVERNIGHT_COMPACT.tmp.zip'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in OUT.rglob('*'):
            if not f.is_file() or f.suffix in ('.npy','.npz','.tmp') or f.name.endswith('.tmp.keras'): continue
            z.write(f,f.relative_to(OUT))
    tmp.replace(p); say('LOCAL CHECKPOINT:',stage,p)
    if not TOKEN: return
    # Stage snapshots contain compact metadata and checkpoints only, not the raw/causal arrays.
    try:
        staging=Path('/kaggle/temp/forecast_private_backup'); staging.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,staging/p.name)
        save(staging/'dataset-metadata.json',{'title':'Forecast causal overnight v1 checkpoints','id':BACKUP_ID,'licenses':[{'name':'other'}]})
        env=dict(os.environ,KAGGLE_API_TOKEN=TOKEN)
        # Attempt private creation (default); if already exists, create a new private version.
        proc=subprocess.run(['kaggle','datasets','create','-p',str(staging)],env=env,capture_output=True,text=True,timeout=300)
        if proc.returncode!=0:
            proc=subprocess.run(['kaggle','datasets','version','-p',str(staging),'-m',stage],env=env,capture_output=True,text=True,timeout=300)
        say('PRIVATE BACKUP API:', 'accepted' if proc.returncode==0 else 'not confirmed; rely on saved notebook output')
    except Exception as e: say('PRIVATE BACKUP API unavailable:',type(e).__name__)

# Preflight: released relative timeline, exact channel IDs, no EEG waveform read.
audit={}; unit_groups=defaultdict(set)
for r in manifest:
    key=r['recording']; info={}; mapping={}; n=r['n_samples']
    for mod in ('eeg','emg','ecg','mov'):
        p=source_path(r,mod,'*.edf')
        with p.open('rb') as f: hdr=f.read(256)
        assert not hdr[192:236].decode(errors='replace').strip().startswith('EDF+D'),p
        with pyedflib.EdfReader(str(p)) as edf:
            labels=[' '.join(x.upper().strip().split()) for x in edf.getSignalLabels()]; fs=edf.getSampleFrequencies(); ns=edf.getNSamples(); st=edf.getStartdatetime().isoformat()
            assert abs(float(edf.file_duration)-n/FS)<=1.,(key,mod,'duration')
            info[mod]={'path':str(p),'start':st,'bytes':p.stat().st_size,'duration':float(edf.file_duration)}
            for name in MODS.get(mod,[]):
                ids=[i for i,x in enumerate(labels) if x==name.upper()]
                if not ids: assert mod=='mov',(key,name); continue
                assert len(ids)==1,(key,name); i=ids[0]; native=RATES[mod]
                assert np.isclose(fs[i],native) and (n-1)*native//FS<int(ns[i]),(key,name)
                unit=str(edf.getPhysicalDimension(i)).strip(); mapping[name]=[mod,i,native,unit]; unit_groups[(name,unit)].add(r['split'])
    starts={v['start'] for v in info.values()}; placeholder='2000-01-01T00:00:00'
    assert len(starts)==1 or (len(starts)==2 and placeholder in starts and all(x==placeholder or x.startswith('2025-02-20T') for x in starts)),(key,starts)
    audit[key]=dict(sources=info,mapping=mapping)
assert len(unit_groups)==20 and all('train' in v for v in unit_groups.values()),unit_groups
guard(OUT/'RAW_AUDIT.json',audit); say('RAW AUDIT PASSED: 354 recordings; 20 training-covered unit groups')

FILTERS={'ecg':butter(4,[.5,10],btype='bandpass',fs=256,output='sos'),'emg':butter(4,20,fs=256,output='sos'),'mov':butter(4,10,fs=25,output='sos')}
def read_filtered(edf,i,mod):
    a=edf.readSignal(i); assert np.isfinite(a).all(); return sosfilt(FILTERS[mod],a)
def causal_values(filtered,mod,native,idx):
    y=filtered[idx*native//FS]; return np.abs(y) if mod=='emg' else y
rng=np.random.default_rng(42)
for mod,native in RATES.items():
    a=rng.normal(size=20*native); b=a.copy(); b[10*native:]+=1000; idx=np.arange(10*FS)
    assert np.array_equal(causal_values(sosfilt(FILTERS[mod],a),mod,native,idx),causal_values(sosfilt(FILTERS[mod],b),mod,native,idx))

NP=OUT/'TRAINING_NORMALIZATION.json'
if NP.exists():
    norm=load(NP); assert norm['protocol']==PH and norm['audit']==digest(OUT/'RAW_AUDIT.json')
else:
    vals=defaultdict(list); sub=defaultdict(set)
    for j,r in enumerate([r for r in manifest if r['split']=='train'],1):
        info=audit[r['recording']]; idx=np.arange(0,r['n_samples'],CFG['normalization_stride'],dtype=np.int64)
        for mod in MODS:
            with pyedflib.EdfReader(info['sources'][mod]['path']) as edf:
                for name in MODS[mod]:
                    if name not in info['mapping']: continue
                    _,i,native,unit=info['mapping'][name]; key=(name,unit)
                    y=causal_values(read_filtered(edf,i,mod),mod,native,idx); vals[key].append(y.astype(np.float32)); sub[key].add(r['subject'])
        if j%10==0: say('Normalization',j,'/155')
    groups=[]
    for key in sorted(unit_groups):
        x=np.concatenate(vals[key]).astype(np.float64); q1,med,q3=np.percentile(x,[25,50,75]); scale=q3-q1; method='IQR'
        if scale<=1e-12: scale=x.std(); method='STD_FALLBACK'
        if scale<=1e-12: scale=1.; method='CONSTANT_CHANNEL'
        groups.append(dict(channel=key[0],unit=key[1],median=float(med),scale=float(scale),method=method,n=len(x),patients=len(sub[key])))
    norm=dict(protocol=PH,audit=digest(OUT/'RAW_AUDIT.json'),groups=groups,training_patients=roles['train']); save(NP,norm); del vals; gc.collect()
lookup={(r['channel'],r['unit']):(r['median'],r['scale']) for r in norm['groups']}
assert set(lookup)==set(unit_groups) and all(np.isfinite([m,s]).all() and s>0 for m,s in lookup.values())
backup('01_normalization_complete')

# Generate resumable float16 cache. Checksums protect completed recordings.
from numpy.lib.format import open_memmap
CP=OUT/'CACHE_PROGRESS.json'; progress=load(CP) if CP.exists() else {'protocol':PH,'normalization':digest(NP),'files':{}}
assert progress['protocol']==PH and progress['normalization']==digest(NP)
need=sum(r['n_samples']*28 for r in manifest if not Path(r['path']).exists())
assert shutil.disk_usage(OUT).free>need+1_000_000_000,'Insufficient disk space'
for j,r in enumerate(sorted(manifest,key=lambda r:(['train','val','test'].index(r['split']),r['recording'])),1):
    p=Path(r['path']); key=r['recording']; n=r['n_samples']; info=audit[key]
    if p.exists() and progress['files'].get(key)==digest(p): continue
    tmp=p.with_suffix('.tmp.npy'); arr=open_memmap(tmp,mode='w+',dtype='float16',shape=(n,14)); arr[:]=0
    for mod in MODS:
        with pyedflib.EdfReader(info['sources'][mod]['path']) as edf:
            for name in MODS[mod]:
                if name not in info['mapping']: continue
                _,i,native,unit=info['mapping'][name]; filtered=read_filtered(edf,i,mod); med,scale=lookup[(name,unit)]; slot=CHANNELS.index(name)
                for a in range(0,n,250000):
                    b=min(n,a+250000); v=causal_values(filtered,mod,native,np.arange(a,b,dtype=np.int64)); v=(v-med)/scale; assert np.isfinite(v).all(); arr[a:b,slot]=np.clip(v,-20,20).astype(np.float16)
                del filtered
    arr.flush(); del arr; tmp.replace(p); progress['files'][key]=digest(p); save(CP,progress)
    if j%10==0 or j==354: say('Causal cache',j,'/354')
assert len(progress['files'])==354
save(OUT/'CAUSAL_CACHE_STATUS.json',dict(recordings=354,normalization=digest(NP),protocol=PH,files=progress['files'],prior_test_results_known=True)); backup('02_causal_cache_complete')

# Same Phase 2 label definitions and sampling rules, same original record order.
def labels(r):
    n=1+(r['n_samples']-WIN)//HOP; t=(np.arange(n,dtype=np.float64)*HOP+WIN)/FS; y=np.zeros(n,np.int8); occupied=np.zeros(n,bool)
    for e in r['motor_events']:
        on,off=e['onset'],e['offset']; region=(t>=on-900)&(t<=off+600); overlap=region&occupied
        y[(t>=on-900)&(t<on-60)]=1; y[(t>=on-60)&(t<on)]=-1; y[(t>=on)&(t<=off)]=2; y[(t>off)&(t<=off+600)]=3; y[overlap]=-1; occupied|=region
    for e in r['excluded_events']: y[(t>=e['onset']-900)&(t<=e['offset']+600)]=-1
    return t,y
sizes=[1+(r['n_samples']-WIN)//HOP for r in manifest]; offsets=np.r_[0,np.cumsum(sizes,dtype=np.int64)]
assert offsets[-1]==10220896
pools={role:{c:[] for c in range(4)} for role in ('train','val')}
for j,r in enumerate(manifest):
    if r['split']=='test': continue
    _,y=labels(r)
    for c in range(4): pools[r['split']][c].append(np.flatnonzero(y==c)+offsets[j])
for role in pools:
    for c in range(4): pools[role][c]=np.concatenate(pools[role][c])
rng=np.random.default_rng(CFG['seed'])
def take(pool,n): return rng.choice(pool,min(int(n),len(pool)),replace=False)
def sample(role,binary):
    cap=CFG[f'{role}_cap']; sc=CFG[f'{role}_state_cap']; pool=pools[role]
    if binary:
        pos=take(pool[1],min(sc,int(cap*.1))); neg=take(pool[0],min(cap-len(pos),9*len(pos))); parts=[neg,pos]
    else:
        others=[take(pool[c],sc) for c in (1,2,3)]; parts=[take(pool[0],cap-sum(map(len,others)))]+others
    ids=np.concatenate(parts); ys=np.concatenate([np.full(len(v),c,np.int32) for c,v in enumerate(parts)]); order=np.argsort(ids); return ids[order],ys[order]
def materialize(ids,ys):
    X=np.empty((len(ids),50,14),np.float16); rr=np.searchsorted(offsets[1:],ids,side='right'); within=ids-offsets[rr]; bounds=np.r_[0,np.flatnonzero(np.diff(rr))+1,len(ids)]
    for a,b in zip(bounds[:-1],bounds[1:]):
        x=np.load(manifest[int(rr[a])]['path'],mmap_mode='r',allow_pickle=False)
        for i in range(a,b,4096):
            j=min(i+4096,b); X[i:j]=x[within[i:j,None]*HOP+np.arange(WIN)[None,:]]; assert np.isfinite(X[i:j]).all()
    return X,ys

@keras.utils.register_keras_serializable(package='Forecasting')
class TemporalAttention(layers.Layer):
    def __init__(self,units=64,**kw): super().__init__(**kw); self.units=units
    def build(self,shape):
        self.W=self.add_weight(name='W',shape=(int(shape[-1]),self.units),initializer='glorot_uniform'); self.b=self.add_weight(name='b',shape=(self.units,),initializer='zeros'); self.v=self.add_weight(name='v',shape=(self.units,1),initializer='glorot_uniform'); super().build(shape)
    def call(self,h):
        e=tf.tanh(tf.tensordot(h,self.W,1)+self.b); a=tf.nn.softmax(tf.tensordot(e,self.v,1),axis=1); return tf.reduce_sum(a*h,axis=1)
    def get_config(self): return {**super().get_config(),'units':self.units}
def build(name):
    inp=keras.Input((50,14)); x=inp
    if name=='chrononet':
        for _ in range(3):
            branches=[]
            for k in (2,4,8):
                b=layers.Conv1D(32,k,padding='same',use_bias=False)(x); b=layers.BatchNormalization()(b); branches.append(layers.ReLU()(b))
            x=layers.SpatialDropout1D(.2)(layers.Concatenate()(branches))
        x=layers.GlobalAveragePooling1D()(x); x=layers.Dropout(.3)(layers.Dense(128,activation='relu')(x))
    else:
        for f in (64,128):
            x=layers.Conv1D(f,3,padding='same',use_bias=False)(x); x=layers.BatchNormalization()(x); x=layers.ReLU()(x); x=layers.MaxPooling1D(2)(x); x=layers.SpatialDropout1D(.2)(x)
        x=layers.Bidirectional(layers.LSTM(64,return_sequences=True,dropout=.2))(x); x=TemporalAttention(64)(x)
        for d in (64,32): x=layers.Dropout(.5)(layers.Dense(d,activation='relu')(x))
    multi=name=='multiclass_attention'; return keras.Model(inp,layers.Dense(4 if multi else 1,activation='softmax' if multi else 'sigmoid',dtype='float32')(x))

def train(name,Xtr,ytr,Xva,yva,samplehash):
    p=CK/f'{name}.keras'; done=CK/f'{name}_DONE.json'
    if done.exists():
        d=load(done); assert d['protocol']==PH and d['sample_hash']==samplehash and d['sha256']==digest(p); say('REUSED',name); return
    keras.backend.clear_session(); keras.utils.set_random_seed(CFG['seed']); model=build(name); binary=name!='multiclass_attention'
    assert model.count_params()=={'binary_attention':145537,'chrononet':105985,'multiclass_attention':145636}[name]
    metrics=[keras.metrics.BinaryAccuracy(name='accuracy'),keras.metrics.AUC(name='auc')] if binary else [keras.metrics.SparseCategoricalAccuracy(name='accuracy')]
    model.compile(optimizer=keras.optimizers.Adam(CFG['lr']),loss='binary_crossentropy' if binary else 'sparse_categorical_crossentropy',metrics=metrics)
    nc=2 if binary else 4; counts=np.bincount(ytr,minlength=nc); assert (counts>0).all(); sw=(len(ytr)/(nc*counts))[ytr].astype('float32')
    ds=tf.data.Dataset.from_tensor_slices((Xtr,ytr,sw)).shuffle(50000,seed=42,reshuffle_each_iteration=True).batch(512).prefetch(1); va=tf.data.Dataset.from_tensor_slices((Xva,yva)).batch(512).prefetch(1)
    mon='val_auc' if binary else 'val_loss'; mode='max' if binary else 'min'
    cb=[keras.callbacks.ModelCheckpoint(str(p),monitor=mon,mode=mode,save_best_only=True),keras.callbacks.EarlyStopping(monitor=mon,mode=mode,patience=6,restore_best_weights=True),keras.callbacks.ReduceLROnPlateau(monitor=mon,mode=mode,factor=.5,patience=3,min_lr=1e-6),keras.callbacks.CSVLogger(str(OUT/f'{name}_history.csv')),keras.callbacks.TerminateOnNaN()]
    h=model.fit(ds,validation_data=va,epochs=30,callbacks=cb,verbose=2); assert p.exists() and np.isfinite(h.history['loss']).all()
    best=keras.models.load_model(p,compile=False); pred=best.predict(Xva,batch_size=512,verbose=0)
    result=dict(protocol=PH,sample_hash=samplehash,sha256=digest(p),epochs=len(h.epoch),parameters=best.count_params(),selection=mon)
    if binary: result['auc']=roc_auc_score(yva,pred.ravel())
    else: result['state_auc']=[roc_auc_score(yva==c,pred[:,c]) for c in range(4)]
    save(done,result); say('TRAINED',name,result); del model,best,ds,va,pred; gc.collect(); backup('03_trained_'+name)

for binary,names in [(True,MODELS[:2]),(False,MODELS[2:])]:
    itr,ytr=sample('train',binary); iva,yva=sample('val',binary)
    h=hashlib.sha256(); [h.update(a.tobytes()) for a in (itr,ytr,iva,yva)]; samplehash=h.hexdigest()
    for role,ys in [('train',ytr),('val',yva)]: say('Sampling',binary,role,dict(Counter(ys)))
    if any(not (CK/f'{n}_DONE.json').exists() for n in names):
        Xtr,ytr=materialize(itr,ytr); Xva,yva=materialize(iva,yva)
        for n in names: train(n,Xtr,ytr,Xva,yva,samplehash)
        del Xtr,Xva; gc.collect()
    else:
        for n in names:
            d=load(CK/f'{n}_DONE.json'); assert d['protocol']==PH and d['sample_hash']==samplehash and d['sha256']==digest(CK/f'{n}.keras')
    del itr,iva,ytr,yva
modelhash={n:digest(CK/f'{n}.keras') for n in MODELS}; backup('04_all_models_complete')

# Chronological continuous inference. Validation first, test only after policy freeze.
def infer(role):
    pp=OUT/f'{role}_predictions'; ledger=OUT/f'{role}_PREDICTION_PROGRESS.json'; state=load(ledger) if ledger.exists() else dict(protocol=PH,models=modelhash,files={})
    assert state['protocol']==PH and state['models']==modelhash
    models={n:keras.models.load_model(CK/f'{n}.keras',compile=False) for n in MODELS}
    rows=[r for r in manifest if r['split']==role]
    for j,r in enumerate(rows,1):
        p=pp/f'{r["recording"]}.npz'
        if p.exists() and state['files'].get(p.name)==digest(p): continue
        x=np.load(r['path'],mmap_mode='r',allow_pickle=False); t,y=labels(r); n=len(t); b=np.empty(n,np.float32); c=b.copy(); m=np.empty((n,4),np.float32)
        for a in range(0,n,4096):
            z=min(n,a+4096); xx=x[np.arange(a,z)[:,None]*25+np.arange(50)[None,:]].astype(np.float32); assert np.isfinite(xx).all()
            b[a:z]=models[MODELS[0]](xx,training=False).numpy().ravel(); c[a:z]=models[MODELS[1]](xx,training=False).numpy().ravel(); m[a:z]=models[MODELS[2]](xx,training=False).numpy()
        assert np.isfinite(b).all() and np.isfinite(c).all() and np.isfinite(m).all()
        tmp=p.with_suffix('.tmp.npz'); np.savez_compressed(tmp,times=t,labels=y,p_binary=b,p_chrononet=c,p_multiclass=m,p_multiclass_preictal=m[:,1],valid=np.ones(n,bool)); tmp.replace(p); state['files'][p.name]=digest(p); save(ledger,state)
        if j%10==0 or j==len(rows): say('Inference',role,j,'/',len(rows))
    assert len(state['files'])==len(rows); del models; keras.backend.clear_session(); gc.collect(); return state

def read_scores(role):
    rows=[]
    for r in manifest:
        if r['split']!=role: continue
        with np.load(OUT/f'{role}_predictions'/f'{r["recording"]}.npz',allow_pickle=False) as z:
            t=z['times']; y=z['labels']; valid=z['valid']; assert valid.all(); ev=np.array(sorted(e['onset'] for e in r['motor_events']),float); eligible=ev[(ev-900>=t[0])&(ev-60<=t[-1])]
            rows.append(dict(recording=r['recording'],subject=r['subject'],t=t,y=y,scores={m:z[k] for m,k in SCORE_KEYS.items()},multi=z['p_multiclass'],events=ev,eligible=eligible,hours=len(t)*DT/3600))
    return rows

def alarm_indices(prob,threshold):
    if threshold is None: return np.empty(0,np.int64)
    b=(prob>=threshold); n=len(b); i=np.arange(n); prefix=np.r_[0,np.cumsum(b,dtype=np.int64)]; conf=(prefix[i+1]-prefix[np.maximum(0,i-9)]>=7)&(i>=9); last=np.maximum.accumulate(np.where(~conf,i,-1)); cand=i[conf&(i-last>=61)]; out=[]; j=0
    while j<len(cand): a=int(cand[j]); out.append(a); j=np.searchsorted(cand,a+3600)
    return np.array(out,dtype=np.int64)
def match(t,ev):
    used=set(); hits=[]
    for a in t:
        lo=np.searchsorted(ev,a+60,'left'); hi=np.searchsorted(ev,a+900,'right')
        for j in range(lo,hi):
            if j not in used: used.add(j); hits.append((float(a),float(ev[j]))); break
    return hits
assert len(match([100,200],np.array([500.])))==1 and not match([490],np.array([500.]))
assert np.all(np.diff(alarm_indices(np.ones(10000),.5))>=3600)

def metric(rows,name,th):
    details=[]; leads=[]
    for r in rows:
        ids=alarm_indices(r['scores'][name],th); a=r['t'][ids]; hits=match(a,r['eligible']); n=len(hits); leads.extend([(o-x)/60 for x,o in hits]); unmatched=[x for x in a if x not in {h[0] for h in hits}]
        details.append(dict(subject=r['subject'],recording=r['recording'],events=len(r['eligible']),caught=n,alarms=len(a),fa=len(a)-n,boundary_unmatched=sum(x+900>r['t'][-1] for x in unmatched),hours=r['hours'],warning=float(np.minimum(1800,len(r['t'])-ids).sum()*DT),lead_min=[(o-x)/60 for x,o in hits],matched_onsets=[o for x,o in hits],alarm_times=a.tolist()))
    df=pd.DataFrame(details); ne=int(df.events.sum()); h=float(df.hours.sum()); c=int(df.caught.sum()); a=int(df.alarms.sum()); f=int(df.fa.sum()); assert ne>0
    result=dict(model=name,threshold=th,eligible_events=ne,caught=c,sensitivity=c/ne,alarms=a,false_alarms=f,boundary_unmatched=int(df.boundary_unmatched.sum()),far_day=f*24/h,hours=h,time_in_warning_pct=100*df.warning.sum()/(h*3600),median_lead_min=float(np.median(leads)) if leads else None,mean_lead_min=float(np.mean(leads)) if leads else None)
    return result,details

def window_metrics(rows,role):
    out=[]
    for name in MODELS:
        yy=[]; pp=[]
        for r in rows:
            mask=np.isin(r['y'],[0,1]); yy.append(r['y'][mask]==1); pp.append(r['scores'][name][mask])
        y=np.concatenate(yy); p=np.concatenate(pp); out.append(dict(model=name,windows=len(y),prevalence=y.mean(),auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p)))
    pd.DataFrame(out).to_csv(OUT/f'{role}_WINDOW_METRICS.csv',index=False)
    states=[]
    for c,state in enumerate(['normal','preictal','ictal','postictal']):
        yy=[]; pp=[]
        for r in rows:
            mask=r['y']>=0; yy.append(r['y'][mask]==c); pp.append(r['multi'][mask,c])
        y=np.concatenate(yy); p=np.concatenate(pp); states.append(dict(state=state,positives=y.sum(),prevalence=y.mean(),auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p)))
    pd.DataFrame(states).to_csv(OUT/f'{role}_STATE_METRICS.csv',index=False); return out,states

val_ledger=infer('val'); va=read_scores('val'); assert sum(len(r['eligible']) for r in va)==35
val_window,val_states=window_metrics(va,'val'); FP=OUT/'FROZEN_ALARM_POLICIES.json'
if FP.exists():
    frozen=load(FP); assert frozen['protocol']==PH and frozen['models']==modelhash and frozen['validation_files']==val_ledger['files']
else:
    grid=[]; policies=[]
    for name in MODELS:
        candidates=[]
        for th in CFG['thresholds']+[None]:
            res,_=metric(va,name,th); candidates.append(res); say('VAL',name,th,res['caught'],res['far_day'])
        grid+=candidates
        for budget in CFG['budgets']:
            selected=min((x for x in candidates if x['far_day']<=budget),key=lambda x:(-x['sensitivity'],x['far_day'],x['time_in_warning_pct'])); policies.append({**selected,'budget':budget})
    pd.DataFrame(grid).to_csv(OUT/'VALIDATION_THRESHOLD_GRID.csv',index=False)
    frozen=dict(protocol=PH,models=modelhash,validation_files=val_ledger['files'],policies=policies,selection='validation_only_max_sensitivity_then_lower_far_and_warning'); save(FP,frozen)
assert len(frozen['policies'])==9
pd.DataFrame(frozen['policies']).to_csv(OUT/'SELECTED_VALIDATION_POLICIES.csv',index=False)
del va; gc.collect(); backup('05_validation_policies_frozen')

# Holdout previously observed in retrospective analysis; this is follow-up robustness, not untouched confirmation.
assert all(digest(CK/f'{n}.keras')==modelhash[n] for n in MODELS)
guard(OUT/'TEST_PROTOCOL.json',dict(protocol=PH,policy_sha256=digest(FP),models=modelhash,prior_test_results_known=True))
test_ledger=infer('test'); te=read_scores('test'); assert sum(len(r['eligible']) for r in te)==53
win,states=window_metrics(te,'test'); results=[]; all_runs=[]; primary_runs={}; rng=np.random.default_rng(42); patients=roles['test']; draws=rng.integers(0,len(patients),(2000,len(patients)))
for pol in frozen['policies']:
    name=pol['model']; budget=pol['budget']; res,detail=metric(te,name,pol['threshold']); res['budget']=budget; res['validation_far_day']=pol['far_day']; res['validation_sensitivity']=pol['sensitivity']
    df=pd.DataFrame(detail); a=df.groupby('subject')[['events','caught','fa','hours','warning']].sum().reindex(patients,fill_value=0).to_numpy(float); b=a[draws].sum(axis=1)
    for metric_name,num,den in [('sensitivity',b[:,1],b[:,0]),('far_day',24*b[:,2],b[:,3]),('time_in_warning_pct',100*b[:,4],3600*b[:,3])]:
        z=np.divide(num,den,out=np.full(len(num),np.nan),where=den>0); res[metric_name+'_ci']=np.nanpercentile(z,[2.5,97.5]).tolist()
    results.append(res); all_runs.extend([{**x,'model':name,'budget':budget} for x in detail]);
    if budget==3.: primary_runs[name]=detail
    say('TEST',name,budget,pol['threshold'],res['caught'],'/',res['eligible_events'],'FA/day',res['far_day'])
pd.DataFrame(results).to_csv(OUT/'TEST_EVENT_RESULTS.csv',index=False); pd.DataFrame(all_runs).to_csv(OUT/'TEST_PER_RECORDING.csv',index=False)
primary=[r for r in results if r['budget']==3.]; pd.DataFrame(primary).to_csv(OUT/'PRIMARY_TEST_RESULTS.csv',index=False); backup('06_test_complete')

# Count- and refractory-matched random alarms, per recording; no seizure timing in sampling.
rng=np.random.default_rng(2026); random_summary=[]; simulations=[]; n_sim=2000; recmap={r['recording']:r for r in te}; warmup=69
for res in primary:
    name=res['model']; hits=np.zeros(n_sim,int); warning=np.zeros(n_sim,float)
    for rr in primary_runs[name]:
        count=int(rr['alarms']); r=recmap[rr['recording']]; n=len(r['t']);
        if not count: continue
        length=n-warmup-(count-1)*3599; assert length>=count
        for i in range(n_sim):
            ids=warmup+np.sort(rng.choice(length,count,replace=False))+np.arange(count)*3599; hits[i]+=len(match(r['t'][ids],r['eligible'])); warning[i]+=np.minimum(1800,n-ids).sum()*DT
    ne=res['eligible_events']; hr=res['hours']; actual=res['caught']; rand=hits/ne
    rr=dict(model=name,observed_hits=actual,matched_alarm_count=res['alarms'],random_mean_hits=hits.mean(),random_mean_sensitivity=rand.mean(),random_sensitivity_range=np.percentile(rand,[2.5,97.5]).tolist(),random_probability_zero=(hits==0).mean(),p_superiority=(1+(hits>=actual).sum())/(n_sim+1),random_mean_far_day=((res['alarms']-hits)*24/hr).mean(),random_mean_time_in_warning_pct=(100*warning/(hr*3600)).mean())
    random_summary.append(rr); simulations.extend([dict(model=name,simulation=i,caught=int(hits[i]),warning_seconds=float(warning[i])) for i in range(n_sim)]); say('RANDOM',rr)
pd.DataFrame(random_summary).to_csv(OUT/'RANDOM_BASELINE.csv',index=False); pd.DataFrame(simulations).to_csv(OUT/'RANDOM_SIMULATIONS.csv',index=False)
# Simple publication figures; actual measurements only.
fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(3); ax.bar(x-.18,[v['auroc'] for v in val_window],.36,label='Validation'); ax.bar(x+.18,[v['auroc'] for v in win],.36,label='Test'); ax.axhline(.5,ls='--',color='gray'); ax.set(xticks=x,xticklabels=['Binary attention','Multiscale CNN','Multiclass'],ylim=(0,1),ylabel='AUROC'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'WINDOW_AUROC.png',dpi=300); fig.savefig(OUT/'WINDOW_AUROC.pdf'); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4)); ax.bar(x-.18,[100*v['sensitivity'] for v in primary],.36,label='Observed'); ax.bar(x+.18,[100*v['random_mean_sensitivity'] for v in random_summary],.36,label='Matched random'); ax.set(xticks=x,xticklabels=['Binary attention','Multiscale CNN','Multiclass'],ylabel='Event sensitivity (%)'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'EVENT_BASELINE.png',dpi=300); fig.savefig(OUT/'EVENT_BASELINE.pdf'); plt.close(fig)
status=dict(status='COMPLETE',experiment='causal_preprocessing_followup',protocol=PH,recordings=354,patients=94,annotated_seizures=208,continuous_windows=int(offsets[-1]),test_patients=31,test_recordings=114,test_eligible_events=53,validation_window=val_window,test_window=win,test_states=states,primary_results=primary,random_baseline=random_summary,all_policies=results,limitations=['Prior retrospective test results known; not untouched confirmation.','Released relative timeline assumed synchronized; no independent physical clock verification.','Different physical-unit groups normalized separately; conversion factors not verified. Rare unit groups may have only one training patient.','No EEG waveform input.','Unmatched alarms include recording-boundary alarms.','Percentile patient bootstrap can degenerate with zero successful forecasts.','Random baseline matches counts and refractory separation, not exact warning exposure.'])
for r in primary:
    if r['caught']==0: r['illustrative_binomial_upper_one_sided_95']=float(beta.ppf(.95,1,r['eligible_events']))
save(OUT/'FINAL_STATUS.json',status); backup('07_COMPLETE')
say('\nFINAL WINDOW RESULTS\n',pd.DataFrame(win).to_string(index=False)); say('\nFINAL PRIMARY EVENT RESULTS\n',pd.DataFrame(primary).to_string(index=False)); say('\nFINAL RANDOM BASELINE\n',pd.DataFrame(random_summary).to_string(index=False)); say('COMPLETE. SAVED NOTEBOOK OUTPUT MUST INCLUDE:',OUT,ROOT/'FORECAST_OVERNIGHT_COMPACT.zip')
