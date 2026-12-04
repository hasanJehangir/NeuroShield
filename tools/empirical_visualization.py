import ast
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D

ROOT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
REPO = Path(__file__).resolve().parents[1]
OUT = WORK / "original_scientific_figures"
OUT.mkdir(parents=True, exist_ok=True)

source_path = REPO / "experiments/causal_forecasting_pipeline.py"
tree = ast.parse(source_path.read_text())
env = dict(np=np, pd=pd, ast=ast, re=re, Path=Path)

def run_nodes(nodes):
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(source_path), "exec"), env)

def names_assigned(node):
    if isinstance(node, ast.Assign):
        return {target.id for target in node.targets if isinstance(target, ast.Name)}
    return set()

needed = {"CFG", "CHANNELS", "FS", "WIN", "HOP", "MODELS", "SCORE_KEYS", "RECOVERED", "roles", "lock"}
run_nodes([node for node in tree.body if names_assigned(node) & needed])
# The original definitions for event matching, state labels and architectures.
defs = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
run_nodes([defs[name] for name in ("source_path", "parse", "category", "labels")])
cfg = env["CFG"]
fs, win, hop = env["FS"], env["WIN"], env["HOP"]
channels = env["CHANNELS"]
models = env["MODELS"]
split = env["RECOVERED"]
lock = env["lock"]
lock_bytes = json.dumps(lock, indent=2).encode()
lock_hash = hashlib.sha256(lock_bytes).hexdigest()
assert lock_hash == "46bc6a76a4e10efd1e358779ebb0995a9934c1a67e449299c7824d980ee7a665"

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def find_files(name):
    return sorted({p for p in ROOT.rglob(name) if p.is_file()} |
                  {p for p in (WORK / "FORECAST_OVERNIGHT").rglob(name) if p.is_file()})

def unique_file(name):
    hits = find_files(name)
    if len(hits) > 1:
        hashes = {digest(p) for p in hits}
        if len(hashes) != 1:
            raise RuntimeError(f"Multiple different {name} files: {hits}")
    return hits[0] if hits else None

# Restore compact saved run, when attached. No raw arrays or archives are published.
compact = unique_file("FORECAST_OVERNIGHT_COMPACT.zip")
if compact:
    recovered = WORK / "FORECAST_OVERNIGHT"
    recovered.mkdir(exist_ok=True)
    with zipfile.ZipFile(compact) as archive:
        for entry in archive.infolist():
            target = (recovered / entry.filename).resolve()
            if not target.is_relative_to(recovered.resolve()):
                raise ValueError("Unsafe ZIP entry")
            if entry.is_dir():
                continue
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, target.open("wb") as dst:
                import shutil
                shutil.copyfileobj(src, dst)

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .7, "pdf.fonttype": 42,
                     "savefig.dpi": 400, "figure.facecolor": "white"})

provenance = {"source_sha256": digest(source_path), "split_sha256": lock_hash,
              "figures": {}, "warnings": []}
def save(fig, name, origin):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(OUT / (name + ".png"), bbox_inches="tight")
    plt.close(fig)
    provenance["figures"][name] = origin
    print("Saved", name)

def warn(message):
    provenance["warnings"].append(message)
    print("NOTE:", message)

# Obtain the actual cohort manifest from the saved run, or rerun the original
# annotation-matching section without any model fitting or signal preprocessing.
manifest_file = unique_file("recording_manifest.json")
manifest = None
old_index = unique_file("cache_index.csv")
if manifest_file:
    manifest = read_json(manifest_file)
    protocol_path = manifest_file.parent / "PROTOCOL.json"
    if protocol_path.exists():
        assert read_json(protocol_path)["manifest"] == digest(manifest_file)
    manifest_origin = str(manifest_file)
elif old_index:
    raw_dirs = sorted({p.parent for p in ROOT.rglob("sub-002")
                       if p.is_dir() and (p / "ses-01" / "eeg").is_dir()})
    if len(raw_dirs) == 1:
        env.update(idxpath=old_index, RAW=raw_dirs[0],
                   CACHE=WORK / "FORECAST_OVERNIGHT" / "cache")
        # Select the original manifest initialization, loop and cohort assertion.
        start = next(i for i,n in enumerate(tree.body) if "manifest" in names_assigned(n))
        stop = next(i for i,n in enumerate(tree.body) if "MP" in names_assigned(n))
        # The final validation loop uses say(), not training.
        env["say"] = print
        run_nodes(tree.body[start:stop])
        manifest = env["manifest"]
        manifest_origin = "Rebuilt by original manifest code using " + str(old_index) + " and " + str(raw_dirs[0])
if manifest is not None:
    assert {r["recording"]: [r["split"], r["n_samples"]] for r in manifest} == split
    rows = pd.DataFrame([{**r, "events":len(r["motor_events"])} for r in manifest])
else:
    # Exact per-recording sample counts and split assignments preserved in source.
    rows = pd.DataFrame([{"recording":k, "subject":k.split("_")[0],
                          "split":v[0], "n_samples":v[1]} for k,v in split.items()])
    manifest_origin = "Original source RECOVERED assignment; event counts unavailable"
    warn("Attach cache-neuro and the original SeizeIT2 dataset (or recording_manifest.json) for annotation-level figures.")
rows["hours"] = rows["n_samples"] / fs / 3600
roles = ["train","val","test"]
colors = dict(train="#32648c", val="#878787", test="#a44d45")

# Figure 1: observed patient-level monitoring exposure and recording-duration
# distributions; no manually entered totals.
patient = rows.groupby(["split","subject"],as_index=False)["hours"].sum()
fig, ax = plt.subplots(2,1,figsize=(5.0,6.6),layout="constrained")
for i, role in enumerate(roles):
    a = np.sort(patient.loc[patient.split==role,"hours"].to_numpy())
    ax[0].plot(a, np.arange(1,len(a)+1)/len(a),drawstyle="steps-post",
               color=colors[role],label=f"{role.capitalize()} (n={len(a)})")
    b = rows.loc[rows.split==role,"hours"].to_numpy()
    ax[1].boxplot(b,positions=[i],widths=.48,showfliers=False,
                  medianprops={"color":colors[role]},boxprops={"color":colors[role]})
    jitter = np.linspace(-.17,.17,len(b))
    ax[1].scatter(i+jitter,np.sort(b),s=6,alpha=.35,color=colors[role],edgecolors="none")
ax[0].set(xlabel="Total recording duration per patient (h)",ylabel="Empirical cumulative fraction",title="(A) Patient-level monitoring exposure")
ax[0].legend(frameon=False,fontsize=8)
ax[1].set(xticks=range(len(roles)),xticklabels=[r.capitalize() for r in roles],
          ylabel="Recording duration (h)",title="(B) Duration of individual recordings")
save(fig,"fig1_cohort_data",manifest_origin)

chosen = None
# Figure 2: original stored physiological data and actual state labels.
# Prefer a verified causal cache, otherwise use the historical input cache.
if manifest:
    causal_status = unique_file("CAUSAL_CACHE_STATUS.json")
    cache_meta = read_json(causal_status) if causal_status else None
    candidates = []
    for r in sorted(manifest,key=lambda a:a["recording"]):
        if r["split"]!="test":
            continue
        times, labels = env["labels"](r)
        for e in sorted(r["motor_events"],key=lambda a:a["onset"]):
            start = e["onset"] - cfg["lead_max"]
            end = e["onset"] - cfg["lead_min"]
            mask = (times>=start)&(times<end)
            if start>=times[0] and mask.any() and np.all(labels[mask]==1) and e["offset"]+600<=times[-1]:
                candidates.append((r,e))
    chosen = None
    for r,e in candidates:
        key = r["recording"]
        causal = causal_status.parent/"cache"/(key+".npy") if causal_status else None
        old = old_index.parent/(key+".npy") if old_index else None
        if causal and causal.exists() and cache_meta["files"].get(key)==digest(causal):
            chosen = (r,e,causal,"Verified causal cache")
            break
        if old and old.exists():
            chosen = (r,e,old,"Historical retrospective input cache")
            break
    if chosen:
        r,e,p,kind = chosen
        x = np.load(p,mmap_mode="r",allow_pickle=False)
        assert x.shape == (r["n_samples"],len(channels))
        onset = e["onset"]
        # Plot an actual segment around the first eligible event with available data.
        ids = np.arange(max(0,int((onset-30)*fs)),min(len(x),int((e["offset"]+15)*fs)))
        t = ids/fs-onset
        times, labels = env["labels"](r)
        fig, ax = plt.subplots(4,1,figsize=(5.1,7.1),layout="constrained")
        for i,(ch,label) in enumerate([(channels.index("ECG SD"),"ECG"),
                                       (channels.index("EMG SD"),"EMG"),
                                       (channels.index("EEG SD ACC X"),"ACC X")]):
            ax[i].plot(t,np.asarray(x[ids,ch],dtype=float),color="#303030",lw=.65)
            ax[i].axvspan(0,e["duration"],color="#bcbcbc",alpha=.35)
            ax[i].axvline(0,color="#a44d45",ls="--",lw=.8)
            ax[i].set(ylabel=label+"\n(scaled)",xlabel="Time from onset (s)" if i==2 else "")
            if i<2: ax[i].tick_params(labelbottom=False)
        sel=(times>=onset-cfg["lead_max"])&(times<=e["offset"]+600)
        ax[3].step((times[sel]-onset)/60,labels[sel],where="post",color="#32648c",lw=1)
        ax[3].axvline(0,color="#a44d45",ls="--",lw=.8)
        ax[3].set(yticks=[-1,0,1,2,3],yticklabels=["Masked","Normal","Preictal","Ictal","Postictal"],
                  xlabel="Time from annotated onset (min)",title="(D) Original window labels")
        fig.suptitle(kind,fontsize=10)
        save(fig,"fig2_original_signals",{"cache":str(p),"cache_sha256":digest(p),
             "recording":r["recording"],"onset":onset,"duration":e["duration"],
             "annotation_source":manifest_origin,"cache_kind":kind})
    else:
        warn("Figure 2 skipped: no eligible held-out recording array found. Attach cache-neuro or the original causal cache.")
else:
    warn("Figure 2 skipped: the original annotation manifest could not be recovered.")

# Figure 3: actual model objects. Load matching original checkpoints if
# available; otherwise instantiate ONLY the unchanged model-building code.
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    env.update(tf=tf,keras=keras,layers=layers)
    run_nodes([defs["TemporalAttention"],defs["build"]])
    expected_hashes = dict(
        binary_attention="9262f9a66ca7223086b4d5a24dd27ebe961759697932c41567a76242dcb75745",
        chrononet="82d3c980dc4a50c778c01c88f13fd613153f7b8aabe5c2febdce342f845c1411",
        multiclass_attention="1e193aeeb5e53ed43344515576f2be38f2f9699d548add9aaf5d3dd99f496e24")
    fig, ax = plt.subplots(len(models),1,figsize=(5.1,8.2),layout="constrained")
    model_origin = {}
    actual_scores = {}
    for i,name in enumerate(models):
        keras.backend.clear_session()
        checkpoint = unique_file(name+".keras")
        verified = bool(checkpoint and digest(checkpoint)==expected_hashes[name])
        if verified:
            model = keras.models.load_model(checkpoint,compile=False)
            model_origin[name] = {"checkpoint":str(checkpoint),"sha256":digest(checkpoint)}
        else:
            model = env["build"](name)
            model_origin[name] = {"source":"Exact original build() function; architecture only, not trained weights"}
            warn(f"{name}: original trained checkpoint unavailable; architecture only.")
        types = {}
        for layer in model.layers:
            typ = layer.__class__.__name__
            types[typ] = types.get(typ,0)+layer.count_params()
        types = {k:v for k,v in types.items() if v}
        names = list(types)
        vals = list(types.values())
        bars = ax[i].barh(names,vals,color="#32648c",height=.65)
        ax[i].invert_yaxis()
        ax[i].bar_label(bars,fmt="%d",padding=3,fontsize=8)
        ax[i].set(xlabel="Parameters summed over layers of each type",
                  title=f"({chr(65+i)}) {name.replace('_',' ')} — {model.count_params():,} parameters",
                  xlim=(0,max(vals)*1.35))
        with (OUT/(name+"_summary.txt")).open("w") as f:
            model.summary(print_fn=lambda line,**kw:f.write(line+"\n"))
        if verified:
            # Distribution of the actual learned trainable weights.
            values = np.concatenate([np.asarray(w).ravel() for w in model.trainable_weights])
            figw, aw = plt.subplots(figsize=(4.4,5.3),layout="constrained")
            aw.hist(values,bins="auto",density=True,color="#32648c")
            aw.set(xlabel="Learned weight value",ylabel="Density",title=name.replace("_"," "))
            save(figw,name+"_learned_weights",model_origin[name])
            if chosen and chosen[3] == "Verified causal cache":
                done = checkpoint.parent / (name + "_DONE.json")
                if done.exists() and read_json(done).get("protocol") == cache_meta.get("protocol"):
                    rec,event,array_path,_ = chosen
                    tscore, yscore = env["labels"](rec)
                    selection = np.flatnonzero((tscore >= event["onset"]-cfg["lead_max"]) & (tscore <= event["offset"]+600))
                    data = np.load(array_path,mmap_mode="r",allow_pickle=False)
                    preds=[]
                    for j in range(0,len(selection),4096):
                        ids=selection[j:j+4096,None]*hop+np.arange(win)[None,:]
                        prediction=model(data[ids].astype(np.float32),training=False).numpy()
                        preds.append(prediction[:,1] if name=="multiclass_attention" else prediction.ravel())
                    actual_scores[name]=(tscore[selection]-event["onset"],np.concatenate(preds))
    save(fig,"fig3_model_layer_parameters",model_origin)
    if actual_scores:
        figp, axes = plt.subplots(len(actual_scores),1,figsize=(5.0,2.5*len(actual_scores)),squeeze=False,layout="constrained")
        for axis,(name,(t,score)) in zip(axes[:,0],actual_scores.items()):
            axis.plot(t/60,score,color="#32648c",lw=.75)
            axis.axvline(0,ls="--",color="#a44d45",lw=.8)
            axis.set(xlabel="Time relative to annotated onset (min)",ylabel="Preictal score",title=name.replace("_"," "),ylim=(0,1))
        save(figp,"original_checkpoint_predictions",{"models":{n:model_origin[n] for n in actual_scores},"recording":chosen[0]["recording"],"cache_sha256":digest(chosen[2])})
    else:
        warn("No verified original checkpoint/causal-cache pair available for actual prediction plots.")
except ImportError:
    warn("Figure 3 skipped: TensorFlow unavailable in this environment.")

# Original training histories, loaded from CSV or parsed directly from the
# recorded successful run. These plots never use copied scalar results.
logfile = unique_file("causal_training_log.md") or unique_file("overnight_console_log.md")
histories = {}
if logfile:
    chunks = re.split(r"TRAINED (?:binary_attention|chrononet|multiclass_attention)",logfile.read_text())
    for name,chunk in zip(models,chunks):
        hist = []
        for line in chunk.splitlines():
            if " - accuracy:" in line and " - val_loss:" in line:
                fields = dict((k,float(v)) for k,v in re.findall(
                    r"\b(accuracy|auc|loss|val_accuracy|val_auc|val_loss): ([\d.]+)",line))
                hist.append(fields)
        if hist:
            histories[name]=pd.DataFrame(hist)
for name in models:
    csv = unique_file(name+"_history.csv")
    if csv:
        histories[name]=pd.read_csv(csv)
if all(n in histories for n in models):
    fig, ax = plt.subplots(len(models),1,figsize=(5.0,7.5),layout="constrained")
    for i,name in enumerate(models):
        h=histories[name]
        metric="auc" if "val_auc" in h else "loss"
        epochs=np.arange(1,len(h)+1)
        ax[i].plot(epochs,h[metric],color="#303030",label="Train",lw=1.15)
        ax[i].plot(epochs,h["val_"+metric],color="#a44d45",label="Validation",lw=1.15)
        best=h["val_"+metric].idxmax() if metric=="auc" else h["val_"+metric].idxmin()
        ax[i].scatter(epochs[best],h.loc[best,"val_"+metric],color="#a44d45",s=20)
        ax[i].set(title=f"({chr(65+i)}) {name.replace('_',' ')}",xlabel="Epoch",ylabel=metric.upper())
        ax[i].legend(frameon=False,fontsize=8)
    save(fig,"training_history_portrait",{"log":str(logfile),"method":"Read saved histories or parse recorded epoch logs"})

(OUT/"figure_provenance.json").write_text(json.dumps(provenance,indent=2))
print("Outputs:",OUT)
