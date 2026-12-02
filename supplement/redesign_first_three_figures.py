"""Vector figures for the SeizeIT2 study. All diagram glyphs are schematic,
not observed signal samples or learned feature/attention values."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Polygon, Circle
from matplotlib.lines import Line2D

F=Path(__file__).resolve().parent.parent/'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white','mathtext.fontset':'dejavusans'})
INK='#183043'; MUT='#536979'; GRID='#CBD6DF'; LIGHT='#F1F5F8'; BLUE='#286C96'; TEAL='#168078'; AMBER='#B96B30'; PURPLE='#7662A8'; RED='#B84A50'; DARK='#33485A'; TRAIN='#286C96'; VAL='#B96B30'; TEST='#168078'

def canvas(w,h,Y):
    fig=plt.figure(figsize=(w,h)); ax=fig.add_axes([.025,.025,.95,.95]); ax.set(xlim=(0,100),ylim=(0,Y)); ax.axis('off'); return fig,ax

def tx(ax,x,y,s,sz=11,c=INK,b=False,ha='left',va='center',**kw):
    return ax.text(x,y,s,fontsize=sz,color=c,fontweight='bold' if b else 'normal',ha=ha,va=va,linespacing=1.22,**kw)

def line(ax,a,b,c=GRID,lw=1,ls='-',z=1):
    ax.plot([a[0],b[0]],[a[1],b[1]],color=c,lw=lw,ls=ls,solid_capstyle='round',zorder=z)

def arrow(ax,a,b,c=MUT,lw=1.5,style='-|>',z=3):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=10,linewidth=lw,color=c,shrinkA=0,shrinkB=0,zorder=z))

def rect(ax,x,y,w,h,fc,ec='none',lw=.8,alpha=1,z=1):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw,alpha=alpha,zorder=z))

def section(ax,y,letter,title,subtitle=None):
    tx(ax,0.7,y,letter,13,BLUE,True); tx(ax,4.0,y,title,13,INK,True)
    if subtitle: tx(ax,99.3,y,subtitle,9.4,MUT,ha='right')
    line(ax,(.7,y-2),(99.3,y-2),GRID,.8)

def save(fig,name):
    fig.savefig(F/f'{name}.pdf',pad_inches=.02)
    fig.savefig(F/f'{name}.png',dpi=400,pad_inches=.02)
    plt.close(fig)

# FIGURE 1: cohort provenance and independent computational decision protocol.
fig,ax=canvas(9.2,6.578,73)
section(ax,71,'A','Cohort construction and patient-disjoint roles')
for x,num,caption in [(1.3,'116','participants'),(13.4,'403','recordings'),(25.6,'374','annotated seizures')]:
    tx(ax,x,64.7,num,20,INK,True); tx(ax,x,61.6,caption,9.5,MUT)
tx(ax,1.3,67.4,'Cache-linked source cohort',10.2,MUT,True)
arrow(ax,(40,64.5),(52,64.5),BLUE,1.7); tx(ax,46,67.2,'Target selection',9.5,BLUE,True,ha='center')
for x,num,caption in [(55,'94','participants'),(68,'354','recordings'),(81,'208','target seizures')]:
    tx(ax,x,64.7,num,20,TEAL,True); tx(ax,x,61.6,caption,9.5,MUT)
tx(ax,55,67.4,'Motor-target analysis cohort',10.2,TEAL,True)
# patient count partition proportional, with explicit denominators
left=1.3; total=97.4
for n,name,sub,col in [(39,'TRAIN','155 runs  /  114 events',TRAIN),(24,'VAL.','85 runs  /  38 events',VAL),(31,'TEST','114 runs  /  56 events',TEST)]:
    w=total*n/94
    rect(ax,left,52.5,w-.5,6.3,col)
    tx(ax,left+1.1,56.5,f'{name}  ·  {n} patients',11,'white',True)
    tx(ax,left+1.1,54.2,sub,9.6,'white')
    left+=w
tx(ax,1.3,50.7,'One fixed patient-role assignment; no overlap.  Same partition for both analyses.',10.2,MUT)
section(ax,47.7,'B','Two preprocessing and training branches','Independent model fitting')
# Use open columns, not monolithic boxes.
for x,col,title in [(1.3,AMBER,'Retrospective reference'),(51,TEAL,'Causal follow-up')]:
    rect(ax,x,41.2,47.8,3.1,col)
    tx(ax,x+1.0,42.75,title,11.5,'white',True)
    line(ax,(x+2.0,39.5),(x+2.0,26.8),col,1.3)
rows1=[('Existing cache','50 Hz · 14 input channels'),('Offline transformations','Forward–backward filters; robust scaling'),('Reference classifiers','Train separately on the fixed training role')]
rows2=[('Raw EDF · run-relative timeline','ECG / EMG 256 Hz; movement 25 Hz'),('Forward filters + past-sample selection','ECG 0.5–10 Hz; EMG 20 Hz; movement 10 Hz'),('Frozen training normalization','20 channel-unit groups; absent slots = 0')]
for x,col,rows in [(1.3,AMBER,rows1),(51,TEAL,rows2)]:
    for y,(head,body) in zip([38.5,33.6,28.7],rows):
        ax.add_patch(Circle((x+2,y),.57,fc='white',ec=col,lw=1.5,zorder=3));tx(ax,x+4.0,y+.75,head,10.7,INK,True);tx(ax,x+4.0,y-1.15,body,9.5,MUT)
line(ax,(49.8,26.2),(49.8,44.3),GRID,.8)
# shared recipe below lanes
rect(ax,1.3,22.1,97.4,3.0,LIGHT); tx(ax,50,23.6,'Both branches: 1 s windows (50 × 14) · 0.5 s hop · three separately trained architectures',10.8,INK,True,ha='center')
section(ax,19.2,'C','From continuous scores to frozen event-level evaluation')
xs=[1.3,35,68.7]; ws=30
for x,c,tag,title,body in [(xs[0],TRAIN,'01  TRAIN','Fit classifiers','Training-only model fitting\nValidation selects checkpoints'),(xs[1],VAL,'02  VALIDATE','Select warning policies','7 of 10 scores; 30 s persistence\n30 min refractory; 1 / 3 / 5 FA per 24 h'),(xs[2],TEST,'03  TEST','Replay frozen policies','53 eligible target seizures\n448.90 valid monitoring hours')]:
    rect(ax,x,14.5,ws,2.5,c);tx(ax,x+1,15.75,tag,10,'white',True)
    tx(ax,x,12.4,title,12,INK,True);tx(ax,x,9.0,body,10,MUT)
arrow(ax,(31.8,13),(34.2,13),MUT,1.3);arrow(ax,(65.4,13),(67.9,13),MUT,1.3)
line(ax,(1.3,5.9),(98.7,5.9),GRID,.8)
tx(ax,1.3,4.1,'Outcome audit',10.7,BLUE,True);tx(ax,21,4.1,'AUROC / average precision  ·  sensitivity / FAR / time in warning  ·  matched random alarms',10.0,INK)
tx(ax,1.3,1.3,'The causal branch reuses the previously examined holdout: a robustness analysis, not external validation.',9.4,MUT)
save(fig,'fig1_workflow')

# FIGURE 2: labels, timestamps, and warning exposure distinguished explicitly.
fig,ax=canvas(9.2,4.508,49)
section(ax,47,'A','Seizure-relative supervision and allowable alarm times')
# deliberately schematic non-linear horizontal spacing; boundary labels remain exact.
bounds=[1.5,13.5,55,64,76,89,98.5]
segments=[('Background', '#D9E3EA', INK),('Preictal','#F0D09E',INK),('Excluded','#D1D5D9',INK),('Ictal','#B84A50','white'),('Postictal','#A9D3CB',INK),('Background','#D9E3EA',INK)]
for i,(name,col,fg) in enumerate(segments):
    a,b=bounds[i:i+2];rect(ax,a,33.6,b-a,5,col,'white',1.1)
    tx(ax,(a+b)/2,36.1,name,10 if i not in (0,5) else 8.7,fg,True,ha='center')
# onset and offset visual anchor, no overlapped ticks
for x,label in zip(bounds[1:-1],['Onset − 15 min','Onset − 1 min','Onset','Offset','Offset + 10 min']):
    line(ax,(x,33.6),(x,31.8),DARK,.85)
    tx(ax,x,30.5,label,9.0,INK,ha='center')
# exact endpoint labels: bracket caption identifies inclusive match vs half-open label.
arrow(ax,(13.5,41.6),(55,41.6),BLUE,1.5,style='<->')
tx(ax,34.25,43.2,'Valid alarm times: 1–15 min (inclusive)',11,BLUE,True,ha='center')
line(ax,(59.5,38.6),(65.8,40.8),MUT,.8)
tx(ax,65.8,42.7,'Final minute\nnot labeled preictal',9.1,MUT,ha='center')
tx(ax,1.5,27.5,'Labels use the window completion time; interval widths are schematic, including the ictal duration.',9.7,MUT)
section(ax,23.7,'B','Window construction')
# Left half, actual overlapping windows schematic.
# scale 10 units per .5s, windows 20 units, three starts.
for y,start,tag in [(17.8,3,'$w_0$'),(13.9,13,'$w_1$'),(10.0,23,'$w_2$')]:
    rect(ax,start,y-1.05,20,2.1,'#E1EDF3',BLUE,1.0)
    for xx in np.linspace(start,start+20,11)[1:-1]: line(ax,(xx,y-1),(xx,y+1),'#B2C9D9',.55)
    tx(ax,start+10,y,tag,10.4,INK,True,ha='center')
    ax.scatter([start+20],[y],s=21,color=BLUE,zorder=4)
    line(ax,(start+20,y-1.2),(start+20,7.0),BLUE,.7,ls=':')
for x,l in [(3,'0'),(13,'0.5'),(23,'1.0'),(33,'1.5'),(43,'2.0 s')]:
    tx(ax,x,5.7,l,9.1,MUT,ha='center')
line(ax,(3,7.0),(43,7.0),DARK,.9)
tx(ax,3,20.5,'50 samples × 14 channels  ·  0.5 s hop',10.2,INK,True)
tx(ax,3,2.6,'●  Score timestamp = end of the observed window',9.3,BLUE)
# right half: exposure vs event matching
line(ax,(49,1),(49,21.6),GRID,.9)
tx(ax,51,23.7,'C',13,BLUE,True); tx(ax,54.3,23.7,'Warning exposure and event matching',12.0,INK,True)
xa,xb,xc=53,60,97
rect(ax,xa,14.3,xc-xa,3.2,'#DAE7EF');rect(ax,xb,14.3,xc-xb,3.2,'#AAD3CB')
for x,l in [(xa,'Alarm'),(xb,'+1 min'),(xc,'+15 min')]:
    line(ax,(x,14.3),(x,12.9),DARK,.8);tx(ax,x,11.5,l,9.2,INK,ha='center')
arrow(ax,(xa,18.5),(xc,18.5),BLUE,1.2,style='<->')
tx(ax,(xa+xc)/2,19.5,'Time in warning: 0–15 min',10.0,BLUE,True,ha='center')
arrow(ax,(xb,9.3),(xc,9.3),TEAL,1.4,style='<->');tx(ax,(xb+xc)/2,7.6,'Eligible seizure onset: +1 to +15 min',10,TEAL,True,ha='center')
tx(ax,51,3.7,'One alarm ↔ at most one eligible seizure.\nExposure clipped to valid recording coverage.',9.5,MUT)
save(fig,'fig2_timeline')

# FIGURE 3: scientific tensor and operator diagrams, dimensions from actual code.
def tensor(ax,x,y,w,h,c,depth=3,grid=False):
    # x,y denotes front-plane lower-left, depth drawn up-right.
    for i in range(depth-1,-1,-1):
        d=i*.66
        rect(ax,x+d,y+d,w,h,'white' if i else c,c,.9,z=3+depth-i)
    if grid:
        for k in range(1,5): line(ax,(x+w*k/5,y),(x+w*k/5,y+h),'white',.6,z=9)
        for k in range(1,5): line(ax,(x,y+h*k/5),(x+w,y+h*k/5),'white',.6,z=9)

def stage(ax,x,y,name,desc,sz=10.1):
    tx(ax,x,y,name,11.0,INK,True,ha='center');tx(ax,x,y-3.25,desc,sz,MUT,ha='center')

def dense(ax,x,y,heights,col):
    for i,h in enumerate(heights):
        xx=x+i*3.2;rect(ax,xx,y-h/2,1.8,h,'#E0EAF0',col,.9,z=3)
        if i>0:arrow(ax,(xx-1.4,y),(xx-.1,y),MUT,.85)

fig,ax=canvas(9.2,6.67,74)
section(ax,72,'A','CNN–BiLSTM–attention family','Two separately fitted models')
# same axis horizontal pipeline. y center 54.5, glyph labels at 45/41
# input 50 x 14
tensor(ax,2.2,51.2,6.4,8.4,BLUE,2,True)
arrow(ax,(10.1,55.3),(13.1,55.3))
# feature tensors and shrink dimensions
for x,w,h,y,dim in [(14,7.2,7.0,52,'25 × 64'),(26.2,6.4,5.0,53,'12 × 128')]:
    tensor(ax,x,y,w,h,'#70A3BF',3,False);tx(ax,x+w/2,62.2,dim,10.2,BLUE,True,ha='center')
arrow(ax,(23,55.3),(25.3,55.3))
arrow(ax,(34.3,55.3),(38.0,55.3))
# bidirectional recurrent sequence forward backward rows
for j in range(4):
    x=39+j*3.3
    for yy,co in [(57.9,BLUE),(52.4,TEAL)]:
        ax.add_patch(FancyBboxPatch((x,yy-1.15),2.4,2.3,boxstyle='round,pad=.05,rounding_size=.5',fc='white',ec=co,lw=1.05,zorder=4))
        tx(ax,x+1.2,yy,'h',9.5,co,True,ha='center',zorder=5)
    if j<3:
        arrow(ax,(x+2.4,57.9),(x+3.3,57.9),BLUE,.9)
        arrow(ax,(x+3.3,52.4),(x+2.4,52.4),TEAL,.9)
tx(ax,45.0,62.2,'12 × 128',10.2,BLUE,True,ha='center')
arrow(ax,(51.7,55.3),(55.0,55.3))
# symbolic attention weights no empirical claim
for j,h in enumerate([2.0,4.1,2.7,5.3]):
    xx=55.6+j*1.9;rect(ax,xx,53.0,1.25,h,'#A8C9C4',TEAL,.6)
line(ax,(55.2,52.9),(63.3,52.9),MUT,.7)
tx(ax,59.3,62.2,'128',10.2,TEAL,True,ha='center')
tx(ax,59.2,50.7,r'$z=\sum_i a_i h_i$',10,TEAL,ha='center')
arrow(ax,(63.8,55.3),(67,55.3))
dense(ax,67.4,55.3,[7.2,4.5],PURPLE)
arrow(ax,(72.9,55.3),(77,55.3))
# output heads, branches are independently trained
line(ax,(77,55.3),(79.3,55.3),MUT,1.2);line(ax,(79.3,55.3),(79.3,59.1),MUT,1.2);line(ax,(79.3,55.3),(79.3,50.9),MUT,1.2)
arrow(ax,(79.3,59.1),(81.2,59.1));arrow(ax,(79.3,50.9),(81.2,50.9))
rect(ax,81.6,56.4,17.4,5.6,'#E2F0ED');rect(ax,81.6,47.6,17.4,6.2,'#E9E5F3')
tx(ax,82.5,60.6,'Binary · sigmoid',10.0,TEAL,True);tx(ax,82.5,57.9,'145,537 parameters',9.4,INK)
tx(ax,82.5,52.3,'4-state · softmax',10.0,PURPLE,True);tx(ax,82.5,49.2,'145,636 parameters',9.4,INK)
stage(ax,5.8,46.6,'Input','50 × 14\n1 s observed',9.4)
stage(ax,23.1,46.6,'Conv blocks × 2','k = 3; 64 → 128 filters\nBN · ReLU · pool 2\nSpatial dropout 0.2',9.3)
stage(ax,45.0,46.6,'BiLSTM','64 per direction\nDropout 0.2',9.5)
stage(ax,59.2,46.6,'Attention','Additive (64)\nWeighted sum',9.4)
stage(ax,70.3,46.6,'Dense','64 → 32\nDropout 0.5',9.4)
tx(ax,89.9,45.0,'Forecast score:\npreictal output',9.4,MUT,ha='center')
section(ax,36.5,'B','ChronoNet-style multiscale CNN','No recurrent layers')
# three inception-like blocks with an explicit branch expansion; x range 12-58
# input tensor
for x in [2.2]: tensor(ax,x,15.3,6.4,8.4,BLUE,2,True)
arrow(ax,(10.2,19.5),(12.4,19.5))
# expanded first parallel block shown in a light shaded band; fine separation
rect(ax,12.5,8.7,42.8,22.6,'#F1F5F8',GRID,.7)
tx(ax,13.7,29.7,'Parallel convolution block  × 3',11.1,INK,True)
tx(ax,13.7,27.4,'Same padding; each branch has 32 filters',9.5,MUT)
line(ax,(12.4,19.5),(15,19.5),MUT,1.3);line(ax,(15,12.8),(15,24.0),MUT,1.1)
for yy,k,col in [(24,2,BLUE),(18.4,4,TEAL),(12.8,8,PURPLE)]:
    arrow(ax,(15,yy),(17,yy),MUT,1)
    # visual kernels differing width, not a feature map
    for q in range(k): rect(ax,17.5+q*.67,yy-.68,.55,1.36,col,col,.4)
    tx(ax,24.0,yy+.6,f'Conv1D k={k}',10.2,INK,True)
    tx(ax,24.0,yy-1.15,'BN → ReLU',9.3,MUT)
    arrow(ax,(35.4,yy),(39.5,yy),MUT,1)
line(ax,(39.5,12.8),(39.5,24),MUT,1.15)
arrow(ax,(39.5,19.5),(41.2,19.5),MUT,1)
tensor(ax,42,16.2,6.1,4.6,'#70A3BF',3,False)
tx(ax,46.5,24.9,'Concatenate',10.2,BLUE,True,ha='center');tx(ax,46.5,22.9,'50 × 96',9.6,INK,ha='center')
tx(ax,46.5,12.3,'Spatial\ndropout 0.2',9.2,MUT,ha='center')
arrow(ax,(51.2,19.5),(59.5,19.5),MUT,1.3)
# global average pooling glyph + dense and score
for i in range(5): rect(ax,60.5+i*1.08,17.4,.8,4.2,'#B5D4D0',TEAL,.6)
arrow(ax,(66.3,19.5),(69.0,19.5))
dense(ax,69.6,19.5,[7.5],PURPLE)
arrow(ax,(72.0,19.5),(78.7,19.5))
rect(ax,79.5,15.4,19.5,8.2,'#E2F0ED');tx(ax,89.25,21.5,'Binary · sigmoid',10.9,TEAL,True,ha='center');tx(ax,89.25,18.4,'105,985 parameters',10,INK,ha='center')
tx(ax,5.8,11.2,'Input',10.5,INK,True,ha='center');tx(ax,5.8,9.2,'50 × 14',9.3,MUT,ha='center')
tx(ax,63.3,12.5,'GAP',10.5,INK,True,ha='center');tx(ax,62.6,10.0,'96 features',9.3,MUT,ha='center')
tx(ax,73.2,12.5,'Dense 128',10.1,INK,True,ha='center');tx(ax,73.2,10.0,'Dropout 0.3',9.3,MUT,ha='center')
line(ax,(.7,6.5),(99.3,6.5),GRID,.8)
tx(ax,.9,4.5,'Shape: time steps × feature channels; BN = batch normalization; GAP = global average pooling.',9.8,MUT)
tx(ax,.9,2.2,'Feature tensors, recurrent states and attention weights are schematic. They do not depict measured activations.',9.4,MUT)
save(fig,'fig3_architectures')
