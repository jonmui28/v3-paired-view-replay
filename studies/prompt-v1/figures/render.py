"""Rebuild the MNIST figure set from the frozen results, capture.py and MNIST test data."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import csv
import gzip
import hashlib
import json
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

HOME = Path(__file__).resolve().parent
STUDY = HOME.parent
FIG = HOME / 'panels'
FIG.mkdir(exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument("mnist", type=Path, help="Folder containing both compressed MNIST test archives")
parser.add_argument('--root', type=Path, default=HOME.parent)
args = parser.parse_args()
STUDY = args.root


def read(p):
    return json.loads(p.read_bytes())


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def load_mnist(kind, code, expected):
    blob = (args.mnist / f"t10k-{kind}-idx{code}-ubyte.gz").read_bytes()
    assert hashlib.md5(blob).hexdigest() == expected
    return np.frombuffer(gzip.decompress(blob), np.uint8, offset=16 if code == 3 else 8)


def match(p):
    matrix = np.bincount(10 * y + p, minlength=100).reshape(10, 10)
    _, cols = linear_sum_assignment(-matrix)
    return np.argsort(cols)[p], matrix[:, cols], cols


def percent(values):
    return np.array(values) * 100.0


order = np.random.default_rng(3294).permutation(10000)
images = load_mnist("images", 3, "9fb629c4189551a2d022fa330f9573f3").reshape(-1, 28, 28)[order]
y = load_mnist("labels", 1, "ec29112dd5afa0611ce80d1b7f02629c")[order].astype(int)
grid = np.linspace(0, 1, 20)
rng = np.random.default_rng(173904)
tags = ("quiet", "noisy")
signals = {tag: (y[:, None] * grid + sigma * rng.normal(size=(len(y), 20))).astype(np.float32)
           for tag, sigma in zip(tags, [.1, np.sqrt(.5)])}
arms = ["baseline", "open", "alternative", "explanation"]
names = ["PCA control", "Open exploration", "Avoid PCA", "Explain the measurements"]
views = ["joint", "image", "trace"]
conditions = ["Low noise", "High noise"]
digitcolors = ["#334b91", "#137f9c", "#178067", "#689733", "#b49006", "#df7226",
               "#c44632", "#bf447c", "#774f9f", "#4c2d69"]
ink, soft, rule, accent = "#162942", "#445c73", "#c8d5dc", "#006e67"
pima = {("joint", "quiet"): (96.74, 4.72, 100.), ("joint", "noisy"): (93.15, 7.07, 98.53),
        ("image", "quiet"): (None, None, 79.62), ("image", "noisy"): (None, None, 84.85),
        ("trace", "quiet"): (None, None, 99.98), ("trace", "noisy"): (None, None, 78.33)}
archive = np.load(STUDY / "locked.npz", allow_pickle=False)
assert digest(STUDY / "locked.npz") == read(STUDY / "prediction-lock.json")["locked.npz"]
metadata = read(HOME / "geometry.json")
assert digest(HOME / "geometry.npz") == metadata['outputs']['geometry.npz']
for filename in ("locked.npz", "selection.json", "predict.py"):
    assert digest(STUDY / filename) == metadata["inputs"][filename]
z = np.load(HOME / "geometry.npz", allow_pickle=False)
scores = read(STUDY / "scores.json")
tables = {}
matched = {}
seeds = {}
rows = []
for key, groups in archive.items():
    for j, view in enumerate(views):
        tag = key + "_" + view
        aligned, counts, _ = zip(*(match(x) for x in groups[:, j]))
        tables[tag] = np.stack(counts)
        matched[tag] = np.stack(aligned)
        seeds[tag] = values = np.trace(tables[tag], axis1=1, axis2=2) / 100
        np.testing.assert_allclose(values, percent(scores[tag]["restarts"]), atol=1.e-10, rtol=0)
        for restart, val in enumerate(values):
            rows.append([key.rsplit("_", 1)[0], key.rsplit("_", 1)[1], view, restart, f"{val:.2f}"])
assert len(rows) == 240
with (HOME / "restarts.csv").open("w", newline="") as f:
    csv.writer(f).writerows([["arm", "noise", "inputs", "start", "accuracy_pct"], *rows])
with (HOME / "confusions.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["model", "true_digit", "matched_digit", "total_10_starts", "mean_count", "start_0"])
    for key, series in tables.items():
        assert (series.sum(axis=2) == np.bincount(y)).all()
        for i, j in np.ndindex(10, 10):
            writer.writerow([key, i, j, int(series[:, i, j].sum()), series[:, i, j].mean(), series[0, i, j]])
for d in range(1, 5):
    seeds[f"pc{d}"] = np.array([match(a)[1].trace() / 100 for a in z[f"dim_{d}"]])
with (HOME / "dimensions.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["components", "restart", "accuracy_pct"])
    for d in range(1, 5):
        for run, value in enumerate(seeds[f"pc{d}"]):
            writer.writerow([d, run, f"{value:.2f}"])

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                     "axes.edgecolor": rule, "axes.labelcolor": soft, "text.color": ink,
                     "axes.titlecolor": ink, "xtick.color": soft, "ytick.color": soft,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.linewidth": .65, "xtick.major.size": 2, "ytick.major.size": 2})
pdf = PdfPages(HOME / 'MNIST-comparison.pdf', metadata={"Title": "PIMA and v3 | Paired MNIST measurements",
                                                      "Author":"Research Factory v3"})


def page(code, title, deck, note, height=8.65):
    fig = plt.figure(figsize=(13.2, height), facecolor="white")
    fig.text(.05, 1-.40/height, "RESEARCH FACTORY    /    V3     +     PIMA                                      MNIST    /    PAIRED MEASUREMENTS",
             color=accent, size=9, weight="bold")
    fig.text(.95, 1-.4/height, code.upper(), ha="right", weight="bold", size=10, color=accent)
    fig.text(.05, 1-.88/height, title, size=21, weight="bold")
    fig.text(.05, 1-1.22/height, deck, size=10.6, color=soft)
    fig.add_artist(plt.Line2D([.05,.95],[1-1.43/height]*2, lw=1, color=rule))
    fig.add_artist(plt.Line2D([.05,.95],[.74/height]*2, lw=.8, color=rule))
    fig.text(.05,.45/height,note,fontsize=9.1,va="center",color=soft,linespacing=1.45)
    return fig


def emit(fig, fname):
    fig.savefig(FIG / (fname + ".png"), dpi=220, facecolor="white")
    if pdf is not None:
        pdf.savefig(fig, dpi=245)
    plt.close(fig)


def axes(fig, x, y0, w, h):
    return fig.add_axes([x, y0, w, h])


def label(fig, x, y0, s, size=11, color=ink, weight="normal", **kw):
    fig.text(x, y0, s, fontsize=size, color=color, fontweight=weight, **kw)


def axis(ax):
    ax.set_axisbelow(True)
    ax.grid(color="#e1e9f0", lw=.6)
    ax.tick_params(labelsize=8)


def legend(fig, height, x=.52, dx=.041):
    label(fig, x-.018, height, "True digit", 9, soft, ha="right", va="center")
    for c in range(10):
        label(fig, x+c*dx, height, str(c), 11, digitcolors[c], "bold", va="center")


def setup():
    f = page("Figure 2", "One digit, two measurements",
             "Each image is paired with a synthetic 20-point trace. The digit determines the slope, so the second measurement carries class information.",
             "The example uses the first test image of each digit in the shuffled archive. We use independent Gaussian draws at the two noise levels.\n"
             "The coordinator generated the traces. Fitting used the paired arrays without the digit labels. Source: PIMA, Section 3.1 and Figure 2.", 7.55)
    ids = [np.flatnonzero(y == k)[0] for k in range(10)]
    label(f,.05,.758,"Handwritten images",13,ink,"bold")
    label(f,.95,.758,"Same specimen in each panel",10,soft,ha="right")
    for k, idx in enumerate(ids):
        ax = axes(f, .055+.0903*k, .607, .075, .132)
        ax.imshow(images[idx], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.axis("off")
        label(f, .0925+.0903*k, .568, str(k), 12, digitcolors[k], "bold", ha="center")
    for c, tag in enumerate(tags):
        ax = axes(f,.098+c*.472,.189,.378,.291)
        axis(ax)
        for k, idx in enumerate(ids):
            ax.plot(grid, signals[tag][idx], color=digitcolors[k], marker="o", ms=2.7,
                    lw=1.35, mec="none")
        ax.set_title(conditions[c] + ("   /   σ = 0.10" if not c else "   /   σ ≈ 0.71"), loc="left", weight="bold", pad=9)
        ax.set(xlabel="Grid position  t", ylabel="Trace value", xlim=(-.02,1.02), ylim=(-2.1,10.3))
        ax.set_yticks(np.arange(-2,11,2))
        ax.set_xticks([0,.25,.5,.75,1])
    emit(f,"figure-2-paired-inputs")


def scatter(fig, ax, coords, dims, predicted, run_label):
    # Draw in the same mixed order so that one class never paints over all others.
    order = np.random.default_rng(2026).permutation(len(y))
    a = coords[:, 0]
    b = coords[:, 1] if dims > 1 else np.zeros(len(y))
    if dims == 1:
        b = np.random.default_rng(820).normal(0, .18, len(y))
    ax.scatter(a[order], b[order], c=np.array(digitcolors)[y[order]], s=2.0, alpha=.49,
               linewidth=0, rasterized=True)
    ax.set_ylim(-1.12, 1.12)
    ax.set_xlim(-1.67, 1.67)
    ax.set_yticks([-.8,0,.8] if dims > 1 else [])
    ax.set_xticks([-1.5,-1,-.5,0,.5,1,1.5])
    axis(ax)
    ax.set_title(run_label, loc="left", weight="bold", pad=5)
    acc = np.mean(predicted == y)
    ax.set_title(f"{100*acc:.2f}%", loc="right", color=accent, weight="bold", pad=5)


def sweep(dims):
    if dims:
        f = page("Figure 3B   /   Follow-up", "Clustering with one to four coordinates",
                 "New analysis of the selected no-PCA features. Only this diagnostic adds PCA before clustering. The original competition scores are separate.",
                 "K-means used the first d training PCs of the fused features. The 1D plot uses vertical jitter. The lower plots show PCs 1–3.\n"
                 "These runs were scored after selection. PIMA used a learned latent representation. The same number of coordinates does not imply equivalent models.")
        data = [z['alternative_quiet_pc']]*4
        keys = [f"pc{i}" for i in range(1,5)]
        preds = [match(z[f"dim_{i}"][0])[0] for i in range(1,5)]
        titles = ["1 component", "2 components", "3 components", "4 components"]
        rowlabels = ["1 PC", "2 PCs", "3 PCs", "4 PCs"]
        counts = range(1,5)
    else:
        f = page("Figure 3A   /   Recorded designs", "How the four v3 designs group the digits",
                 "Low-noise test set. Each panel shows a two-dimensional projection of a fitted design. Labels supply the colors only after clustering.",
                 "Coordinates are principal components (PCs) of each design’s scaled, combined features. Neither axis is a learned PIMA variable.\n"
                 "The table uses all 10 starts. Panel scores use the full joint representation at start 0. The method with the highest mean was selected on validation.")
        data = [z[k+"_quiet_pc"] for k in arms]
        keys = [k+"_quiet_joint" for k in arms]
        preds = [matched[k][0] for k in keys]
        titles = names
        rowlabels = names
        counts = [2]*4
    label(f, .052, .801, "Start 0   /   10,000 test pairs",10,soft)
    legend(f,.805)
    for i in range(4):
        if dims and i >= 2:
            x0 = .083 + .459*(i%2)
            ax = f.add_axes([x0, .327, .393, .213], projection='3d')
            picked = np.random.default_rng(2026).permutation(len(y))
            a,b,c = data[i][picked,:3].T
            ax.set_box_aspect([3.7, 1.6, 1.3],zoom=1.57)
            ax.view_init(elev=20,azim=-72)
            ax.scatter(a,b,c,s=1.35,alpha=.52,linewidth=0,c=np.array(digitcolors)[y[picked]],
                       depthshade=False,rasterized=True)
            ax.set(xlim=(-1.62,1.62),ylim=(-1,1),zlim=(-1,1))
            ax.set_xticks([-1,0,1])
            ax.set_yticks([-.8,0,.8])
            ax.set_zticks([-.8,0,.8])
            ax.tick_params(labelsize=7,pad=-5)
            for axis3 in [ax.xaxis,ax.yaxis,ax.zaxis]:
                axis3.set_pane_color((.97,.98,.99,1.))
                axis3._axinfo["grid"]["color"]=rule
            label(f,x0,.545,titles[i],11,ink,"bold")
            label(f,x0+.393,.545,f"{100*np.mean(preds[i]==y):.2f}%",11,accent,"bold",ha="right")
            continue
        ax = axes(f,.083+.459*(i%2), .586-.223*(i//2),.393,.169)
        scatter(f, ax, data[i], counts[i], preds[i], titles[i])
        if i%2 == 0:
            ax.set_ylabel("PC 2" if not dims or i else "Jitter", fontsize=9)
        if i>=2:
            ax.set_xlabel("PC 1", fontsize=9,labelpad=1)
    headers=["Components" if dims else "Design", "Mean ± SD", "Minimum", "Maximum",
             "PIMA mean*" if dims else "Start 0"]
    pos=[.064,.42,.594,.752,.93]
    for n, (x, name) in enumerate(zip(pos,headers)):
        label(f,x,.283,name,9,soft,"bold",ha="right" if n else "left")
    for i,k in enumerate(keys):
        arr=seeds[k]
        row=[rowlabels[i], f"{arr.mean():.2f} ± {arr.std(ddof=1):.2f}%", f"{arr.min():.2f}%",
             f"{arr.max():.2f}%", f"{[79.3,85.4,96.7,92.1][i]:.1f}%" if dims else f"{arr[0]:.2f}%"]
        v=.244-.037*i
        f.add_artist(plt.Line2D([.054,.946],[v+.026]*2,lw=.6,color=rule))
        for j,s in enumerate(row):
            label(f,pos[j],v,s,10,ink,"bold" if j==0 else "normal",ha="right" if j else "left")
    if dims:
        label(f,.95,.108,"* PIMA Figure 3, rounded means",8.4,soft,ha="right")
    emit(f, 'figure-3b-dimension-check' if dims else 'figure-3a-v3-clusters')


def gallery(f, bounds, noise):
    target = 'alternative_' + noise
    ids = archive[target][0,0]
    groups, _, best = match(ids)
    t = signals[noise] @ grid / (grid @ grid)
    tiles = np.zeros((3*29, 3*29), dtype=float)
    for digit in range(1,10):
        candidates = np.flatnonzero(groups==digit)
        selected = candidates[np.argsort(t[candidates])]
        lo,hi = divmod(digit-1,3)
        ax = axes(f, bounds[0]+hi*bounds[2]/3, bounds[1]+(2-lo)*bounds[3]/3,
                  bounds[2]/3-.005, bounds[3]/3-.008)
        idxs = selected[np.round(np.linspace(.025,.975,21)*(len(selected)-1)).astype(int)]
        sheet = np.zeros((3*29,7*29))
        for i,idx in enumerate(idxs):
            row,col=divmod(i,7)
            sheet[29*row:29*row+28,29*col:29*col+28]=images[idx]
        ax.imshow(sheet, cmap="gray",vmin=0,vmax=255,interpolation="nearest",aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(digitcolors[digit])
            spine.set_linewidth(1.3)
        ax.text(.015,.955,str(digit),va="top",ha="left",color="white",transform=ax.transAxes,
                bbox=dict(fc=digitcolors[digit],ec="none",pad=.8),weight="bold",fontsize=8)


def prototypes():
    f=page("Figure 4", "What each cluster looks like",
           "Avoid-PCA design, start 0. Training averages summarize each cluster. The image grids show actual test specimens ordered by their fitted slope.",
           "Rows show the same noise settings as the paper. Left: fitted feature projections with pixel averages at projected centroids. Middle: 10 training means over faint test traces.\n"
           "Right: matched groups 1–9 in reading order, 21 images per group from the 2.5th to 97.5th slope percentiles. These are observed samples. PIMA used a generative decoder.",9.5)
    for xpos,title in [(.051,"Image prototypes"),(.338,"Measured traces"),(.637,"Observed digits by cluster")]:
        label(f,xpos,.808,title,12,ink,"bold")
    for j,mode in enumerate(tags):
        key = "alternative_"+mode
        pc = z[key+"_pc"]
        centers = z[key+"_centers"]
        avg = z[key+"_templates"].reshape(10,28,28)
        curves = z[key+"_traces"]
        _,_,cols = match(archive[key][0,0])
        xsign = np.sign(np.corrcoef(pc[:,0],signals[mode].mean(1))[0,1])
        y0 = .535-.33*j
        label(f,.051,y0+.239, conditions[j]+"    /    "+f"{seeds[key+'_joint'][0]:.2f}% joint",10,accent,"bold")
        ax = axes(f,.057,y0,.23,.208)
        axis(ax)
        ax.set(xticks=[-1,0,1],yticks=[-.6,0,.6],xlim=(-1.73,1.73),ylim=(-1.22,1.22))
        ax.scatter(xsign*pc[:,0],pc[:,1],c=np.array(digitcolors)[y],s=.98,linewidths=0,alpha=.36,rasterized=True)
        for d,c in enumerate(cols):
            anchor=(xsign*centers[c,0],centers[c,1])
            edge = -0.92 if (d%2==0) else .92
            ann=AnnotationBbox(OffsetImage(avg[c],cmap='gray',zoom=1.06,interpolation='bilinear'),
                        anchor,xybox=((d-4.5)*.316,edge),boxcoords="data",pad=.1,
                        bboxprops=dict(edgecolor=digitcolors[d],lw=1.25),
                        arrowprops=dict(arrowstyle="-",color=digitcolors[d],lw=.88))
            ax.add_artist(ann)
            ax.text((d-4.5)*.316,edge*.698,str(d),color=digitcolors[d],
                    size=9,weight="bold",ha="center",va="center",bbox=dict(facecolor="white",edgecolor='none',pad=.18))
        ax.set_xlabel("PC 1",size=9)
        ax.set_ylabel("PC 2",size=9,labelpad=1)
        ax=axes(f,.347,y0,.237,.208)
        axis(ax)
        points = np.arange(0,10000,15)
        ax.scatter(np.tile(grid,len(points)), signals[mode][points].ravel(),s=.85,lw=0,
                   color="#263947",alpha=.16,rasterized=True)
        for d,c in enumerate(cols):
            ax.plot(grid,curves[c],lw=1.68,color=digitcolors[d])
        ax.set(xlim=(-.015,1.015),ylim=(-2.4,10.6),xlabel="Grid position  t",ylabel="Trace value")
        ax.yaxis.label.set_size(9)
        ax.xaxis.label.set_size(9)
        gallery(f,(.632,y0-.016,.322,.284),mode)
    legend(f,.131,x=.299,dx=.045)
    label(f,.95,.131,"Cluster IDs matched to test digits",8.9,soft,ha="right",va="center")
    emit(f,'figure-4-empirical-prototypes')


def confusion(arm, pooled):
    desc = "Mean counts per 10,000 test pairs across ten restarts. Each row is a true digit. Columns give the matched cluster. Blank cells equal zero."
    if not pooled:
        desc = "Start 0, using the same 10,000 observations as the prototype plots. Each row is a true digit and each column is a matched cluster."
    f = page("Figure 5" if pooled else "Figure 5   /   Single start", names[arms.index(arm)] + "  |  Where digits get confused",
             desc,
             "Counts are aligned by optimal one-to-one assignment independently for each view, noise level and restart. The common color scale emphasizes small counts.\n"
             "Image-only and trace-only panels use the joint training fit with one channel withheld during inference. Accuracy is the fraction on the diagonal.", 13.8)
    cmap = LinearSegmentedColormap.from_list("errors", ["#070922","#25153f","#641b51","#ac2d52","#ec6849","#fda66c","#fff1dc"])
    norm = mpl.colors.PowerNorm(gamma=.33,vmin=0,vmax=1140)
    w=3.11/13.2
    h=3.11/13.8
    for col,title in enumerate(conditions):
        label(f,.378+.305*col,.869,title,14,ink,"bold",ha="center")
    for i, view in enumerate(views):
        b=.607-i*.261
        label(f,.049,b+h*.83,["Both inputs","Image only","Trace only"][i],13,ink,"bold")
        label(f,.049,b+h*.70,["Joint assignment","Trace missing","Image missing"][i],9,soft)
        for j,tag in enumerate(tags):
            series=tables[arm+"_"+tag+"_"+view]
            v = series.mean(0) if pooled else series[0]
            assert v.sum().round(6)==10000
            ax=axes(f,.26+.305*j,b,w,h)
            ax.imshow(v, cmap=cmap, norm=norm, interpolation="nearest")
            ax.set_xticks(np.arange(10))
            ax.set_yticks(np.arange(10))
            ax.set_xlabel("Matched cluster",fontsize=9,labelpad=1)
            ax.set_ylabel("True digit",fontsize=9,labelpad=2)
            ax.tick_params(labelsize=8.6,length=0,pad=3)
            for rr,cc in np.ndindex(10,10):
                n=v[rr,cc]
                if n==0:
                    continue
                glyph=str(int(n)) if n==int(n) else f"{n:.1f}"
                ax.text(cc,rr,glyph,ha="center",va="center",size=6.1 if n>=100 else 7.1,
                        color=("#201b34" if norm(n)>.69 else "#fdfbff"))
            label(f,.204 if j==0 else .823,b+.5*h,f"{v.trace()/100:.2f}%",9.3,accent,"bold",va='center',ha='right' if j==0 else 'left')
    cax=axes(f,.898,.259,.012,.422)
    scale=mpl.colorbar.ColorbarBase(cax,norm=norm,cmap=cmap)
    scale.set_ticks([0,1,10,50,200,500,1100])
    scale.ax.tick_params(labelsize=8.4)
    label(f,.902,.696,"Count",9,soft,ha="center")
    emit(f, 'figure-5-'+arm+('-mean' if pooled else '-start-0'))


def reported():
    f=page("Table 1", "Clustering accuracy against the paper",
           "The upper rows compare average joint accuracy. The lower rows compare maxima because PIMA reported only the best single-input scores.",
           "All entries are percentages. The paper used different synthetic draws and model selection. Published cells come from PIMA Table 1, arXiv:2202.03242.\n"
           "The no-PCA arm led v3 by joint mean. Inference with one view uses both views during training. Separate post hoc matching means these scores are clustering metrics.")
    x=[.058,.276,.425,.548,.673,.813,.94]
    for i,t in enumerate(["Statistic","Condition","PIMA","PCA control","Open","Avoid PCA","Explain"]):
        label(f,x[i],.767,t,10.4,accent if i==5 else ink,"bold",ha='right' if i>=2 else 'left')
    fields=[("joint",0),("joint",2),("image",2),("trace",2)]
    for i,(mode,idx) in enumerate(fields):
        for k,tag in enumerate(tags):
            h=.714-(2*i+k)*.052
            f.add_artist(plt.Line2D([.053,.949],[h+.033]*2,color=rule,lw=1 if k==0 else .35))
            label(f, x[0], h, {"joint":"Both", "image":"Image", "trace":"Trace"}[mode]+
                  ("  /  mean" if idx==0 else "  /  best"),10,ink,"bold" if i==0 else "normal")
            label(f,x[1],h,conditions[k],10,soft)
            r=pima[mode,tag][idx]
            vals=[r]+[seeds[arm+"_"+tag+"_"+mode].mean() if idx==0
                      else seeds[arm+"_"+tag+"_"+mode].max() for arm in arms]
            for j,val in enumerate(vals):
                label(f,x[j+2],h,f"{Decimal(str(round(val,6))).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)}",11,accent if j==3 else ink,
                      "bold" if j in (0,3) else "normal",ha="right")
    label(f,.055,.274,"Average with both measurements",12.4,ink,"bold")
    for i,arm in enumerate(['PIMA','alternative','open','baseline','explanation']):
        high=(pima["joint","quiet"][0]+pima["joint","noisy"][0])/2 if i==0 else scores[arm+"_joint"]["mean"]*100
        xx=.069+.178*i
        label(f,xx,.224,arm if i==0 else names[arms.index(arm)],9.6,soft)
        label(f,xx,.171,f"{Decimal(str(round(high,6))).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)}%",17,accent if i==1 else ink,"bold")
        if i:
            gap=high-(pima["joint","quiet"][0]+pima["joint","noisy"][0])/2
            label(f,xx,.13,f"{gap:.2f} points",9.4,soft)
    emit(f,'table-1-accuracy')


setup()
sweep(False)
sweep(True)
prototypes()
confusion("alternative",True)
confusion("alternative",False)
reported()
pdf.close()
pdf=None
for arm in ("baseline","open","explanation"):
    confusion(arm, True)
