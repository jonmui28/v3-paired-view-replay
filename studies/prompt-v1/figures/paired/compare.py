"""Pair original publication crops with the audited v3 study plots. No model fitting."""
import argparse
import hashlib
import io
import csv
import json
from pathlib import Path
import subprocess

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np

HOME = Path(__file__).resolve().parent
PARENT = HOME.parent
out = HOME / "panels"
out.mkdir(exist_ok=True)
p = argparse.ArgumentParser()
p.add_argument("paper", type=Path, help="arXiv:2202.03242v1 PDF")
p.add_argument("mnist", type=Path, help="Directory containing the two compressed MNIST test archives")
p.add_argument("--study", type=Path, default=PARENT.parent)
args = p.parse_args()
study = args.study
mpl.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "pdf.compression":7,
                     "font.size":10, "axes.linewidth":.55, "xtick.major.size":2, "ytick.major.size":2})
navy="#13283E"
gray="#44576C"
line="#C3D3DE"
teal="#00665F"
blue="#3853A1"
paper_id = "2202.03242"
url = "https://arxiv.org/pdf/" + paper_id
palette = np.array(["#344D9D","#05818C","#00744b","#718D21","#B78602",
                    "#E37728","#BF3926","#C03279","#75569E","#472F73"])
archive = np.load(study / "locked.npz", allow_pickle=False)
z = np.load(PARENT / "geometry.npz", allow_pickle=False)
scores = json.loads((study / "scores.json").read_bytes())
read = lambda f: json.loads(f.read_bytes())
hashfile = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
assert hashfile(study/'locked.npz') == read(study/'prediction-lock.json')['locked.npz']
assert hashfile(PARENT/'geometry.npz') == read(PARENT/'geometry.json')['outputs']['geometry.npz']
assert hashfile(args.paper)==read(HOME/'source.json')['sha256']


# Use the archive's hash checks, test permutation and independent trace draws.
from argparse import Namespace
args0 = args
args = Namespace(mnist=args.mnist)
import gzip
from scipy.optimize import linear_sum_assignment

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

args = args0
conditions = ["Low noise", "High noise"]
tags = ("quiet","noisy")
arms = ["baseline","open","alternative","explanation"]
titles = ["PCA control","Open exploration","Avoid PCA","Explain"]
table = {("joint","quiet"):(96.74,4.72,100.), ("joint","noisy"):(93.15,7.07,98.53),
         ("image","quiet"):(None,None,79.62),("image","noisy"):(None,None,84.85),
         ("trace","quiet"):(None,None,99.98),("trace","noisy"):(None,None,78.33)}
cells = {}
for key in archive.files:
    for ix,mode in enumerate(("joint","image","trace")):
        name = key+"_"+mode
        counts = np.stack([match(q)[1] for q in archive[key][:,ix]])
        assert counts.shape==(10,10,10) and np.all(counts.sum(2)==np.bincount(y))
        rates = counts.trace(axis1=1,axis2=2)/10000
        np.testing.assert_allclose(rates,scores[name]["restarts"],atol=1.e-10,rtol=0)
        cells[name]=counts

def crop(page, rect):
    """PDF coordinates in points measured from the top left. No added marks."""
    x,y_,r,b=rect
    cmd=["pdftoppm","-f",str(page),"-l",str(page),"-singlefile","-r","432",
         "-x",str(x*6),"-y",str(y_*6),"-W",str((r-x)*6),"-H",str((b-y_)*6),str(args.paper)]
    return np.asarray(Image.open(io.BytesIO(subprocess.check_output(cmd))).convert('RGB'))


def text_at(x,y_,s,sz=11,c=navy,bold=False,align='left',**kw):
    fig.text(x/width,y_/height,s,va="center",ha=align,color=c,fontsize=sz,
             fontweight="bold" if bold else "normal",**kw)


def ax_at(x,y_,w,h,**kw):
    return fig.add_axes([x/width,y_/height,w/width,h/height],**kw)


def rule(x1,y1,x2,y2,color=line,lw=.8):
    fig.add_artist(plt.Line2D(np.array([x1,x2])/width,np.array([y1,y2])/height,lw=lw,c=color))


def place(im,x,yy,w,h):
    rect = ax_at(x,yy,w,h)
    rect.imshow(im, interpolation="lanczos", aspect="equal")
    rect.axis("off")


def start(code, heading, desc, a, b, page, h=10):
    global fig,width,height,pageno
    width,height,pageno=15.4,h,page
    fig=plt.figure(figsize=(width,height),facecolor="white",dpi=106)
    text_at(.61,h-.39,"PAIRED MNIST    /    STUDY COMPARISON",10,gray,True)
    text_at(14.79,h-.39,code,11,teal,True,"right")
    text_at(.6,h-.91,heading,22,navy,True)
    text_at(.61,h-1.36,desc,11.5,gray)
    rule(.61,h-1.68,14.79,h-1.68)
    for x,lab,sub,col in [(.62,"PIMA",a,blue),(8.02,"V3",b,teal)]:
        text_at(x,h-2,lab,14,col,True)
        text_at(x+(.82 if lab=="PIMA" else .56),h-2,sub,10.8,gray)


def finish(filename,first,second):
    rule(.61,1.04,14.79,1.04)
    text_at(.61,.805,first,10,navy)
    text_at(.61,.554,second,9.6,gray)
    text_at(.61,.23,f"Source: Trask et al. (2022), arXiv:{paper_id}v1, p. {pageno}   /   CC0 1.0     •     V3 paired-view study, prompt-v1",8.7,gray,url=url+f"#page={pageno}")
    text_at(14.79,.23,f"{len(spreads)+1:02d}    /    07",9,teal,True,"right")
    fig.savefig(out/(filename+".png"),dpi=200)
    pdf.savefig(fig,dpi=230)
    spreads.append(filename)
    plt.close(fig)


def polish(a):
    a.tick_params(labelsize=8,colors=gray)
    a.set_axisbelow(True)
    a.grid(color="#e3eaf0",lw=.55)
    for sp in a.spines.values():
        sp.set_color(line)


def inputs():
    start("FIGURE 2", "A handwritten digit paired with a noisy line",
          "Each trace has 20 readings. Its underlying slope equals the digit. Both studies use that relationship to pair the two inputs.",
          "Published MNIST examples","100 held-out images and their low-noise traces",6,9.9)
    place(crop(6,(53,241,131,362)),1.33,1.39,5.08,6.05)
    ids=np.arange(100)
    panel=np.zeros((290,290))
    for r,index in enumerate(ids):
        i,j=divmod(r,10)
        panel[29*i:29*i+28,29*j:29*j+28]=images[index]
    a=ax_at(9.46,4.15,3.45,3.45)
    a.imshow(panel,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
    a.axis('off')
    a=ax_at(9.48,1.84,3.42,2.05)
    polish(a)
    for digit in range(10):
        subset=signals["quiet"][ids[y[ids]==digit]]
        a.scatter(np.broadcast_to(grid,subset.shape).ravel(),subset.ravel(),color=palette[digit],s=4.6,alpha=.68,linewidths=0)
    a.set(xlim=(-.015,1.015),ylim=(-.48,9.59),xlabel="Position along trace",ylabel="Reading")
    a.set_yticks(np.arange(0,10,2))
    for d in range(10):
        text_at(13.22,1.96+.202*d,str(d),10,palette[d],True)
    text_at(11.13,1.27,"Color indicates the true digit.",9,gray,False,"center")
    finish("02-inputs","The digit determines the slope, so a method can separate groups using the trace alone. This is an unsupervised clustering experiment with a highly informative second input.",
           "The original MNIST panel is cropped from the left of Figure 2. V3 used new synthetic readings and the first 100 test specimens in its saved order.")


def dimension():
    start("FIGURE 3", "How many coordinates separate the digits?",
          "PIMA learned a latent space. This follow-up projects v3 features with PCA before clustering. The dimensions line up, but the two models retain different information.",
          "Original low-noise embeddings and reported statistics","Low-noise dimension check, outside the agent competition",6,10.08)
    place(crop(6,(303,65,554,258)),.62,2.42,6.72,5.18)
    pc=z["alternative_quiet_pc"]
    order=np.random.default_rng(2026).permutation(len(y))
    for d in range(1,5):
        xx=8.02+3.52*((d-1)%2)
        yy=5.78-1.65*((d-1)//2)
        predictions=z[f"dim_{d}"]
        val=np.array([match(a)[1].trace()/100 for a in predictions])
        text_at(xx,yy+1.48,f"{d}D",10,navy,True)
        text_at(xx+3.12,yy+1.48,f"{val[0]:.2f}%",10,teal,True,"right")
        if d<3:
            a=ax_at(xx,yy+.04,3.14,1.27)
            polish(a)
            b=pc[:,1] if d==2 else np.random.default_rng(819).normal(0,.12,len(y))
            a.scatter(pc[order,0],b[order],s=1.1,c=palette[y[order]],lw=0,alpha=.45,rasterized=True)
            a.set(xticks=[],yticks=[],xlim=(-1.65,1.65),ylim=(-1,1))
        else:
            a=ax_at(xx+.08,yy-.07,2.97,1.62,projection='3d')
            a.set_box_aspect([3.7,1.5,1.3],zoom=1.52)
            a.view_init(elev=19,azim=-72)
            a.scatter(*pc[order,:3].T,alpha=.45,s=1.1,linewidth=0,c=palette[y[order]],depthshade=False,rasterized=True)
            a.set(xticks=[],yticks=[],zticks=[],xlim=(-1.66,1.66),ylim=(-.94,.94),zlim=(-1.,1.))
        by=3.37-(d-1)*.348
        for ix,(xx0,cell) in enumerate(zip([8.04,11.27,13.11,14.68],
                         [str(d),f"{val.mean():.2f} ± {val.std(ddof=1):.2f}",f"{val.min():.2f}",f"{val.max():.2f}"])):
            text_at(xx0,by,cell,10.5,navy if ix!=1 else teal,ix==1,"right" if ix else "left")
        rule(8.02,by+.17,14.72,by+.17)
    for ix,(xx,lab) in enumerate(zip([8.04,11.27,13.11,14.68],["PCs","Mean ± SD (%)","Min (%)","Max (%)"])):
        text_at(xx,3.74,lab,10,gray,True,"right" if ix else "left")
    text_at(8.03,1.89,"True digit",9,gray)
    for d in range(10):
        text_at(9.23+.531*d,1.89,str(d),11,palette[d],True)
    text_at(.7,1.84,"PIMA reports proportions. 0.967 corresponds to 96.7%.",10,gray)
    text_at(.7,1.47,"PIMA shows the validation-selected model. V3 shows restart 0.",10,gray)
    text_at(8.03,1.47,"1D uses vertical jitter. The 4D panel displays coordinates 1–3.",10,gray)
    finish("03-dimensions","V3’s one-coordinate fit grouped all 10,000 pairs correctly in every low-noise restart. The synthetic trace directly encodes the class in its slope.",
           "This extra sweep used ten restarts of k-means on projected image and trace features after selection. Its results are separate from the frozen v3 benchmark on the next page.")

def clusters():
    start("FIGURE 3   /   RECORDED MODELS","The four representations v3 actually chose",
          "PIMA varied the size of its encoder. In the original v3 experiment, the agents varied the representation and clustering procedure.",
          "Published low-noise examples","Original fits, with two coordinates for display",6,9.75)
    place(crop(6,(303,65,554,258)),.62,2.21,6.72,5.18)
    for i,(name,title) in enumerate(zip(arms,titles)):
        xx=8.03+(i%2)*3.48
        yy=5.63-(i//2)*1.84
        data=z[name+"_quiet_pc"]
        seed=percent(scores[name+"_quiet_joint"]["restarts"])
        text_at(xx,yy+1.53,title,10,navy,True)
        text_at(xx+3.16,yy+1.53,f"{seed[0]:.2f}%",10,teal,True,"right")
        a=ax_at(xx,yy,3.16,1.35)
        polish(a)
        idx=np.random.default_rng(301).permutation(len(y))
        a.scatter(*data[idx,:2].T,c=palette[y[idx]],s=1.25,alpha=.48,lw=0,rasterized=True)
        a.set(xlim=(-1.66,1.66),ylim=(-1.1,1.1),yticks=[],xticks=[])
        bar=3.1-i*.365
        for n,(x,s) in enumerate(zip([8.03,11.42,13.14,14.68],[title,
                        f"{seed.mean():.2f} ± {seed.std(ddof=1):.2f}%", f"{seed.min():.2f}%", f"{seed.max():.2f}%"])):
            text_at(x,bar,s,10,teal if n==1 else navy,n==1,"right" if n else "left")
        rule(8.03,bar+.167,14.68,bar+.167)
    for i,(x,s)in enumerate(zip([8.03,11.42,13.14,14.68],["Design","Mean ± SD","Minimum","Maximum"])):
        text_at(x,3.435,s,9.6,gray,True,"right"if i else "left")
    text_at(.72,1.79,"PIMA’s highest mean was at three dimensions.",11,blue,True)
    text_at(.72,1.47,"V3’s best mean here was 90.51% with the PCA-free design.",10,gray)
    text_at(8.03,1.44,"True digit",9,gray)
    for d in range(10):
        text_at(9.25+.54*d,1.44,str(d),10,palette[d],True)
    finish("03b-original-designs","Right: the first two training principal axes of each joint representation. Plot labels show the first run’s accuracy using all features. The table summarizes ten runs.",
           "The projections help visualize the held-out data. Fitting used no class labels. The digit colors were added after fitting and do not represent cluster predictions.")


def prototype():
    start("FIGURE 4", "How the fitted groups relate to images and traces",
          "Both rows use the same v3 design and restart. PIMA samples new digits from its decoder. V3 shows test images and training-group averages.",
          "Learned digit images, predicted traces and generated samples","Empirical prototypes, trace means and observed examples",7,9.66)
    place(crop(7,(98,253,499,441)),.54,2.77,6.96,3.58)
    for x,caption in [(9.05,"Image averages"),(11.20,"Trace means"),(13.63,"Test images by cluster")]:
        text_at(x,6.57,caption,9.9,navy,True,"center")
    for j,noise in enumerate(tags):
        key="alternative_"+noise
        pts=z[key+"_pc"]
        center=z[key+"_centers"]
        im=z[key+"_templates"].reshape(10,28,28)
        averages=z[key+"_traces"]
        group, _, ids=match(archive[key][0,0])
        sign=np.sign(np.corrcoef(pts[:,0],signals[noise].mean(axis=1))[0,1])
        yy=4.60-j*1.77
        a=ax_at(7.98,yy,2.11,1.65)
        polish(a)
        a.scatter(pts[:,0]*sign,pts[:,1],s=.55,c=palette[y],alpha=.42,lw=0,rasterized=True)
        a.set(xlim=(-1.74,1.74),ylim=(-1.32,1.32),xticks=[],yticks=[])
        for d,c in enumerate(ids):
            anchor=(sign*center[c,0],center[c,1])
            pos=((d-4.5)*.318,.985 if d%2 else -.985)
            a.add_artist(AnnotationBbox(OffsetImage(im[c],cmap="gray",zoom=.657),anchor,
                          xybox=pos,boxcoords="data",pad=.08,
                          bboxprops=dict(edgecolor=palette[d],lw=1.1),
                          arrowprops=dict(arrowstyle="-",color=palette[d],lw=.8)))
            a.text(pos[0],pos[1]*.694,str(d),ha='center',va='center',color=palette[d],size=6.5,
                   weight='bold',bbox=dict(fc='white',ec='none',pad=.12))
        a=ax_at(10.25,yy,1.91,1.65)
        polish(a)
        a.set(xlim=(-.035,1.04),ylim=(-2.,10.5),xticks=[],yticks=[])
        sel=np.arange(1,len(y),14)
        a.scatter(np.tile(grid,len(sel)),signals[noise][sel].ravel(),color=navy,s=.51,alpha=.21,lw=0,rasterized=True)
        for d,c in enumerate(ids):
            a.plot(grid,averages[c],color=palette[d],lw=1.1)
        slope=signals[noise] @ grid / (grid@grid)
        for d in range(1,10):
            ids=np.flatnonzero(group==d)
            ids=ids[np.argsort(slope[ids])]
            take=ids[np.rint(np.linspace(.025,.975,21)*(len(ids)-1)).astype(int)]
            row,col=divmod(d-1,3)
            a=ax_at(12.25+.848*col,yy+.554*(2-row),.825,.54)
            mosaic=np.zeros((3*29,7*29))
            for n,k in enumerate(take):
                iy,ix=divmod(n,7)
                mosaic[29*iy:29*iy+28,29*ix:29*ix+28]=images[k]
            a.imshow(mosaic,cmap="gray",interpolation="nearest",aspect="auto",vmin=0,vmax=255)
            a.set(xticks=[],yticks=[])
            for side in a.spines.values():
                side.set_color(palette[d])
                side.set_linewidth(1.1)
    for x in (.62,8.02):
        text_at(x,6.94,"Upper row    Low noise",11,gray,True)
        text_at(x+3.01,6.94,"Lower row    High noise",11,gray,True)
    text_at(.62,2.32,"PIMA generates images around a cluster center.",11.2,blue,True)
    text_at(.62,1.95,"The authors show neighboring digits near the edges of noisy clusters.",10.4,gray)
    text_at(.62,1.62,"The model fits a line through zero for each group.",10.4,gray)
    text_at(8.02,2.32,"V3 groups observed image and trace pairs.",11.2,teal,True)
    text_at(8.02,1.95,"In the high-noise fit, groups 1 and 2 both look like 1s.",10.4,gray)
    text_at(8.02,1.62,"The group matched to 3 contains many 2s. See the next page.",10.4,gray)
    finish("04-cluster-prototypes","V3 uses the avoid-PCA model, run 0. Its center column shows average training traces over faint test readings. Image insets are average training pixels at projected cluster centers.",
           "The nine v3 grids represent groups matched to 1–9, in reading order. Each contains 21 held-out examples ordered by observed slope. The ordering is for display only.")


def confusion(pooled):
    start("FIGURE 5" if not pooled else "FIGURE 5   /   STABILITY",
          "Digit confusions in an individual fit" if not pooled else "Which errors persist over ten restarts?",
          "Columns show low and high noise. Rows show both inputs, the image alone and the trace alone. In each matrix, the diagonal counts correct assignments.",
          "Original published counts, all six settings",
          "Avoid PCA, average counts across ten restarts" if pooled else "Avoid PCA, first restart from the previous page",8,14.56)
    for x in (1.19,8.46):
        for j,t in enumerate(conditions):
            text_at(x+1.42+j*3.04,11.95,t,11,navy,True,"center")
    place(crop(8,(60,66,284,397)),1.08,2.54,6.18,9.20)
    cmap = LinearSegmentedColormap.from_list("plasmaCounts",
                         ["#04051c","#24103b","#671b51","#a22b54","#ec6646","#fba46e","#fff0da"])
    norm = PowerNorm(.33,vmin=0,vmax=1140)
    for k,mode in enumerate(["joint","image","trace"]):
        yy=8.82-k*3.045
        for xpos in (.78,8.12):
            text_at(xpos,yy+1.44,["Both inputs","Image only","Trace only"][k],11,gray,True,
                    "center",rotation=90)
        for j,tag in enumerate(tags):
            left=8.50+3.105*j
            a=ax_at(left,yy,2.86,2.86)
            data=cells["alternative_"+tag+"_"+mode]
            v=data.mean(0) if pooled else data[0]
            a.imshow(v,cmap=cmap,norm=norm,interpolation="nearest")
            a.set_xticks(range(10)); a.set_yticks(range(10))
            a.tick_params(labelsize=8.6,colors=gray,length=0,pad=2.1)
            for sp in a.spines.values():
                sp.set_visible(False)
            for r,c in np.ndindex(10,10):
                val=v[r,c]
                if val==0:
                    continue
                glyph=str(int(val)) if val==int(val) else f"{val:.1f}"
                a.text(c,r,glyph,ha="center",va="center",fontsize=6.13 if val>=100 else 6.68,
                       color=navy if norm(val)>.68 else "white")
    text_at(1.14,2.05,"PIMA’s strongest errors follow the diagonal.",11,blue,True)
    text_at(1.14,1.72,"The paper does not specify a restart index for these plots.",9.9,gray)
    text_at(1.14,1.40,"Group matching and noise draws can differ across studies.",9.9,gray)
    q=cells["alternative_noisy_joint"]
    cell=q.mean(0) if pooled else q[0]
    text_at(8.48,2.05,f"High noise: {cell[2,3]:g} of 1,032 twos mapped to group 3.",11,teal,True)
    text_at(8.48,1.72,"V3 joint accuracy: "+("90.51% and 88.69% across ten starts." if pooled else "98.81% and 84.58% in start 0."),10.2,gray)
    text_at(8.48,1.40,"Each matrix represents 10,000 observations.",9.9,gray)
    finish("05b-mean-counts" if pooled else "05a-single-fit",
           "V3 rows are true digits and columns are matched groups. Optimal matching is computed separately per view, restart and noise level. Blank cells equal zero in v3.",
           "Use the cell counts to compare magnitudes. Shading on the right emphasizes small errors. The paper’s original colors are retained on the left. Both models used paired training.")


def table_one():
    start("TABLE 1", "How close did v3 come to PIMA?",
          "Both inputs: compare mean to mean. Single inputs: compare best to best, since the paper gives only maxima for these conditions.",
          "Published clustering accuracy","Avoid-PCA design, ten restarts",7,9.45)
    for ix,(x,lab) in enumerate([(0.68,"Input"),(3.19,"Noise"),(7.36,"PIMA (%)"),(10.67,"V3 (%)"),(14.64,"V3 minus PIMA (points)")]):
        text_at(x,6.86,lab,11,gray,True,"left" if ix<2 else "right")
    for idx,(mode,stat) in enumerate([("joint",0),("joint",2),("image",2),("trace",2)]):
        for j,noise in enumerate(tags):
            n=2*idx+j
            v=6.37-n*.484
            base=table[mode,noise][stat]
            aa=percent(scores["alternative_"+noise+"_"+mode]["restarts"])
            value=aa.mean() if stat==0 else aa.max()
            rule(.62,v+.25,14.77,v+.25,lw=.74 if j==0 else .4)
            for i,(x,txt) in enumerate(zip([.68,3.19,7.36,10.67,14.64],
                                  [["Both • mean","Both • best","Image • best","Trace • best"][idx],
                                   ["Low","High"][j],f"{base:.2f}",f"{value:.2f}",f"{value-base:+.2f}"])):
                text_at(x,v,txt,12,blue if i==2 else teal if i==3 else navy,i in (2,3),"left" if i<2 else "right")
    rule(.62,2.72,14.77,2.72)
    text_at(.66,2.32,"Mean joint accuracy across both noise levels",12,navy,True)
    text_at(.66,1.82,"94.95%",22,blue,True)
    text_at(2.10,1.82,"PIMA",10,gray)
    text_at(8.05,1.82,"89.60%",22,teal,True)
    text_at(9.41,1.82,"V3",10,gray)
    text_at(14.67,1.82,"5.35 points lower",14,navy,True,"right")
    text_at(.66,1.299,"The noisy joint maximum differed by only 0.26 points. The corresponding average differed by 4.46 points.",11.1,navy)
    finish("table-1-scores","The table redraws PIMA’s reported values alongside the saved v3 scores. The paper used its own model selection and noise draws. The averages weight both settings equally.",
           "Each maximum is computed separately. The best image, trace and joint outcomes may occur in different restarts. The image and trace rows evaluate paired models with one input withheld.")


def designs():
    start("FIGURE 3   /   ORIGINAL STUDY", "Four designs from the v3 study",
          "These are the four original low-noise v3 representations. The right-hand panels use the first two principal axes for display only.",
          "Published learned embeddings","Test projections of the selected designs and shared control",6,10.08)
    place(crop(6,(303,65,554,258)),.62,2.46,6.73,5.19)
    for i,key in enumerate(arms):
        xx=8.04+(i%2)*3.5
        yy=5.91-(i//2)*1.78
        values=percent(scores[key+"_quiet_joint"]["restarts"])
        pts = z[key+"_quiet_pc"]
        ind = np.random.default_rng(486).permutation(len(y))
        text_at(xx,yy+1.46,titles[i],10.3,navy,True)
        text_at(xx+3.13,yy+1.46,f"{values[0]:.2f}%",10,teal,True,"right")
        a=ax_at(xx,yy,3.14,1.28)
        polish(a)
        a.scatter(*pts[ind,:2].T,c=palette[y[ind]],s=1.1,lw=0,alpha=.47,rasterized=True)
        a.set(xticks=[],yticks=[],xlim=(-1.64,1.64),ylim=(-1.,1.))
        v=3.44-i*.352
        for k,(xval,t) in enumerate(zip([8.03,11.23,13.04,14.69],[titles[i],f"{values.mean():.2f} ± {values.std(ddof=1):.2f}",f"{values.min():.2f}",f"{values.max():.2f}"])):
            text_at(xval,v,t,10.4,teal if k==1 else navy,k==1,"left" if k==0 else "right")
        rule(8.03,v+.18,14.68,v+.18)
    for k,(xv,t) in enumerate(zip([8.03,11.23,13.04,14.69],["Design","Mean ± SD (%)","Min (%)","Max (%)"])):
        text_at(xv,3.813,t,10,gray,True,"left" if k==0 else "right")
    text_at(8.03,1.82,"True digit",9.4,gray)
    for d in range(10):
        text_at(9.2+.56*d,1.82,str(d),10.8,palette[d],True)
    text_at(.68,1.87,"PIMA’s three-dimensional encoder had its highest mean.",10.6,blue,True)
    text_at(.68,1.49,"PIMA selected a run by validation loss. V3 shows start 0.",10,gray)
    text_at(8.03,1.47,"V3’s no-PCA design had its highest mean joint accuracy.",10.3,teal,True)
    finish("03a-recorded-designs","The PIMA panels vary one model’s encoding dimension. V3 varied image features, trace features, weighting and clustering. Its four designs are independent of the paper’s four dimensions.",
           "V3 colors show reference digits after training. Clustering used the full features before projection. The right-hand table summarizes ten starts and each inset reports start 0.")


spreads=[]
with PdfPages(HOME/"PIMA-v3-side-by-side.pdf",metadata={"Title":"PIMA and v3 | MNIST side by side", "Author":"Research Factory v3"}) as pdf:
    inputs()
    designs()
    dimension()
    prototype()
    confusion(False)
    confusion(True)
    table_one()
assert len(spreads)==7
print(spreads)
