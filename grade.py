"""Use the sealed grading vector only after verifying the locked outputs for every restart."""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import hashlib,json

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def best(y,p):
    table=np.bincount((10*y.astype(int)+p.astype(int)).ravel(),minlength=100).reshape(10,10)
    assert table.sum()==10000
    a,b=linear_sum_assignment(-table)
    return float(table[a,b].sum()/10000.),np.array([a[b==i][0]for i in range(10)])

def score(views,rng=None):
    y=views['truth']
    n=10000
    seedlist=range(10)
    assert y.shape==(n,)and np.array_equal(np.unique(y),np.arange(10))
    if rng is not None:
        mask=rng.integers(n,size=n)
        seedlist=rng.integers(10,size=10)
    else:
        mask=np.arange(n)
    all_scores={}
    matches={}
    y=y[mask].astype(np.int64)
    for k,m in views.items():
        vals=[]
        if k=='truth':continue
        assert m.shape==(10,n)
        if k.endswith('_sse') or k.endswith('_tss'):continue
        assert m.min()>=0 and m.max()<10
        c=[]
        for j in seedlist:
            v,assignment=best(y,m[j,mask])
            vals.append(v)
            c.append(assignment)
        matches[k]=np.array(c)
        all_scores[k]=np.asarray(vals)
    for t in ['quiet','noisy','quiet_sd','noisy_sd']:
        p=t+'_paired_'
        h=t+'_shuffled_'
        for v in ('both','image','trace'):
            all_scores[p+v+'_minus_shuffled']=all_scores[p+v]-all_scores[h+v]
        for v in ('image','trace'):
            pure='single_image'if v=='image'else t+'_single'
            all_scores[p+v+'_minus_single']=all_scores[p+v]-all_scores[pure]
            all_scores[p+'both_minus_'+v]=all_scores[p+'both']-all_scores[p+v]
            for a in ('paired','shuffled'):
                label=t+'_'+a
                # Same IDs for resampled test rows and same seed index on both sides.
                preds=views[label+'_'+v][seedlist][:,mask]
                mapped=np.take_along_axis(matches[label+'_both'],preds,axis=1)
                all_scores[label+'_'+v+'_fixed']=np.mean(mapped==y,axis=1)
            all_scores[p+'gap_'+v]=all_scores[p+v]-all_scores[p+v+'_fixed']
        for a in ('paired','shuffled'):
            label=t+'_'+a
            all_scores[label+'_agreement']=(views[label+'_image'][seedlist][:,mask]==views[label+'_trace'][seedlist][:,mask]).mean(axis=1)
            for k in ['i2t','t2i']:
                den=views[t+'_'+k+'_tss'][seedlist][:,mask].sum(axis=1)
                assert np.all(den>0)
                all_scores[label+'_'+k]=1-views[label+'_'+k+'_sse'][seedlist][:,mask].sum(axis=1)/den
        for k in ('i2t','t2i'):
            all_scores[p+k+'_minus_shuffled']=all_scores[p+k]-all_scores[h+k]
    for suite,pair in [('primary',['quiet','noisy']),('scale_sensitivity',['quiet_sd','noisy_sd'])]:
        for kind in ['paired','shuffled']:
            all_scores[suite+'_'+kind]=np.mean([all_scores[t+'_'+kind+'_'+v]for t in pair for v in ('both','image','trace')],axis=0)
        all_scores[suite+'_delta']=all_scores[suite+'_paired']-all_scores[suite+'_shuffled']
    return all_scores

def evaluate(home):
    lock=json.loads((home/'prediction-lock.json').read_bytes())
    files={}
    for i in range(10):
        stem=home/f'pred{i}.npz'
        assert sha(stem)==lock['files'][stem.name]
        with np.load(stem)as vals:
            for k,y in vals.items():
                files.setdefault(k,[]).append(y)
    assert all(len(x)==10 for x in files.values())
    views={k:np.stack(s) for k,s in files.items()}
    assert sha(home/'grading.npz')==lock['truth']
    y=np.load(home/'grading.npz')['y'][60000:]
    views['truth']=y
    values=score(dict(views))
    rng=np.random.default_rng(20220206)
    draws={k:np.zeros(2000) for k in values}
    for i in range(2000):
        sample=score(dict(views),rng)
        for k,v in sample.items():
            draws[k][i]=np.mean(v)
    full={k:dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),max=float(v.max()),min=float(v.min()),n=len(v),
              restarts=v.tolist(),ci95=np.percentile(draws[k],[2.5,97.5]).tolist()) for k,v in values.items()}
    return full
if __name__=='__main__':
    summary=evaluate(Path('.'))
    Path('graded.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
