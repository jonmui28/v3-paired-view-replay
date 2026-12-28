"""Paired clustering and missing-view transfer. The numerical solver accepts only view arrays."""
from pathlib import Path
from time import process_time
import sys,json,hashlib,resource
import numpy as np
import sklearn
import scipy
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

def normalized(X):
    center=X[:54000].mean(axis=0)
    Y=X-center
    scale=float(np.sqrt(np.sum(Y[:54000]**2)/54000)) or 1.
    return Y/scale,center,scale

def estimate(X,Y):
    return np.linalg.solve(X.T@X/54000+0.001*np.eye(X.shape[1]),X.T@Y/54000)

def partition(training,views,seed,results,tag,audit):
    with threadpool_limits(limits=1):
        model=KMeans(n_clusters=10,n_init=1,algorithm='lloyd',max_iter=100,tol=.0001,init='k-means++',random_state=seed)
        model.fit(training)
    centers=model.cluster_centers_
    assert len(set(model.labels_))==10
    audit['iterations'][tag]=int(model.n_iter_)
    distances=[]
    for X in views:
        k=X.shape[1]
        local=centers[:,:k]*(np.sqrt(2)if len(views)==2 else 1.)
        distances.append(cdist(X[54000:],local,'sqeuclidean'))
        centers=centers[:,k:]
    def allocate(name,d):
        pred=d.argmin(axis=1)
        audit['validation'][name]=float(d[:6000].min(axis=1).mean())
        results[name]=pred[6000:].astype('uint8')
        assert len(results[name])==10000
        return pred
    if len(views)==2:
        left=allocate(tag+'_image',distances[0])
        right=allocate(tag+'_trace',distances[1])
        joint=allocate(tag+'_both',sum(distances)*.5)
        audit['agreement'][tag]=float((left[6000:]==right[6000:]).mean())
        assert np.array_equal(model.predict(np.hstack([x[60000:] for x in views])/np.sqrt(2)),joint[6000:])
    else:
        allocate(tag,distances[0])
    return model.cluster_centers_

def trial(dataset,seed,tags):
    start=process_time()
    assert set(dataset.files)==set(['images','quiet','noisy','quiet_sd','noisy_sd'])
    X=dataset['images'].astype(np.float32)/np.float32(255.)
    assert X.shape==(70000,784) and X.min()>=0 and X.max()<=1
    with threadpool_limits(limits=1):
        embed=PCA(n_components=32,svd_solver='randomized',n_oversamples=10,iterated_power=4,random_state=seed).fit(X[:54000])
        x,c,a=normalized(embed.transform(X).astype('float64'))
    del X
    transform=dict(image_mean=embed.mean_,components=embed.components_,shift=c,scale=a)
    stats=dict(seed=seed,versions=dict(python=sys.version.split()[0],sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),iterations={},validation={},agreement={})
    results={}
    transform['single_image']=partition(x[:54000],[x],seed,results,'single_image',stats)
    rng=np.random.default_rng(10000+seed)
    while True:
        shuffle=rng.permutation(54000)
        if (shuffle!=np.arange(54000)).all():break
    assert len(set(shuffle))==54000
    transform['shuffle']=shuffle
    assert np.isfinite(x).all()
    for t in tags:
        raw=dataset[t].astype(float)
        assert raw.shape==(70000,20) and np.isfinite(raw).all()
        y,m,b=normalized(raw)
        transform[t+'_shift']=m
        transform[t+'_scale']=b
        transform[t+'_single']=partition(y[:54000],[y],seed,results,t+'_single',stats)
        for name,train in [('paired',y[:54000]),('shuffled',y[shuffle])]:
            tag=t+'_'+name
            X0=x[:54000]
            matrix=np.hstack([X0,train])/np.sqrt(2)
            transform[tag]=partition(matrix,[x,y],seed,results,tag,stats)
            for u,source,v in [('i2t',x,y),('t2i',y,x)]:
                w=estimate(X0,train)if u=='i2t'else estimate(train,X0)
                transform[tag+'_'+u]=w
                actual=v[60000:]
                diff=actual-source[60000:]@w
                results[tag+'_'+u+'_sse']=np.sum(diff**2,axis=1)
                results[t+'_'+u+'_tss']=np.sum((actual-v[:54000].mean(axis=0))**2,axis=1)
    stats.update(cpu_seconds=process_time()-start,peak_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    np.savez_compressed('assignments.npz',**results)
    np.savez_compressed('transform.npz',**transform)
    Path('log.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
if __name__=='__main__':
    with np.load('views.npz')as source,threadpool_limits(limits=1):
        trial(source,int(sys.argv[1]),['quiet','noisy','quiet_sd','noisy_sd'])
