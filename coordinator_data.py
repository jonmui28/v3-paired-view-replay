"""Coordinator-only preparation. The worker receives view arrays with no category vector."""
from pathlib import Path
import numpy as np
import gzip, hashlib, json

hashes={'train-images-idx3-ubyte':'f68b3c2dcbeaaa9fbdd348bbdeb94873','train-labels-idx1-ubyte':'d53e105ee54ea40749a09fcbcd1e9432',
        't10k-images-idx3-ubyte':'9fb629c4189551a2d022fa330f9573f3','t10k-labels-idx1-ubyte':'ec29112dd5afa0611ce80d1b7f02629c'}
def generate(source,folder):
    def read(prefix,kind):
        key=f"{prefix}-{kind}-idx{3 if kind=='images'else 1}-ubyte"
        blob=(source/(key+'.gz')).read_bytes()
        assert hashlib.md5(blob).hexdigest()==hashes[key]
        raw=gzip.decompress(blob)
        p=16 if kind=='images' else 8
        n=int.from_bytes(raw[4:8],'big')
        assert n==(60000 if prefix=='train' else 10000)
        array=np.frombuffer(raw[p:],dtype=np.uint8)
        return array.reshape(n,784) if p==16 else array.reshape(n)
    perm=np.random.default_rng(7241).permutation(60000)
    i=np.r_[perm,np.random.default_rng(3294).permutation(10000)+60000]
    x=np.concatenate([read(tag,'images') for tag in ('train','t10k')])[i]
    truth=np.concatenate([read(tag,'labels') for tag in ('train','t10k')])[i]
    assert len(set(i))==70000
    clock=np.linspace(0,1,20)
    rng=np.random.default_rng(3298)
    eps=rng.normal(size=(2,len(x),20))
    arrays=dict(images=x)
    # Second argument of N(0,v) read as variance for the principal replay.
    # A secondary scale interpretation is locked separately.
    for tag,sig,k in [('quiet',.1,0),('noisy',np.sqrt(.5),1),('quiet_sd',.01,0),('noisy_sd',.5,1)]:
        arrays[tag]=(truth[:,None]*clock+sig*eps[k]).astype('float32')
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'views.npz',**arrays)
    np.savez_compressed(folder/'grading.npz',y=truth,source_index=i)
    files={name:hashlib.sha256((folder/name).read_bytes()).hexdigest()for name in ('views.npz','grading.npz')}
    (folder/'digest.json').write_text(json.dumps(files,indent=2))
if __name__=='__main__':
    generate(Path.cwd(),Path.cwd()/'coordinator')
