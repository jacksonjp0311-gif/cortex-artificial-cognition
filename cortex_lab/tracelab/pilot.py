"""TraceLab 0.1. Independent CPU pilot. Run in a new output directory."""
import argparse, json, platform
from pathlib import Path
import torch as t
from torch import nn
N = 12
t.set_num_threads(1)
t.use_deterministic_algorithms(True)

def batch(b,d,g):
    # Independent bijections at each stage. Source indices are canonical.
    perm=lambda: t.rand(b,N,generator=g).argsort(1)
    edges=t.stack([perm() for _ in range(d)],1)
    q=perm()[:,0]
    signs=(perm()<N//2).float()*2-1
    return q,edges,signs

def follow(q,e):
    for table in e.unbind(1):
        q=table.gather(1,q[:,None]).flatten()
    return q

def oracle(q,e,s):
    return s.gather(1,follow(q,e)[:,None]).flatten()

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.Q=nn.Parameter(t.randn(N,8)*.12)
        self.K=nn.Parameter(t.randn(N,8)*.12)
    def forward(self,q,e,s,swap=None):
        x=nn.functional.one_hot(q,N).float()
        W=self.Q@self.K.T
        for i,table in enumerate(e.unbind(1)):
            a=(x@W).softmax(1)
            if swap is not None and i==swap[0]:
                a=a.gather(1,swap[1])
            x=t.zeros_like(x).scatter_add(1,table,a)
        return 6*(s*x).sum(1)

def train(seed):
    t.manual_seed(seed)
    m=Reader()
    opt=t.optim.AdamW(m.parameters(),lr=.035)
    g=t.Generator().manual_seed(1000+seed)
    for i in range(400):
        q,e,s=batch(96,1+i%3,g)
        loss=nn.functional.softplus(-oracle(q,e,s)*m(q,e,s)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m

@t.no_grad()
def audit(m,d,b=512):
    g=t.Generator().manual_seed(75000+d)
    q,e,s=batch(b,d,g)
    y=oracle(q,e,s)
    # Second, independent scalar oracle
    for start,tables,values,label in zip(q.tolist(),e.tolist(),s.tolist(),y.tolist()):
        for row in tables: start=row[start]
        assert values[start]==label
    k=(d-1)//2
    at=follow(q,e[:,:k])
    ids=t.arange(N).expand(b,-1)
    out=ids
    for row in e[:,k:].unbind(1): out=row.gather(1,out)
    opposite=(s.gather(1,out)!=y[:,None])
    noise=t.rand(b,N,generator=g)
    alt=noise.masked_fill(~opposite,-1).argmax(1)
    spare=noise.masked_fill((ids==at[:,None])|(ids==alt[:,None]),-1).topk(2,1).indices
    def exchange(a,c):
        ix=ids.clone()
        r=t.arange(b)
        ix[r,a],ix[r,c]=c,a
        new=e.clone()
        new[:,k]=e[:,k].gather(1,ix)
        return new,ix
    flip,fi=exchange(at,alt)
    same,si=exchange(*spare.unbind(1))
    both=same.clone()
    both[:,k]=same[:,k].gather(1,fi)
    ok=[]
    preds=[]
    for v,target in [(e,y),(flip,-y),(same,y),(both,-y)]:
        assert t.equal(oracle(q,v,s),target)
        p=m(q,v,s)>0
        preds.append(p)
        ok.append(p==(target>0))
    # Permuting attention on original edges must implement the same permutation of destinations.
    for ix,j in [(fi,1),(si,2)]:
        t.testing.assert_close(m(q,e,s,(k,ix)),m(q,[e,flip,same][j],s),atol=1e-5,rtol=1e-5)

    return dict(depth=d,groups=b,clean=int(ok[0].sum()),strict=int(t.stack(ok).all(0).sum()),
        wrong_depth_correct=int(((m(q,e[:,:-1],s)>0)==(y>0)).sum()),
        identity_matches=int(((m.Q@m.K.T).argmax(1)==t.arange(N)).sum())), dict(
            q=q.tolist(),edges=e.tolist(),signs=s.int().tolist(),stage=k,
            relevant=[at.tolist(),alt.tolist()],irrelevant=spare.tolist(),gold_base=y.int().tolist(),
            predictions=t.stack(preds,1).int().tolist())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    root=p.parse_args().output
    root.mkdir(parents=True,exist_ok=False)
    result=dict(torch=str(t.__version__),python=platform.python_version(),runs={})
    for seed in [11,22,33]:
        t.manual_seed(seed)
        base=Reader()
        model=train(seed)
        path=root/f'model-{seed}.pt'
        t.save(model.state_dict(),path)
        restored=Reader()
        restored.load_state_dict(t.load(path,map_location='cpu',weights_only=True))
        entries=[]
        for d in [1,2,3,4,6,10]:
            stats,rows=audit(restored,d)
            assert (stats,rows)==audit(model,d)
            stats['untrained_strict']=audit(base,d)[0]['strict']
            entries.append(stats)
            (root/f'rows-{seed}-{d}.json').write_text(json.dumps(rows))
        result['runs'][seed]=entries
        print(seed,[(r['depth'],r['strict'],r['wrong_depth_correct'],r['untrained_strict'],r['identity_matches']) for r in entries])
    (root/'results.json').write_text(json.dumps(result,indent=2))
