"""Run from this folder after training. Tests missing key binding under row shuffles."""
from .pilot import Reader, audit, t, N, nn
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
@t.no_grad()
def run():
    results={}
    for seed in [11,22,33]:
        m=Reader()
        m.load_state_dict(t.load(root/f'model-{seed}.pt',weights_only=True,map_location='cpu'))
        results[seed]={}
        for d in [1,2,3,4,6,10]:
            _,rows=audit(m,d)
            assert rows==json.loads((root/f'rows-{seed}-{d}.json').read_text())
            q=t.tensor(rows['q'])
            e=t.tensor(rows['edges'])
            s=t.tensor(rows['signs']).float()
            y=t.tensor(rows['gold_base'])>0
            g=t.Generator().manual_seed(88000+d)
            keys=t.rand(e.shape,generator=g).argsort(2)
            vals=e.gather(2,keys)
            # Same graph, explicit source IDs. Original implicit parser ignores keys.
            wrong=m(q,vals,s)
            # Repair by gathering the learned key vector by source ID.
            x=nn.functional.one_hot(q,N).float()
            for key,val in zip(keys.unbind(1),vals.unbind(1)):
                a=t.einsum('bi,bni->bn',x@m.Q,m.K[key]).softmax(1)
                x=t.zeros_like(x).scatter_add(1,val,a)
            fixed=6*(x*s).sum(1)
            t.testing.assert_close(fixed,m(q,e,s),atol=1e-5,rtol=1e-5)
            results[seed][d]=dict(ignored=int(((wrong>0)==y).sum()),keyed=int(((fixed>0)==y).sum()),
                n=len(q),ignored_bits=(wrong>0).int().tolist(),keyed_bits=(fixed>0).int().tolist())
            print(seed,d,results[seed][d]['ignored'],results[seed][d]['keyed'])
    return results
out=Path(sys.argv[2])
with out.open('x') as f:json.dump(run(),f)
