"""Offline arithmetic replay of delivered primary and stress scores. Use normal Python."""
from pathlib import Path
import json,hashlib
if not __debug__: raise RuntimeError("Run without -O")
root=Path(__file__).resolve().parents[2]/'data/tracelab/v0_1'
def read(name):return json.loads((root/name).read_text())
for name,digest in read('SHA256.json').items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
stress=read('stress.json')
total=0
for seed,run in read('pilot_runs/results.json')['runs'].items():
    for metrics in run:
        d=metrics['depth']
        z=read(f'pilot_runs/rows-{seed}-{d}.json')
        k=z['stage']
        test=stress[seed][str(d)]
        strict=ignored=keyed=0
        for i in range(512):
            gold=[]
            for change,decoy in [(0,0),(1,0),(0,1),(1,1)]:
                x=z['q'][i]
                for j,table in enumerate(z['edges'][i]):
                    if j==k:
                        a,b=[r[i] for r in z['relevant']]
                        u,v=z['irrelevant'][i]
                        assert x==a and len({a,b,u,v})==4
                        if change:table=table.copy();table[a],table[b]=table[b],table[a]
                        if decoy:table=table.copy();table[u],table[v]=table[v],table[u]
                    x=table[x]
                gold.append(int(z['signs'][i][x]>0))
            y=int(z['gold_base'][i]>0)
            assert gold==[y,1-y,y,1-y]
            strict+=int(z['predictions'][i]==gold)
            ignored+=int(test['ignored_bits'][i]==y)
            keyed+=int(test['keyed_bits'][i]==y)
            total+=4
        assert strict==metrics['strict']==512 and ignored==test['ignored'] and keyed==test['keyed']==512
assert total==36864
print("PASS",total,"primary predictions across three seeds. Shared test cases across seeds.")
