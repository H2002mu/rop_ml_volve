"""
05_by_per_section_check.py - Sensitivity check: Bourgoyne & Young calibrated separately for each
bit size (hole section), alone and as the base of additive residual hybrids (leak-free All-for-One).

Usage: python 05_by_per_section_check.py <usrop_csv_folder>
"""
import os, sys, numpy as np, pandas as pd
_here = os.path.dirname(os.path.abspath(__file__))
sys.argv = ['x', sys.argv[1] if len(sys.argv) > 1 else 'data/USROP', os.path.join(_here, '..', 'outputs', 'tmp')]
exec(open(os.path.join(_here, '04_hybrid_tuning.py')).read().split('# ---------- nested evaluation ----------')[0])
def by_sec_fit(tr):
    return {d: by_fit(g) for d,g in tr.groupby('BitDia')} | {'all': by_fit(tr)}
def by_sec_pred(A, d):
    out=np.empty(len(d))
    for dia in d['BitDia'].unique():
        m=(d['BitDia']==dia).values
        out[m]=by_pred(A.get(dia, A['all']), d[m])
    return out
res={k:[] for k in ['BYsec','H1sec','H2sec']}
y=[]
for j in range(N):
    tr=train_frame(leakfree_train_ids(j, range(N))); te=wells[j]; y.append(te.ROP.values)
    A=by_sec_fit(tr); btr=by_sec_pred(A,tr); bte=by_sec_pred(A,te)
    res['BYsec'].append(bte)
    for k,mo in (('H1sec',False),('H2sec',True)):
        p=dict(BASE); 
        if mo: p['monotonic_cst']=mono(ALL_F)
        r=HistGradientBoostingRegressor(**p).fit(tr[ALL_F], tr.ROP.values-btr).predict(te[ALL_F])
        res[k].append(np.clip(bte+r,0,None))
y=np.concatenate(y); wid=np.concatenate([np.full(len(w),i) for i,w in enumerate(wells)])
for k,v in res.items():
    e=np.abs(y-np.concatenate(v)); print(k, round(e.mean(),3), [round(e[wid==w].mean(),2) for w in range(7)])
