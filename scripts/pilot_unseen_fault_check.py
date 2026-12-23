"""Exploratory check, run after the pilot gate failed (seed 42 only).

For each scored fault type, fault augmentation is trained on the other five.
Usage: python scripts/pilot_unseen_fault_check.py PEMS-BAY
"""
import importlib.util,sys,pandas as pd,torch
s=importlib.util.spec_from_file_location('p','scripts/pilot_unknown_sensor_fault.py');p=importlib.util.module_from_spec(s);s.loader.exec_module(p)
fit0,inj0,ALL=p.fit,p.inject,p.FAULTS; cur=[ALL[0]]
def inj(x,k,*a): cur[0]=k; return inj0(x,k,*a)
p.inject=inj
class Multi:
    def __init__(s,m): s.m=m
    def __call__(s,a,m): return s.m[cur[0]](a,m)
def fit(route,*a):
    if route!='fault_augmentation': return fit0(route,*a)
    out={}
    for k in ALL:
        p.FAULTS=tuple(f for f in ALL if f!=k); out[k]=fit0(route,*a)
    p.FAULTS=ALL; return Multi(out)
p.fit=fit
g,i,r=p.run(sys.argv[1],[42],15,2); s=p.summarise(r)
print(sys.argv[1],'groups>=10%:',s['groups_with_10_percent'],{k:round(v,1) for k,v in s['gain_percent'].items()},set(s['best_simple_route'].values()))
print(pd.DataFrame(s['by_case']).loc[['full','sensor_dropout','fault_augmentation','median_of_masks','perfect_finder']].drop(columns='clean').round(3).to_string())
