"""Supplement cached predictions with numeric opening/closing timing, no inference."""
import json
from pathlib import Path
import numpy as np
from evaluation_v2 import write_json


def crossings(values, origin, scale):
    if not scale['reliable']:return []
    lo, span = scale['q05'], scale['span_pp']
    def level(value):
        r=(value-lo)/span
        return 'opening' if r>=.65 else 'closing' if r<=.35 else None
    phase=level(origin); pending=None; count=0; start=0; events=[]
    for i,value in enumerate(values):
        candidate=level(value)
        if candidate is None or candidate==phase:pending=None;count=0;continue
        if candidate!=pending:pending=candidate;count=1;start=i
        else:count+=1
        if count==3:
            if phase is not None:events.append((candidate,start))
            phase=candidate;pending=None;count=0
    return events


def supplement(folder):
    folder=Path(folder); report=json.loads((folder/'evaluation.json').read_text()); result={}
    for split, payload in report['plan']['splits'].items():
        if not (folder/f'{split}-predictions.npz').exists():continue
        with np.load(folder/f'{split}-predictions.npz',allow_pickle=False) as data:
            predicted,target,states=data['prediction'],data['target'],data['states']
        rows=[]
        for w,p,y,s in zip(payload['windows'],predicted,target,states):
            expected=crossings(y[:,5],s[5],w['scale']); actual=crossings(p[:,5],s[5],w['scale'])
            for direction in ('opening','closing'):
                ys=[i for d,i in expected if d==direction]; ps=[i for d,i in actual if d==direction]
                rows.append(dict(source=w['source'],frame=w['frame'],groups=w['groups'],direction=direction,
                    label_crossing_steps=[i+1 for i in ys],predicted_crossing_steps=[i+1 for i in ps],
                    missed_label_events=max(0,len(ys)-len(ps)),extra_predicted_events=max(0,len(ps)-len(ys)),
                    # Pair same-direction events by order within the same window.
                    signed_lag_frames=[p-y for p,y in zip(ps,ys)]))
        groups={}
        for direction in ('opening','closing'):
            selected=[r for r in rows if r['direction']==direction]
            lags=[v for r in selected for v in r['signed_lag_frames']]
            groups[direction]=dict(label_events=sum(len(r['label_crossing_steps']) for r in selected),
                predicted_events=sum(len(r['predicted_crossing_steps']) for r in selected),matched=len(lags),
                missed=sum(r['missed_label_events'] for r in selected),extra=sum(r['extra_predicted_events'] for r in selected),
                mean_absolute_lag_frames=float(np.abs(lags).mean()) if lags else None,
                mean_signed_lag_frames=float(np.mean(lags)) if lags else None)
        result[split]=dict(summary=groups,windows=rows)
    write_json(folder/'event-timing.json',dict(protocol='label-anchored-hysteresis-timing-v1',evaluation_cohort=report['cohort'],
        interpretation='Numeric transitions within 15 predicted steps; misses are reported, not dropped. Negative lag is early. Not physical contact timing.',splits=result))
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path)
    print(json.dumps({s:v['summary'] for s,v in supplement(parser.parse_args().folder).items()}))
