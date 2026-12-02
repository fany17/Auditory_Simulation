"""D34 actual-deployment prediction, original scoring mask and TRAIN scale."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

import pub_01_s03_ss07_hq_decaf_model as m
import pub_01_s03_ss07_hq_decaf_data as d


def corr(p,y):
    p=np.asarray(p,np.float64);y=np.asarray(y,np.float64)
    if p.shape!=y.shape or len(p)<2 or not np.isfinite(p).all() or not np.isfinite(y).all():raise RuntimeError('Nonfinite/invalid correlation inputs')
    p=p-p.mean();y=y-y.mean();v=np.sqrt(np.dot(p,p)*np.dot(y,y))
    if not np.isfinite(v):raise RuntimeError('Nonfinite correlation statistic')
    return float(np.dot(p,y)/v) if v>0 else 0.


def predict_record(model,role,row,signals,norm,counts):
    model.eval();x,_=signals.get(row);tiles=d.eval_tiles(x,row,role,norm);q,length,_=tiles.shape
    if not np.isfinite(tiles).all():raise RuntimeError('Nonfinite normalized EEG input')
    raw=np.empty((q,length,1),np.float32)
    with torch.no_grad():
        for a in range(0,q,64):
            batch=d.tensor(tiles[a:a+64],'cuda');sid=torch.full((len(batch),),int(row['subject'].split('-')[-1])-1,device='cuda',dtype=torch.long)
            p=m.raw_eeg(model,role,batch,sid if role=='HQ' else None)
            raw[a:a+len(batch)]=p.cpu().numpy();counts['EEG_calls']+=1;counts['EEG_windows']+=len(batch)
            counts['EEG_time_points']+=len(batch)*length
        if not np.isfinite(raw).all():raise RuntimeError('Nonfinite full raw EEG prediction')
        if role=='HQ':
            mean,std=norm;pred=raw.astype(np.float64)*std[64]+mean[64]
        elif role=='DECAF_EEG':
            pred=np.empty_like(raw,dtype=np.float64)
            for a in range(0,q,64):pred[a:a+64]=m.current_scale(d.tensor(raw[a:a+64],'cuda')).cpu().numpy()
        else:pred=from_raw(model,raw,counts,'original')
    if not np.isfinite(pred).all():raise RuntimeError('Nonfinite whole-record prediction')
    return pred.reshape(-1),raw


def from_raw(model,raw,counts,mode):
    if mode not in ['original','prior0','reverse']:raise ValueError(mode)
    if not np.isfinite(raw).all():raise RuntimeError('Nonfinite cached raw EEG')
    model.eval();q=len(raw);pred=np.empty_like(raw,dtype=np.float64)
    with torch.no_grad():
        if mode=='prior0':
            for a in range(0,q,64):pred[a:a+64]=m.current_scale(d.tensor(raw[a:a+64],'cuda')).cpu().numpy()
            if not np.isfinite(pred).all():raise RuntimeError('Nonfinite prior0 output')
            return pred
        pred[:1]=m.current_scale(d.tensor(raw[:1],'cuda')).cpu().numpy()
        for a in range(1,q,64):
            cur=m.current_scale(d.tensor(raw[a:a+64],'cuda'))
            past=d.tensor(raw[a-1:a-1+len(cur),-192:],'cuda')
            fused,_,_=m.forecast(model,cur,past,reverse=mode=='reverse')
            pred[a:a+len(cur)]=fused.cpu().numpy();counts['forecaster_calls']+=1;counts['forecaster_windows']+=len(cur)
            counts['dynamic_gate_calls']+=1;counts['dynamic_gate_windows']+=len(cur)
    if not np.isfinite(pred).all():raise RuntimeError('Nonfinite forecaster/gate output')
    return pred


def empty_counts():return dict(EEG_calls=0,EEG_windows=0,EEG_time_points=0,forecaster_calls=0,forecaster_windows=0,dynamic_gate_calls=0,dynamic_gate_windows=0)


def score(rows,predictions,signals,role,affine=(1.,0.)):
    mask=json.loads(d.MASK.read_text());lookup={r['record']:r for r in rows};blocks=[];by_person={}
    a,b=affine
    for block in mask['blocks']:
        if not block['eligible']:continue
        row=lookup[block['record']];_,y=signals.get(row);p=predictions[row['record']]
        n=row['common_samples'];stop=((n-192)//96)*96+191
        u=max(block['start'],1);v=min(block['start']+3840,stop)
        if v-u!=block['samples'] or len(p)<v:raise RuntimeError('Original752 mask support')
        raw=np.asarray(p[u:v],np.float64);target=np.asarray(y[u:v],np.float64);scaled=a*raw+b
        if not np.isfinite(scaled).all() or not np.isfinite(target).all():raise RuntimeError('Finite primary outputs')
        cut=max(u,224)  # same physical sensitivity support for every role
        clean=scaled[cut-u:];clean_y=target[cut-u:]
        item=dict(subject=row['subject'],story=row['story'],record=row['record'],start=block['start'],samples=v-u,
            r=corr(scaled,target),MSE=float(np.mean((scaled-target)**2)),
            uncalibrated_numeric_MSE=float(np.mean((raw-target)**2)),
            no_warmup_samples=v-cut,no_warmup_r=corr(clean,clean_y),no_warmup_MSE=float(np.mean((clean-clean_y)**2)))
        blocks.append(item);by_person.setdefault(row['subject'],[]).append(item)
    people=[]
    for subject,group in by_person.items():
        people.append(dict(subject=subject,story=group[0]['story'],blocks=len(group),
            **{k:float(np.mean([r[k] for r in group])) for k in ['r','MSE','uncalibrated_numeric_MSE','no_warmup_r','no_warmup_MSE']}))
    stories=[]
    for story in sorted({r['story'] for r in people}):
        group=[r for r in people if r['story']==story]
        stories.append(dict(story=story,people=len(group),r=float(np.mean([r['r'] for r in group])),MSE=float(np.mean([r['MSE'] for r in group]))))
    if len(blocks)!=752 or len(people)!=49 or sum(r['samples'] for r in blocks)!=2887631:raise RuntimeError('Primary fixed geometry')
    summary=dict(people=49,blocks=752,valid_points=2887631,
        **{k:float(np.mean([r[k] for r in people])) for k in ['r','MSE','uncalibrated_numeric_MSE','no_warmup_r','no_warmup_MSE']})
    return summary,blocks,people,stories


def native_scores(rows,predictions,signals,role):
    items=[];length=320 if role=='HQ' else 224
    for row in rows:
        _,y=signals.get(row);p=predictions[row['record']];indices=range(0,len(p)-length+1,length) if role=='HQ' else range(224,len(p)-224+1,448)
        values=[corr(p[u:u+length],y[u:u+length]) for u in indices]
        if not values or not np.isfinite(values).all():raise RuntimeError('Invalid native scores')
        items.append(dict(subject=row['subject'],story=row['story'],windows=len(values),native_window_mean_r=float(np.mean(values))))
    return items


def calibrate(model,role,rows,signals,norm,counts):
    n=0;mp=my=sp=sy=co=0.
    for row in rows:
        if row['phase']!='train':raise RuntimeError('Scale TRAIN-only')
        p,_=predict_record(model,role,row,signals,norm,counts);_,y=signals.get(row)
        u,v=d.valid_support(row['common_samples'],320 if role=='HQ' else 224)
        px=np.asarray(p[u:v],np.float64);yy=np.asarray(y[u:v],np.float64);k=len(px)
        if k<2 or not np.isfinite(px).all() or not np.isfinite(yy).all():raise RuntimeError('Invalid TRAIN calibration inputs')
        ap=float(px.mean());ay=float(yy.mean());dp=ap-mp;dy=ay-my;total=n+k
        sp+=float(np.dot(px-ap,px-ap))+dp*dp*n*k/total
        sy+=float(np.dot(yy-ay,yy-ay))+dy*dy*n*k/total
        co+=float(np.dot(px-ap,yy-ay))+dp*dy*n*k/total
        mp+=dp*k/total;my+=dy*k/total;n=total
        if not np.isfinite([mp,my,sp,sy,co]).all():raise RuntimeError('Nonfinite TRAIN sufficient statistics')
    variance=sp/n;a=max(co/sp,1e-6) if variance>1e-12 else 1.;b=my-a*mp
    if not np.isfinite([variance,a,b,(sy+a*a*sp-2*a*co)/n]).all():raise RuntimeError('Nonfinite calibration result')
    return (a,b),dict(TRAIN_records=len(rows),TRAIN_points=n,point_equal=True,
        variance_degenerate=variance<=1e-12,positive_slope_clipped=(variance>1e-12 and co/sp<1e-6),
        TRAIN_fit_MSE=(sy+a*a*sp-2*a*co)/n,intercept_applied=True)


def csv_write(path,rows):
    with Path(path).open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
