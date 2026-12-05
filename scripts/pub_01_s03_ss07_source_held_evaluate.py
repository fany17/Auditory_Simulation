"""D33 once-only HELD/HELPER prediction,18fixed gate fits,90complete output rules."""
from collections import defaultdict
import csv
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

import pub_01_s03_ss07_source_held as d
import pub_01_s03_ss07_source_held_core as c


def csv_write(name,rows):
    with (d.ROOT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def save_array(path,array):
    with path.open('xb') as f:np.save(f,array,allow_pickle=False)
    return dict(path=str(path),sha256=d.sha(path),shape=list(array.shape),dtype=str(array.dtype),bytes=path.stat().st_size)


def model_state(key):
    folder=d.ROOT/f'fits/{key}';receipt=d.read(folder/'COMPLETED.json');path=folder/'CURRENT.pt'
    p=d.frozen();job=next(j for j in p['jobs'] if j['key']==key)
    d.need(receipt['passed'] and receipt['final_state_sha256']==d.sha(path),'Only audited final new expert')
    state=torch.load(path,map_location='cpu',weights_only=True)
    for k in ['key','seed','subject','stage']:d.need(state[k]==receipt[k]==job[k],'Requested exact expert key/cohort')
    d.need(state['protocol_sha256']==receipt['protocol_sha256']==d.sha(d.PROTOCOL),'Actual protocol binding')
    d.need(state['updates']==receipt['updates']==job['updates'] and state['epoch']==receipt['epoch']==job['epochs'],'Fixed requested final endpoint')
    return state['model'],dict(path=str(path),sha256=receipt['final_state_sha256'],epoch=state['epoch'],updates=state['updates'])


@torch.no_grad()
def predict(p,counts,phase):
    """All experts fixed before CAL labels; one forward per model/record, no refit."""
    c.configure(1024,d.CUDA_CAP['EVALUATE'])
    ts={s:c.Strong(s,'cuda:0').eval() for s in d.SEEDS}
    ws={s:c.w.model(.65).cuda().eval() for s in d.SEEDS}
    with np.load(d.D24/'formal/seed1024_fold0/READOUT.npz',allow_pickle=False) as f:mean,std=f['mean'].copy(),f['std'].copy()
    result={}
    phase_settings=[('CAL',p['calibration'],p['TRAIN_phase_native_windows'])] if phase=='CAL' else [('VAL',p['val_rows'],p['VAL_phase_native_windows'])]
    if phase=='VAL':d.need((d.ROOT/'GATES_FROZEN.json').exists(),'No VAL payload or NN before all18 gates freeze')
    for phase,rows,fullphase in phase_settings:
        folder=d.ROOT/f'cache/{phase}';folder.mkdir(mode=0o700);records=[]
        for row in rows:
            raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);raw=raw.T if raw.shape[0]==64 else raw
            n=row['common_samples'];xnp=((np.asarray(raw[:n],np.float32)-mean)/std).astype(np.float32)
            target=np.load(row['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1)[:n]
            x=torch.from_numpy(np.ascontiguousarray(xnp)).cuda();matrix=np.empty((n,7),np.float64);matrix[:,6]=np.asarray(target,np.float64)
            power=np.mean(np.asarray(xnp,np.float64)**2,axis=1);bindings=[];keep=None
            counts[phase+'_EEG_reads']+=1;counts[phase+'_target_reads']+=1
            for j,seed in enumerate(d.SEEDS):
                weights,tm=model_state(f"T_PERSONAL_seed{seed}_{row['subject']}");ts[seed].network.load_state_dict(weights,strict=True)
                matrix[:,j],current,cost=c.g.predict_train(ts[seed],x,row,fullphase)
                if keep is None:keep=current
                else:d.need(np.array_equal(keep,current),'One common native Hann domain')
                for key,v in cost.items():counts[phase+'_'+key]+=v
                weights,wm=model_state(f"W_PERSONAL_seed{seed}_{row['subject']}");ws[seed].load_state_dict(weights,strict=True)
                def called(n):counts[phase+'_W_calls']+=1;counts[phase+'_W_input_sample_times']+=n
                matrix[:,j+3]=c.w.continuous(ws[seed],x.T.contiguous(),called)
                counts[phase+'_T_model_records']+=1;counts[phase+'_W_model_records']+=1
                bindings.append(dict(seed=seed,T=tm,W=wm))
            d.need(np.isfinite(matrix).all() and np.isfinite(power).all(),'Finite complete new physical predictions/power')
            stem=row['subject']+'_'+str(row['record_id'])
            arrays={key:save_array(folder/(stem+'_'+key+'.npy'),array) for key,array in [('waves',matrix),('valid',keep),('power',power)]}
            if phase=='CAL':
                geom=next(g for g in p['calibration_geometry'] if g['record']==row['record'])
                d.need(int(keep.sum())==geom['all_Hann_valid_points'] and int(keep[:n//512*512].sum())==geom['supervised_valid_points'],'Exact calibration mask')
                for seed in d.SEEDS:
                    old=next(m for m in p['IS_cache'] if m['record']==row['record'] and m['seed']==seed)
                    ow=np.load(old['waves_path'],mmap_mode='r',allow_pickle=False);om=np.load(old['valid_path'],allow_pickle=False)
                    d.need(np.array_equal(ow[:,2],matrix[:,6]) and np.array_equal(om,keep),'Same85 targets and coordinates for HELD/IS')
            else:
                old=next(m for m in p['FULL_cache'] if m['subject']==row['subject'])
                ow=np.load(old['waves_path'],mmap_mode='r',allow_pickle=False);om=np.load(old['valid_path'],allow_pickle=False)
                d.need(np.array_equal(ow[:,6],matrix[:,6]) and np.array_equal(om,keep),'Same FULL/HELPER targets/support')
            records.append(dict(row=row,arrays=arrays,weights=bindings,blocks=[] if phase=='CAL' else old['blocks']))
            d.update(d.ROOT/'PREDICT_STATUS.json',dict(phase=phase,records=len(records),counts=dict(counts)))
            del raw,target,xnp,x,matrix,power,weights;d.guard(torch,d.CUDA_CAP['EVALUATE'])
        result[phase]=records;d.write(d.ROOT/f'CACHE_{phase}.json',records)
        for key,value in p['prediction_expected'][phase].items():d.need(counts[phase+'_'+key]==value,'Exact once-only expert NN/payload budget '+phase+' '+key)
    del ts,ws;torch.cuda.empty_cache();return result


def matrix(record,seed,source,p):
    row=record['row'];j=d.SEEDS.index(seed);arrays=record['arrays']
    power=np.load(arrays['power']['path'],allow_pickle=False)
    keep=np.load(arrays['valid']['path'],allow_pickle=False)
    if source=='IS':
        old=next(m for m in p['IS_cache'] if m['record']==row['record'] and m['seed']==seed)
        waves=np.load(old['waves_path'],mmap_mode='r',allow_pickle=False)
        values=np.column_stack((waves[:,:3],power))
    else:
        waves=np.load(arrays['waves']['path'],mmap_mode='r',allow_pickle=False)
        values=np.column_stack((waves[:,j],waves[:,j+3],waves[:,6],power))
    return values,keep


def train_gates(p,cache,counts):
    costs=[];receipts=[]
    for source in ['HELD','IS']:
        for seed in d.SEEDS:
            start,cpu=time.monotonic(),time.process_time();features=[]
            moments={a:[np.zeros(4),np.zeros(4),0] for a in ['I','H']}
            for record in cache['CAL']:
                values,keep=matrix(record,seed,source,p);ii,hh,iv,hv=c.g.features(values,keep)
                features.append(dict(record=record,waves=values,keep=keep,I=ii,H=hh,I_known=iv,H_known=hv))
                for arm,ff,known in [('I',ii,iv),('H',hh,hv)]:
                    moments[arm][0]+=ff[known].sum(0);moments[arm][1]+=(ff[known]**2).sum(0);moments[arm][2]+=int(known.sum())
            stats={a:c.g.moments_finish(*moments[a]) for a in moments}
            d.need(stats['I']['count']==p['gate']['I_statistics_points'] and stats['H']['count']==p['gate']['H_statistics_points'],'Source-local85 normalization support')
            for r in features:
                for a in ['I','H']:r[a]=c.g.standardize(r[a],r[a+'_known'],stats[a])
            def tensor(column):
                return torch.from_numpy(np.concatenate([r['waves'][:len(r['waves'])//512*512,column] for r in features]).reshape(-1,512)).cuda()
            aa,bb,yy=[tensor(j) for j in range(3)]
            masks=torch.from_numpy(np.concatenate([r['keep'][:len(r['keep'])//512*512] for r in features]).reshape(-1,512)).cuda()
            ff={a:torch.from_numpy(np.concatenate([r[a][:len(r[a])//512*512] for r in features]).reshape(-1,512,4)).cuda() for a in ['I','H']}
            d.need(len(aa)==8938 and int(masks.sum())==p['gate']['supervised_valid_points_per_epoch'],'Exact gate supervised support')
            pars={a:torch.nn.Parameter(torch.zeros(1 if a=='K' else 5,dtype=torch.float64,device='cuda')) for a in ['K','I','H']}
            opts={a:torch.optim.Adam([pars[a]],lr=.001,weight_decay=.01) for a in pars};hist={a:[] for a in pars}
            for epoch in range(5):
                sums={a:np.zeros(3) for a in pars};steps=0
                for first in range(0,len(aa),64):
                    last=min(first+64,len(aa));steps+=1
                    for a in ['K','I','H']:
                        opts[a].zero_grad(set_to_none=True)
                        loss,mse,r=c.g.objective(pars[a],ff['I' if a=='K' else a][first:last],aa[first:last],bb[first:last],yy[first:last],masks[first:last])
                        d.need(bool(torch.isfinite(loss)),'Finite unchanged gate objective');loss.backward()
                        d.need(bool(torch.isfinite(pars[a].grad).all()),'Finite gate gradient');opts[a].step()
                        sums[a]+=np.array([float(loss.detach()),float(mse.detach()),float(r.detach())])*(last-first)
                        counts['gate_updates']+=1
                d.need(steps==140,'Exactly140 batches with tail42')
                for a in pars:
                    folder=d.ROOT/f'gates/{source}/seed{seed}/{a}';folder.mkdir(parents=True,exist_ok=True)
                    row=dict(epoch=epoch,updates=140,cumulative_updates=(epoch+1)*140,windows=len(aa),
                        objective=float(sums[a][0]/len(aa)),MSE=float(sums[a][1]/len(aa)),r=float(sums[a][2]/len(aa)))
                    hist[a].append(row);d.write(folder/f'EPOCH_{epoch}.json',row)
                    with (folder/f'EPOCH_{epoch}_STATE.pt').open('xb') as stream:
                        torch.save(dict(parameters=pars[a].detach().cpu(),optimizer=opts[a].state_dict(),epoch=epoch,
                            seed=seed,source=source,arm=a,torch_RNG=torch.get_rng_state(),CUDA_RNG=torch.cuda.get_rng_state()),stream)
            learned={a:pars[a].detach().cpu().numpy().copy() for a in pars}
            personal={s:[0.,0] for s in p['subjects']}
            for r in features:
                values=c.g.alpha_numpy(learned['H'],r['H'])[r['keep']];acc=personal[r['record']['row']['subject']]
                acc[0]+=float(values.sum());acc[1]+=len(values)
            personal={s:v[0]/v[1] for s,v in personal.items()}
            for a in pars:
                folder=d.ROOT/f'gates/{source}/seed{seed}/{a}'
                d.write(folder/'FINAL_GATE.json',dict(parameters=learned[a].tolist(),stats=None if a=='K' else stats[a],
                    seed=seed,source=source,arm=a,epoch=4,H_personal_CAL_alpha=personal if a=='H' else None))
                receipt=dict(passed=True,source=source,seed=seed,arm=a,epochs=5,updates=700,
                    parameter_count=len(learned[a]),final_gate_path=str(folder/'FINAL_GATE.json'),final_gate_sha256=d.sha(folder/'FINAL_GATE.json'),
                    final_state_sha256=d.sha(folder/'EPOCH_4_STATE.pt'),selection='fixed epoch4; no VAL selection')
                d.write(folder/'COMPLETED.json',receipt);receipts.append(receipt)
            d.write(d.ROOT/f'gates/{source}/seed{seed}/STATS.json',stats)
            d.write(d.ROOT/f'gates/{source}/seed{seed}/H_PERSONAL_CAL_ALPHA.json',personal)
            costs.append(dict(source=source,seed=seed,fits=3,updates=2100,elapsed_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu))
            print(dict(event='GATES_FIXED',source=source,seed=seed,updates=counts['gate_updates']),flush=True)
            del features,ff,aa,bb,yy,masks,pars,opts;torch.cuda.empty_cache();d.guard(torch,d.CUDA_CAP['EVALUATE'])
    d.need(len(receipts)==18 and counts['gate_updates']==12600,'Exactly18 complete fixed fits')
    d.write(d.ROOT/'GATES_FROZEN.json',dict(receipts=receipts,counts=dict(counts),VAL_scores_read=0))
    d.write(d.ROOT/'GATE_COSTS.json',costs)


def evaluate(p,cache):
    # All18 parameter files already immutable before this first score.
    d.need((d.ROOT/'GATES_FROZEN.json').exists(),'No early VAL feedback')
    blocks=[];alpha_rows=[];oldrows=[]
    for deployment in ['FULL','HELPER']:
        for record in cache['VAL']:
            row=record['row'];keep=np.load(record['arrays']['valid']['path'],allow_pickle=False)
            if deployment=='FULL':
                old=next(m for m in p['FULL_cache'] if m['subject']==row['subject'])
                waves=np.load(old['waves_path'],mmap_mode='r',allow_pickle=False)
            else:waves=np.load(record['arrays']['waves']['path'],mmap_mode='r',allow_pickle=False)
            power=np.load(record['arrays']['power']['path'],allow_pickle=False)
            for j,seed in enumerate(d.SEEDS):
                common=dict(deployment=deployment,seed=seed)
                fixed=dict(T=waves[:,j],W=waves[:,j+3],C=(waves[:,j]+waves[:,j+3])*.5,
                    TT=(waves[:,j]+waves[:,(j+1)%3])*.5,WW=(waves[:,j+3]+waves[:,(j+1)%3+3])*.5)
                for arm,wave in fixed.items():
                    for b in c.g.score(wave,waves[:,6],keep,row,record['blocks']):blocks.append(dict(**common,source='FIXED',arm=arm,**b))
                values=np.column_stack((waves[:,j],waves[:,j+3],waves[:,6],power));ii,hh,iv,hv=c.g.features(values,keep)
                for source in ['HELD','IS']:
                    base=d.ROOT/f'gates/{source}/seed{seed}'
                    gates={a:d.read(base/f'{a}/FINAL_GATE.json') for a in ['K','I','H']}
                    fi=c.g.standardize(ii,iv,gates['I']['stats']);fh=c.g.standardize(hh,hv,gates['H']['stats'])
                    alphas=dict(K=np.full(len(waves),c.g.alpha_numpy(gates['K']['parameters'])),
                        I=c.g.alpha_numpy(gates['I']['parameters'],fi),H=c.g.alpha_numpy(gates['H']['parameters'],fh),
                        H0=np.full(len(waves),c.g.alpha_numpy(gates['H']['parameters'][:1])),
                        H_PERSONAL=np.full(len(waves),gates['H']['H_personal_CAL_alpha'][row['subject']]))
                    for arm,alpha in alphas.items():
                        d.need(np.isfinite(alpha).all() and alpha.min()>=.25 and alpha.max()<=.75,'Frozen alpha bounds')
                        wave=waves[:,j+3]+alpha*(waves[:,j]-waves[:,j+3])
                        for b in c.g.score(wave,waves[:,6],keep,row,record['blocks']):blocks.append(dict(**common,source=source,arm=arm,**b))
                        v=alpha[keep];alpha_rows.append(dict(**common,source=source,arm=arm,subject=row['subject'],points=len(v),
                            minimum=float(v.min()),q01=float(np.quantile(v,.01)),median=float(np.median(v)),q99=float(np.quantile(v,.99)),maximum=float(v.max()),mean=float(v.mean())))
    groups=defaultdict(list)
    for b in blocks:groups[b['deployment'],b['source'],b['seed'],b['arm']].append(b)
    people=[];rules=[];stories=[]
    for (deployment,source,seed,arm),bs in groups.items():
        common=dict(deployment=deployment,source=source,seed=seed,arm=arm);ps=[]
        d.need(len(bs)==752,'Every output keeps same752 blocks')
        for subject in p['subjects']:
            rows=[b for b in bs if b['subject']==subject];sample=rows[0]
            pr=dict(**common,subject=subject,story=sample['story'],source_family=sample['source_family'],blocks=len(rows),
                r=float(np.mean([b['r'] for b in rows])),MSE=float(np.mean([b['MSE'] for b in rows])))
            people.append(pr);ps.append(pr)
        rules.append(dict(**common,people=49,r=float(np.mean([r['r'] for r in ps])),MSE=float(np.mean([r['MSE'] for r in ps]))))
        for story in sorted({r['story'] for r in ps}):
            ss=[r for r in ps if r['story']==story];stories.append(dict(**common,story=story,people=len(ss),r=float(np.mean([r['r'] for r in ss])),MSE=float(np.mean([r['MSE'] for r in ss]))))
    d.need(len(rules)==90 and len(blocks)==67680 and len(people)==4410,'Complete predefined90 rules')
    # Recompute all FULL fixed controls from the exact same bytes as D30;
    # compare every block for three C/TT/WW rules before declaring completion.
    with (d.D30/'MIXED_BLOCKS.csv').open() as stream:
        reference={(r['rule'],r['subject'],int(r['start'])):r for r in csv.DictReader(stream)}
    maxdiff=0.
    for b in blocks:
        if b['deployment']!='FULL' or b['source']!='FIXED' or b['arm'] not in ['C','TT','WW']:continue
        name=b['arm']+'_'+str(b['seed']);old=reference[name,b['subject'],b['start']]
        d.need(old['record']==b['record'] and int(old['samples'])==b['samples'],'Existing full fixed control block identity')
        maxdiff=max(maxdiff,*(abs(b[k]-float(old[k])) for k in ['r','MSE']))
    d.need(maxdiff<1e-12,'Old FULL controls reproduce without new model inference')
    for name,rows in [('BLOCKS.csv',blocks),('PEOPLE.csv',people),('RULES.csv',rules),('STORIES.csv',stories),('ALPHA_DISTRIBUTIONS.csv',alpha_rows)]:csv_write(name,rows)
    return rules,maxdiff


def run():
    start,cpu=time.monotonic(),time.process_time();p=d.frozen()
    d.need(d.read(d.ROOT/'EXPERTS_COMPLETED.json')['passed'],'All297 experts frozen before calibration')
    for path,digest in p['assets'].items():d.need(d.sha(path)==digest,'Pre-inference old source/cache identity')
    counts=defaultdict(int);cache=predict(p,counts,'CAL')
    train_gates(p,cache,counts)
    cache.update(predict(p,counts,'VAL'));rules,maxdiff=evaluate(p,cache)
    for path,info in p['inputs'].items():d.need(d.stamp(path)==info,'End input stamps')
    d.frozen();d.guard(torch,d.CUDA_CAP['EVALUATE'])
    d.write(d.ROOT/'CACHE_MANIFEST.json',dict(schema=p['cache_schema'],records=cache,never_download=True))
    d.write(d.ROOT/'COMPLETED.json',dict(passed=True,process=d.identity(),protocol_sha256=d.sha(d.PROTOCOL),
        new_expert_fits=297,expert_updates=16936359,gate_fits=18,counts=dict(counts),rules=rules,
        old_FULL_control_max_difference=maxdiff,elapsed_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,peak_CUDA_reserved=torch.cuda.max_memory_reserved(),
        root_bytes_before_receipt=sum(x.stat().st_size for x in d.ROOT.rglob('*') if x.is_file()),
        cache_bytes=sum(x.stat().st_size for x in (d.ROOT/'cache').rglob('*') if x.is_file()),
        VAL_selection_reads=0,old_test_external_reads=0,gate_parameters_server_only=True))
