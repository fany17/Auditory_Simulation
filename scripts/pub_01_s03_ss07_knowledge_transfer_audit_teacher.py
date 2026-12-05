"""Independent D49 teacher provenance, saved-reference scores and six W spots.

Never imports D49 production, never runs a T/E model, never fits coefficients.
The original W model definition is used only for the six predefined core calls.
"""
import importlib.util
import math
from pathlib import Path
import sys
import numpy as np


def run(p,f,core,need,close,scored,read,sha,stamp,root,d44,old,mask_path,norm_path):
    import torch
    home=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
    d8=home/'s03_finetuned_readout_transfer_20261101'
    inv=read(old/'INVENTORY.json');train=inv['phase_records']['train'];val=inv['phase_records']['val']
    phase=read(d8/'PROTOCOL.json')['records']
    original={name:{r['record']:r for r in rows} for name,rows in phase.items() if name in ('train','val')}
    for name,rows in [('train',train),('val',val)]:
        need(len(original[name])==len(rows) and set(original[name])=={r['record'] for r in rows},'Original T/student record sets exactly equal')
        for row in rows:
            tr=original[name][row['record']]
            need(all(tr[k]==row[k] for k in ('subject','common_samples','eeg_path','envelope_path')),'Keyed teacher source coordinates')
    done=read(root/'TEACHER_COMPLETED.json');ex=read(root/'TEACHER_EXIT.json');manifest=read(root/'TEACHER_MANIFEST.json')
    need(done['passed'] and ex['true_Popen_wait'] and ex['exit_code']==0 and done['process']=={k:ex[k] for k in ('PID','UID','startticks')},'Actual same teacher worker completed/exit0')
    need(done['protocol_sha256']==f['protocol_sha256'] and done['manifest_sha256']==sha(root/'TEACHER_MANIFEST.json'),'Exact teacher protocol/manifest binding')
    need(done['counters']==manifest['counters']==p['teacher_expected'],'Entire once-only teacher cost')
    need(manifest['T_sources']==p['T'] and manifest['W_sources']==p['W'] and manifest['E_sources']==p['E'],'All teacher members bound without substitution')
    for field in ('q','mask'):
        asset=manifest[field]
        need(stamp(asset['path'])==asset['stamp'] and sha(asset['path'])==asset['sha256'],'All saved teacher bytes '+field)
    q=np.load(manifest['q']['path'],mmap_mode='r',allow_pickle=False)
    mask=np.load(manifest['mask']['path'],mmap_mode='r',allow_pickle=False)
    need(q.dtype==np.float64 and mask.dtype==np.bool_ and q.shape==mask.shape==(24297126,),'One complete q/mask pair')
    at=valid=presented=union=0
    need(len(manifest['segments'])==len(train)==426,'Exactly426 teacher segments')
    segments={}
    for row,seg in zip(train,manifest['segments']):
        n=row['common_samples'];tr=original['train'][row['record']];stop=((n-192)//96)*96+191
        need(seg['record']==row['record'] and seg['subject']==row['subject'] and seg['start']==at and seg['stop']==at+n and seg['N']==n,'Complete student-order q segments')
        need(seg['T_phase_offset']==tr['offset'] and seg['T_native_windows']==tr['readout_windows'] and seg['EEG_path']==row['eeg_path'],'Original T offset preserved through keyed join')
        expected=np.zeros(n,bool);expected[1:stop]=True
        actual=mask[at:at+n];wave=q[at:at+n]
        need(np.array_equal(actual,expected) and np.isfinite(wave).all() and np.array_equal(wave[~actual],np.zeros((~actual).sum())),'All valid support and excluded finite-zero placeholders')
        valid+=int(actual.sum())
        count=(n-1920)//960+1
        for start in range(0,count*960,960):presented+=int(expected[start:start+1920].sum())
        union+=int(expected[:(count-1)*960+1920].sum())
        segments[row['record']]=seg;at+=n
    need((at,valid,presented,union)==(24297126,24275628,47396664,24107064),'Independent q support/presentation/union counts')
    costs=read(root/'TEACHER_INFERENCE_COSTS.json');need(len(costs)==1278,'All once-only W costs')
    seen=set();calls=points=0
    for c in costs:
        key=(c['record'],c['seed']);need(key not in seen,'Unique teacher model-record cost');seen.add(key)
        row=next(r for r in train if r['record']==c['record']);n=row['common_samples']
        cc=(n+4095)//4096;pp=sum(min(n,a+4096+124)-max(0,a-124) for a in range(0,n,4096))
        need(c['calls']==cc and c['input_points']==pp and math.isfinite(c['wall_seconds']),'Actual W core/halo input accounting')
        calls+=cc;points+=pp
    need(seen=={(r['record'],seed) for r in train for seed in (1024,2026,31415)} and (calls,points)==(18528,77165193),'Complete teacher W geometry')

    # Independent Ccap design/Hann, using only inherited latent/P and frozen coefficients.
    readouts={};arrays={}
    for entry in p['T']:
        assets=entry['assets']
        with np.load(assets['TRAIN_TRANSFORMS.npz'],allow_pickle=False) as z:stats={k:z[k].copy() for k in z.files}
        with np.load(assets['Ccap_lambda0.01_COEFFICIENTS.npz'],allow_pickle=False) as z:coef,bias=z['coef'].copy(),z['bias'].copy()
        affine=read(assets['P_FT_BASELINE.json'])['calibration'];readouts[entry['seed']]=(affine,stats,coef,bias)
        arrays[entry['seed']]={name:{k:np.load(path,mmap_mode='r',allow_pickle=False) for k,path in entry['phases'][name].items()} for name in ('train','val')}
    def t_wave(seed,row,name):
        tr=original[name][row['record']];a=tr['offset'];n=tr['readout_windows'];z=arrays[seed][name]
        return core.physical(z['Z'][a:a+n],z['P'][a:a+n],*readouts[seed],row['common_samples'])[0]

    masks={r['record']:[] for r in val}
    for b in read(mask_path)['blocks']:
        if b['record'] in masks:masks[b['record']].append(b)
    targets={r['envelope_path']:np.load(r['envelope_path'],mmap_mode='r',allow_pickle=False).reshape(-1) for r in val}
    reference=read(root/'REFERENCE_METRICS.json');waves={name:{} for name in ('T3','W3','E3','C6','ETW9')}
    bridge_rows=0
    wh=[np.load(e['VAL_cache'],allow_pickle=False) for e in p['W']]
    eh=[np.load(e['VAL_cache'],allow_pickle=False) for e in p['E']]
    aff=[]
    for entry in p['E']:
        with np.load(entry['affine'],allow_pickle=False) as z:aff.append((float(z['a']),float(z['b'])))
    gold={}
    for family,key in [('T','segments'),('W','blocks'),('E','blocks')]:
        for e in p[family]:
            oldgold=read(e['reference']);oldgold=oldgold['metrics'] if family=='T' else oldgold
            gold[(family,e['seed'])]={(b['record'],b['start']):b for b in oldgold[key]}
    gold[('E3',0)]={(b['record'],b['start']):b for b in read(d44/'L_E_3SEED_METRICS.json')['blocks']}
    def gold_check(row,wave,family,seed):
        nonlocal bridge_rows
        stop=((len(wave)-192)//96)*96+191;y=targets[row['envelope_path']]
        for b in masks[row['record']]:
            if not b['eligible']:continue
            lo=max(1,b['start']);hi=min(stop,b['start']+3840);v=core.score(wave[lo:hi],y[lo:hi]);g=gold[(family,seed)][(row['record'],b['start'])]
            need(g['samples']==hi-lo==b['samples'],'Gold bridge identical point support')
            for k in ('r','MSE'):close(v[k],g[k],'Independent original gold reference '+family+'/'+k)
            bridge_rows+=1
    try:
        for i,row in enumerate(val):
            ts=[];ws=[];es=[]
            for j,seed in enumerate((1024,2026,31415)):
                t=t_wave(seed,row,'val');w=np.asarray(wh[j][f'p{i:03}'],np.float64);a,b=aff[j];e=a*np.asarray(eh[j][f'p{i:03}'][0],np.float64)+b
                need(t.shape==w.shape==e.shape==(row['common_samples'],),'Reference physical coordinates')
                for family,wave in [('T',t),('W',w),('E',e)]:gold_check(row,wave,family,seed)
                ts.append(t);ws.append(w);es.append(e)
            t=np.add.reduce(ts)/3;w=np.add.reduce(ws)/3;e=np.add.reduce(es)/3;gold_check(row,e,'E3',0)
            for name,wave in [('T3',t),('W3',w),('E3',e),('C6',(t+w)/2),('ETW9',(t+w+e)/3)]:waves[name][f'p{i:03}']=wave
    finally:
        for h in wh+eh:h.close()
    need(bridge_rows==7520 and read(root/'REFERENCE_COMPLETED.json')['blocks']==7520,'All old gold bridges independently checked')
    references={name:scored(reference[name],wave,val,masks,targets,core) for name,wave in waves.items()}
    del waves

    # Only two predefined TRAIN core ranges per seed. No continuous-record NN.
    sys.path.insert(0,str(old/'input_v04'))
    spec=importlib.util.spec_from_file_location('d49_audit_original_W',old/'input_v04/pub_01_s03_ss07_seawave_seen_model.py')
    sw=importlib.util.module_from_spec(spec);spec.loader.exec_module(sw)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=False
    with np.load(norm_path,allow_pickle=False) as z:mean,std=z['mean'].copy(),z['std'].copy()
    E=[np.load(e['TRAIN_prediction'],mmap_mode='r',allow_pickle=False) for e in p['E']]
    spots=[]
    for item in f['teacher_spots']:
        row=next(r for r in train if r['record']==item['record']);n=row['common_samples'];a,b=item['start'],item['stop'];lo,hi=item['input_start'],item['input_stop']
        raw=np.load(row['eeg_path'],mmap_mode='r',allow_pickle=False);raw=raw.T if raw.shape[0]==64 else raw
        # Same complete-record normalization coordinates, then the exact original halo.
        normalized=((np.asarray(raw[:n],np.float32)-mean)/std).astype(np.float32)
        tensor=torch.from_numpy(np.ascontiguousarray(normalized[lo:hi].T[None])).cuda()
        tmean=np.zeros(b-a);emean=np.zeros(b-a);wmean=np.zeros(b-a);segment=segments[row['record']]
        for j,seed in enumerate((1024,2026,31415)):
            tmean+=t_wave(seed,row,'train')[a:b]/3
            aa,bb=aff[j];emean+=(aa*E[j][segment['start']+a:segment['start']+b]+bb)/3
            entry=next(x for x in p['W'] if x['seed']==seed)
            net=sw.model(.2).cuda().eval();net.load_state_dict(torch.load(entry['path'],map_location='cpu',weights_only=True),strict=True)
            with torch.no_grad():out=net(tensor)[0,0,a-lo:b-lo].cpu().double().numpy()
            need(out.shape==(b-a,) and np.isfinite(out).all(),'Bounded original W core output')
            wmean+=out/3;spots.append(dict(record=row['record'],seed=seed,start=a,stop=b,input_start=lo,input_stop=hi,NN_calls=1))
            del net,out
        expected=(tmean+wmean+emean)/3;keep=mask[segment['start']+a:segment['start']+b]
        close(expected[keep],q[segment['start']+a:segment['start']+b][keep],'Independent limited teacher mixture spot','teacher_NN',1e-5,1e-5)
        del tensor,normalized,raw
    need(len(spots)==6,'Exactly six teacher W calls and zero T/E forwards')
    torch.backends.cudnn.allow_tf32=False
    return dict(full_q_points=at,full_valid_mask_points=valid,per_epoch_auxiliary_presentations=presented,auxiliary_union=union,
      gold_reference_blocks=bridge_rows,reference_rules=references,W_NN_spots=spots,W_NN_calls=6,T_E_NN_calls=0,
      full_teacher_NN_replay=False,new_fits=0,new_calibration=0)
