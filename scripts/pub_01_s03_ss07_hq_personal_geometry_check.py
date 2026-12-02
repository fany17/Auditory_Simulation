"""Independent stdlib geometry for a possible matched personal HQ stage; no model/data arrays."""
import hashlib,json,math,pathlib,time
BASE=pathlib.Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
SOURCE=BASE/'s03_personal_transformer_control_20261118/INPUTS.json'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c'
d=json.loads(SOURCE.read_text())
t=time.monotonic();people=[];total=dict(records=0,raw_sample_times=0,spans=0,updates=0,nominal_target_presentations=0,valid_target_presentations=0,missing_if_drop_incomplete_320=0,spans_with_incomplete_320=0,native320_windows=0,tail320_windows=0)
for subject in d['subjects']:
    rows=d['personal_train'][subject];acc={k:0 for k in total};batch=[]
    acc['records']=len(rows);acc['raw_sample_times']=sum(r['common_samples'] for r in rows)
    def flush():
        if not batch:return
        windows=set()
        for r,s in batch:
            n=r['common_samples'];end=((n-192)//96)*96+191
            left=max(s,1);right=min(s+512,end);cut=n//320*320
            assert 0<=left<right<=n
            acc['spans']+=1;acc['valid_target_presentations']+=right-left
            missing=max(0,right-max(left,cut))
            acc['missing_if_drop_incomplete_320']+=missing
            acc['spans_with_incomplete_320']+=int(missing>0)
            for i in range(left//320,min((right-1)//320,n//320-1)+1):
                windows.add((r['record'],i,False))
            if right>cut:
                assert n>=320 and n-320<=cut
                windows.add((r['record'],n-320,True))
        acc['native320_windows']+=len(windows)
        acc['tail320_windows']+=sum(w[2] for w in windows)
        acc['updates']+=1;batch.clear()
    for r in rows:
        for s in range(0,r['common_samples']-512+1,6):
            batch.append((r,s))
            if len(batch)==8:flush()
    flush();acc['nominal_target_presentations']=512*acc['spans']
    for k,v in acc.items():total[k]+=v
    people.append(dict(subject=subject,**acc))
assert len(people)==49 and total['records']==305 and total['raw_sample_times']==17232052
assert total['spans']==2846186 and total['updates']==355800
assert total['valid_target_presentations']==1457169056
mask=pathlib.Path('/home/fanyu/auditory_simulation_m6a/pub_01/s03_incremental_continuity_20261101/block_eligibility/val.json')
assert hashlib.sha256(mask.read_bytes()).hexdigest()=='c655eda48e136de39c686bcedd04049d4bfc4414bfd201d38119aea36f869c22'
blocks=json.loads(mask.read_text())['blocks']
valn={r['record']:r['common_samples'] for r in d['phases']['val']}
eligible=[b for b in blocks if b['eligible']]
# Full 3840 blocks already lie within D34's unchanged native320 prefixes.
assert len(eligible)==752
val_covered=all(b['start']+3840<=valn[b['record']]//320*320 for b in eligible)
result=dict(kind='PROPOSED_GEOMETRY_NOT_A_FORMAL_PROTOCOL',source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),input_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    no_signal_arrays=True,no_model_import=True,NN=0,optimizer_updates=0,subjects=49,per_all_people_one_pass=total,
    upper_3seeds_21passes={k:v*63 for k,v in total.items() if k not in ['records','raw_sample_times']},
    original_VAL_752_blocks_inside_native320_prefix=val_covered,
    tail_proposal='Only points after last complete global320 tile use the suffix of a real [N-320,N) window; no padding, no target loss changes. Frozen VAL points remain original D34 coordinates.',
    people=people,wall_seconds=time.monotonic()-t)
out=BASE/'s03_hq_decaf_strong_20261202/COORDINATOR_HQ_PERSONAL_GEOMETRY_V02.json'
with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in result.items() if k!='people'}))

