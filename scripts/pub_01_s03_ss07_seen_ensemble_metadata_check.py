"""D40 independent metadata only: original 69-row offsets, fixed 48-person support."""
from pathlib import Path
from collections import Counter
import hashlib
import json

HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01')
BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
MASK=HOME/'s03_incremental_continuity_20261101/SPARR_TEST_MASK.json'
MANIFEST=HOME/'s03_strong_baselines_20261015/transformer_available01/prepared/manifest_frozen.json'
D29=BASE/'s03_personal_transformer_control_20261118/INPUTS.json'
OUT=BASE/'s03_fixed_multiseed_waveform_20261203/COORDINATOR_D40_METADATA.json'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    data=read(MASK);manifest=read(MANIFEST);inv=read(D29)
    identities={str(p):sha(p) for p in [MASK,MANIFEST,D29]}
    assert identities[str(MASK)]=='ffc8b151201e06c1b842e3ca896978cab6d5b7555fa7f61848f242d9928492c7'
    assert identities[str(D29)]=='f433f21f7652dc4953c2de1950db05b09ae88baa4519f7a4f1238287e801f70c'
    all_seen=[r for r in data['records'] if r['phase']=='test_seen'];assert len(all_seen)==69
    original={r['record']:r for r in manifest['records'] if r['phase']=='test_seen'}
    assert {r['record'] for r in all_seen}==set(original)
    offset=0
    for r in all_seen:
        assert r['phase_offset']==offset
        count=(r['common_samples']-192)//96+1
        assert count==r['readout_windows']
        for field in ['common_samples','eeg_path','subject','story']:assert r[field]==original[r['record']][field]
        offset+=count
    assert offset==36573
    selected=[r for r in all_seen if r['subject'] in inv['subjects']]
    assert len(selected)==len({r['subject'] for r in selected})==48
    assert sorted(set(inv['subjects'])-{r['subject'] for r in selected})==['sub-001']
    fit_rows=[r for phase in inv['phases'].values() for r in phase]
    assert not {r['record'] for r in selected}&{r['record'] for r in fit_rows}
    assert not {r['eeg_path'] for r in selected}&{r['eeg_path'] for r in fit_rows}
    masks={r['record']:r for r in data['record_masks']};details=[];nt=ct=nw=cw=retained=points=blocks=ns=0
    for r in selected:
        n=r['common_samples'];off=r['phase_offset'];k=r['readout_windows']
        batch_sizes=[min(64,offset-b) for b in range(off//64*64,off+k,64)]
        cores=[(max(0,a-124),min(n,a+4096+124)) for a in range(0,n,4096)]
        m=masks[r['record']];assert m['common_samples']==n and m['windows']==k
        assert all(b['eligible'] and b['start']+3840<=n for b in m['blocks'])
        assert all(b['samples']==3840-(b['start']==0) for b in m['blocks'])
        nt+=sum(batch_sizes);ct+=len(batch_sizes);nw+=sum(z-a for a,z in cores);cw+=len(cores)
        retained+=k;points+=sum(b['samples'] for b in m['blocks']);blocks+=len(m['blocks']);ns+=n
        details.append(dict(subject=r['subject'],record=r['record'],story=r['story'],source_family=r['source_family'],common_samples=n,
            original_phase_offset=off,native_retained=k,T_calls=len(batch_sizes),T_input_windows=sum(batch_sizes),
            W_calls=len(cores),W_input_sample_times=sum(z-a for a,z in cores),blocks=len(m['blocks']),effective_points=sum(b['samples'] for b in m['blocks'])))
    cache_bytes=ns*57+len(selected)*2*128
    result=dict(passed=True,source_sha256=sha(Path(__file__)),source_json_sha256=identities,
        all_seen_records=69,all_seen_native_windows=offset,selected_people=48,missing_person=['sub-001'],
        stories=dict(Counter(r['story'] for r in selected)),record_overlap_trainval=0,path_overlap_trainval=0,
        fixed_blocks=blocks,fixed_effective_points=points,total_common_samples=ns,
        T_model_records=144,W_model_records=144,T_forward_calls=3*ct,T_input_native_windows=3*nt,T_retained_native_windows=3*retained,
        W_forward_calls=3*cw,W_input_sample_times=3*nw,seven_column_cache_npy_bytes=cache_bytes,
        output_rules=12,block_rows=12*blocks,person_rows=12*48,story_rows=12*5,paired_people_rows=5*48,
        independent_NN_spotcheck_record=selected[0]['record'],independent_NN_spotcheck_subject=selected[0]['subject'],
        real_arrays_read=0,NN=0,fits=0,details=details)
    assert (blocks,points,3*ct,3*nt,3*cw,3*nw)==(596,2288592,1314,83991,1800,7623909)
    assert cache_bytes<256*1024**2
    with OUT.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='details'}))

if __name__=='__main__':main()
