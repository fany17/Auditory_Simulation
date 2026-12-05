"""D44 source/JSON/CSV/stat-only audio and30s geometry feasibility; no arrays/NN/features."""
import csv,datetime,hashlib,json,math
from pathlib import Path
HOME=Path('/home/fanyu/auditory_simulation_m6a/pub_01');BASE=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
OUT=BASE/'s03_long_window_audio_metadata_20261203'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csv_read(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    OUT.mkdir(exist_ok=False)
    invpath=BASE/'s03_seawave_seen_reference_20261106/INVENTORY.json';inv=json.loads(invpath.read_text())
    rolepath=HOME/'s06/raw_stimulus_roles_20260920_v2/raw_stimulus_inventory.csv'
    provpath=HOME/'s06/sparrkulee_stimulus_audit_20260919_v2/stimulus_provenance.csv'
    qcpath=HOME/'s06/sparrkulee_format_qc_20260919_v1/format_qc.jsonl'
    roles={x['expanded_server_path']:x for x in csv_read(rolepath)};provs={x['story']:x for x in csv_read(provpath)}
    qc={}
    with qcpath.open() as f:
        for line in f:
            x=json.loads(line)
            if x.get('format')=='NPZ_GZIP' and x.get('expanded_server_path'):qc[x['expanded_server_path']]=x
    phases=inv['phase_records'];rows=phases['train']+phases['val'];stories=sorted({x['story'] for x in rows});audio=[]
    for st in stories:
        sr=[x for x in rows if x['story']==st];paths={x['audio_path'] for x in sr};assert len(paths)==1
        path=Path(next(iter(paths)));a=roles[str(path)];p=provs[st];q=qc[str(path)]
        assert path.exists() and a['role']=='PUBLISHED_STIMULUS_AUDIO' and a['data_dict_comparison']=='EXACT' and a['status']=='PASS_RAW_NPZ_METADATA'
        assert p['status']=='PASS_STIMULUS_PROVENANCE' and p['envelope_matches_data_dict']=='True' and float(p['first_trigger_s'])==0
        fs=int(float(a['sample_rate_hz']));n=int(a['samples']);assert fs==48000 and int(p['raw_stimulus_samples'])==n and int(float(p['raw_trigger_sr']))==fs
        assert len(q['arrays']['audio']['shape'])==1 and q['arrays']['audio']['shape'][0]==n and q['arrays']['audio']['dtype']=='float32'
        # Conditional exact grid, no STFT execution: n_fft=win1200, centered zero padding, hop375.
        frames128=1+n//375;mel64=(frames128+1)//2;maxcommon=max(x['common_samples'] for x in sr)
        assert mel64>=maxcommon and all(x['envelope_path']==p['envelope_path'] for x in sr)
        audio.append(dict(story=st,path=str(path),source_relative=a['source_npz_gzip'],source_fs=fs,source_samples=n,source_dtype='float32',
            source_payload_bytes=n*4,NPZ_file_bytes=path.stat().st_size,NPZ_mtime_ns=path.stat().st_mtime_ns,
            native_wave_duration_seconds=n/fs,published_envelope_samples=int(p['envelope_samples']),max_common_samples=maxcommon,
            first_trigger_s=float(p['first_trigger_s']),time_map='64Hz index j -> original audio time j/64, nominal old coordinate contract lag0',
            proposed_frames128=frames128,proposed_Mel64_frames=mel64,frames_beyond_maxcommon=mel64-maxcommon,
            proposed_10band_FP32_bytes=mel64*10*4,records=len(sr),historical_exact_publisher_audio_match=True,physical_sync='UNKNOWN'))
    metadata={};per_record=[]
    for phase in ['train','val']:
        rs=phases[phase]
        for row in rs:
            n=row['common_samples'];count=max(0,(n-1920)//(960 if phase=='train' else 1920)+1)
            covered=0 if not count else (count-1)*(960 if phase=='train' else 1920)+1920
            per_record.append(dict(phase=phase,record=row['record'],subject=row['subject'],story=row['story'],common_samples=n,offset_samples=0,
                windows=count,input_points=count*1920,covered_unique_points=covered,uncovered_record_tail=n-covered,
                deployment_record_B8_calls=math.ceil(count/8),source_audio_path=row['audio_path']))
        pr=[x for x in per_record if x['phase']==phase];nw=sum(x['windows'] for x in pr);points=sum(x['common_samples'] for x in pr)
        metadata[phase]=dict(records=len(rs),people=len({x['subject'] for x in rs}),unique_stories=len({x['story'] for x in rs}),common_points=points,
            windows_per_pass=nw,global_B8_training_updates=math.ceil(nw/8) if phase=='train' else None,
            global_B8_tail=nw%8 or 8 if phase=='train' else None,record_B8_deployment_calls=sum(x['deployment_record_B8_calls'] for x in pr),
            input_sample_times_per_pass=nw*1920,unique_covered_points=sum(x['covered_unique_points'] for x in pr),
            uncovered_record_tails=sum(x['uncovered_record_tail'] for x in pr),
            EEG_FP32_payload_bytes=points*64*4,existing_envelope_FP32_payload_bytes=points*4,per_record_Mel_FP32_payload_bytes=points*10*4)
    maskpath=HOME/'s03_incremental_continuity_20261101/block_eligibility/val.json';mask=json.loads(maskpath.read_text());nv={x['record']:x['common_samples'] for x in phases['val']}
    blocks=[x for x in mask['blocks'] if x['eligible']];assert len(blocks)==752
    assert all(x['start']+3840<=nv[x['record']]//1920*1920 for x in blocks)
    for rec in phases['val']:
        pr=next(x for x in per_record if x['record']==rec['record']);assert pr['windows']>0
    audit=dict(date_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_sha256=sha(__file__),mode='METADATA_ONLY_NOT_EXTRACTION',
        scientific_arrays_opened=0,NN=0,optimizer_updates=0,new_audio_or_neural_data_downloads=0,new_Mel_generated=False,
        source_metadata={str(p):sha(p) for p in [invpath,rolepath,provpath,qcpath,maskpath]},
        audio_unique_stories=len(audio),source_rate_set=sorted({x['source_fs'] for x in audio}),all_first_trigger_zero=True,
        legal_existing_sources_present=True,all46_prior_exact_matches=True,
        unique_NPZ_file_bytes=sum(x['NPZ_file_bytes'] for x in audio),unique_FP32_wave_payload_bytes=sum(x['source_payload_bytes'] for x in audio),
        proposed_unique_10band_FP32_Mel_bytes=sum(x['proposed_10band_FP32_bytes'] for x in audio),
        per_record_Mel_FP32_duplicate_bytes=sum(x['per_record_Mel_FP32_payload_bytes'] for x in metadata.values()),
        original_EEG_plus_envelope_FP32_payload_bytes=sum(x['EEG_FP32_payload_bytes']+x['existing_envelope_FP32_payload_bytes'] for x in metadata.values()),
        phase_geometry=metadata,original_VAL_score_blocks=752,original_VAL_score_valid_points=sum(x['samples'] for x in blocks),
        all_original_score_blocks_covered_by_full_30s_tiles=True,score_points_dropped=0,
        conditional_60ep_two_roles_three_seeds=dict(status='Budget illustration only, not frozen training authorization',fits=6,
            updates=metadata['train']['global_B8_training_updates']*60*6,
            TRAIN_window_presentations=metadata['train']['windows_per_pass']*60*6,
            TRAIN_EEG_sample_time_presentations=metadata['train']['input_sample_times_per_pass']*60*6,
            TRAIN_envelope_target_presentations=metadata['train']['input_sample_times_per_pass']*60*6,
            TRAIN_Mel_scalar_presentations_joint3seeds_only=metadata['train']['input_sample_times_per_pass']*60*3*10,
            VAL_60passes_record_B8_calls=metadata['val']['record_B8_deployment_calls']*60*6,
            VAL_60passes_window_presentations=metadata['val']['windows_per_pass']*60*6,
            VAL_60passes_input_points=metadata['val']['input_sample_times_per_pass']*60*6),
        proposed_extraction_grid=dict(input_audio_fs=48000,n_fft=1200,win_length=1200,window='Hann periodic',hop=375,center=True,pad='zero',power=2,mel_scale='Slaney',norm='Slaney',bands=10,fmin=0,fmax=5000,log=False,resample='polyphase1/2 128Hz->64Hz, zero-time-phase preserving',
            status='Explicit conditional adaptation proposal; paper leaves FFT length/centering/resampler unspecified; not executed'),
        records=per_record,audio_sources=audio,physical_sync='Inherited publisher coordinate, hardware sync not independently proved',
        old_phase_offset_not_a_signal_offset='D29/D27 phase_offset is the old192-window concatenation cursor, never audio time or a30s grid shift')
    with (OUT/'INTERFACE_GEOMETRY.json').open('x') as f:json.dump(audit,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in audit.items() if k not in ['records','audio_sources']}))
if __name__=='__main__':main()
