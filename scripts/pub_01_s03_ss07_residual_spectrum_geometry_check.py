"""Independent D36 metadata-only geometry check; no numerical payload decoding."""
import json,hashlib,collections
from pathlib import Path
root=Path(r"E:/BCI_LFP_EEG/Project/0_EEG_Explanation_Auditory/_worktrees/Auditory_Simulation_ss06")
base=root/'reports/pub_01/s03/incremental_continuity/source_held_reliability/run01'
p=json.loads((base/'PROTOCOL_V03.json').read_text())
manifest=json.loads((base/'results/CACHE_CAL.json').read_text())
by={x['row']['record']:x for x in manifest}
rows=[]
for r in p['calibration']:
 n=r['common_samples']; stop=((n-192)//96)*96+191; valid=stop-1; seg=valid//3840
 g=next(g for g in p['calibration_geometry'] if g['record']==r['record'])
 assert valid==g['all_Hann_valid_points']
 m=by[r['record']]
 assert m['arrays']['waves']['shape']==[n,7] and m['arrays']['valid']['shape']==[n]
 rows.append(dict(subject=r['subject'],record=r['record'],family=r['source_family'],n=n,start=1,stop=stop,valid=valid,segments=seg,points=seg*3840,tail=valid-seg*3840))
subjects=collections.Counter();families=collections.Counter()
for r in rows:subjects[r['subject']]+=r['segments'];families[r['family']]+=r['segments']
out=dict(records=len(rows),subjects=len(subjects),families=dict(families),common_samples=sum(r['n'] for r in rows),valid=sum(r['valid'] for r in rows),segments=sum(r['segments'] for r in rows),segment_points=sum(r['points'] for r in rows),tail=sum(r['tail'] for r in rows),min_segments=min(subjects.values()),max_segments=max(subjects.values()),seeds=p['seeds'],payload_reads=0,NN=0,updates=0,rows=rows,subject_segments=dict(subjects))
print(json.dumps({k:v for k,v in out.items() if k not in ('rows','subject_segments')},ensure_ascii=False))
dest=root/'reports/pub_01/s03/incremental_continuity/personal_hq_control/run01/COORDINATOR_D36_GEOMETRY.json'
assert not dest.exists()
out['metadata_sha256']={str(x.relative_to(root)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [base/'PROTOCOL_V03.json',base/'results/CACHE_CAL.json']}
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
