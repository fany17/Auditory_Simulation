"""D43 independent stdlib-only training/validation geometry and historical cost."""
from pathlib import Path
import hashlib,json,math
B=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01')
D=B/'s03_seawave_seen_reference_20261106'
PINS={'INVENTORY.json':'9f9ccde5d9645213ce88adba6833ccba8ea3a4c685871ab18c7d55dc612f8732','report01/FIT_COSTS.json':'5d3ce1a1e08d819a1f0b8db353ca030eaaa50decde64d2eb6c6adfa88ed26f5c','PROTOCOL_V04.json':'8442767e6fb1a220bab129d2c2163321e760610102fdefb986f43a06079f7476'}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,h in PINS.items():assert sha(D/name)==h,name
inv=read(D/'INVENTORY.json');train=inv['phase_records']['train'];val=inv['phase_records']['val'];costs=read(D/'report01/FIT_COSTS.json')
assert len(train)==426 and len(val)==49 and len({x['subject'] for x in train})==70 and len({x['subject'] for x in val})==49
assert not ({x['record'] for x in train}&{x['record'] for x in val})
counts=[(r['common_samples']-512)//6+1 for r in train];windows=sum(counts);updates=(windows+7)//8
unique=sum((n-1)*6+512 for n in counts);all_train=sum(r['common_samples'] for r in train);all_val=sum(r['common_samples'] for r in val)
calls=times=0
for r in val:
 n=r['common_samples']
 for start in range(0,n,4096):calls+=1;times+=min(n,start+4096+124)-max(0,start-124)
p=[r for r in costs if r['stage']=='personal'];i=[r for r in costs if r['stage']=='initial'];assert len(p)==147 and len(i)==3
old_updates=sum(r['actual']['optimizer_updates'] for r in p);old_seconds=math.fsum(r['committed_elapsed_seconds'] for r in p)
x=dict(passed=True,original_sources=PINS,source_sha256=sha(Path(__file__)),TRAIN_records=426,TRAIN_people=70,VAL_records=49,VAL_people=49,
       windows_per_epoch=windows,updates_per_epoch=updates,tail_batch=windows%8 or 8,unique_target_coordinates=unique,uncovered_tail=all_train-unique,
       target_presentations_per_epoch=windows*512,maximum_updates=3*30*updates,maximum_target_presentations=3*30*windows*512,
       VAL_calls_per_pass=calls,VAL_input_times_per_pass=times,maximum_VAL_passes=93,maximum_VAL_calls=93*calls,maximum_VAL_input_times=93*times,
       full_TRAIN_VAL_FP32_EEG_target_bytes=(all_train+all_val)*65*4,scheduler_batch_increments_count=updates+1,
       maximum_base_epoch_wd=.01*math.sqrt(8/(windows*10)),historical_matched_updates=old_updates,historical_matched_worker_seconds=old_seconds,
       historical_rate_seconds_per_update=old_seconds/old_updates,projected_worker_hours=90*updates*(old_seconds/old_updates)/3600,
       projection_is_not_new_measurement_or_ETA=True,new_NN=0,new_fits=0,scientific_arrays_read=0)
assert (windows,updates,unique,calls,times,x['full_TRAIN_VAL_FP32_EEG_target_bytes'])==(4013433,501680,24296154,752,3109389,7080364460)
assert (x['maximum_updates'],x['maximum_VAL_calls'],x['maximum_VAL_input_times'])==(45151200,69936,289173177)
out=B/'s03_population_ft_preparation_20261203/COORDINATOR_GEOMETRY.json'
with out.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
print(json.dumps(x))
