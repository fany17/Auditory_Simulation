"""Independent D37 saved-model, inner selection and full outer-cache audit.
No production imports, no fitting, no expert NN. Four prespecified EEG spot checks.
"""
import os
os.sched_setaffinity(0,[0,1,2,3])
os.environ.update(OPENBLAS_NUM_THREADS="4",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",CUDA_VISIBLE_DEVICES="")
import csv,hashlib,importlib.util,json,math,resource,time
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path("/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_probe_20261203")
OUT=ROOT/"coordinator_audit_v01"
PROTOCOL_SHA="b9db6092608fb4970646e26f122a630b79ace6d94859be533470494716482ecc"
CORE_SHA="8a88087dc30fe0e6a547d83662dae6c5af5ccee6a6a0a47f18bad64f160aeae5"
ATOL=2e-10
RTOL=2e-8
checks=0
max_abs=0.
max_bound_fraction=0.
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def js(p):return json.loads(Path(p).read_text())
def rows(name):
 with (ROOT/(name+".csv")).open(newline="") as f:return list(csv.DictReader(f))
def ck(a,b,label):
 global checks,max_abs,max_bound_fraction
 a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
 assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),label
 delta=np.abs(a-b);bound=ATOL+RTOL*np.maximum(np.abs(a),np.abs(b))
 checks+=a.size;max_abs=max(max_abs,float(delta.max(initial=0)));max_bound_fraction=max(max_bound_fraction,float((delta/bound).max(initial=0)))
 assert np.all(delta<=bound),(label,float(delta.max(initial=0)),float((delta/bound).max(initial=0)))
def score(pred,y):
 pred=np.asarray(pred,np.float64);y=np.asarray(y,np.float64)
 assert pred.ndim==2 and len(y)==len(pred)==3840
 pc=pred-pred.mean(axis=0);yc=y-y.mean()
 yp=float(np.dot(yc,yc));pp=np.einsum("ij,ij->j",pc,pc)
 a=np.ptp(pred,axis=0)==0;b=np.ptp(y)==0
 rr=np.zeros(pred.shape[1]);use=(~a)&(not b)&(pp>0)&(yp>0)
 rr[use]=np.einsum("ij,i->j",pc[:,use],yc)/np.sqrt(pp[use]*yp)
 return rr,np.mean((pred-y[:,None])**2,axis=0),a,b
def istrue(v):assert v in ("True","False");return v=="True"
def main():
 start=time.monotonic();cpu=time.process_time()
 p=js(ROOT/"PROTOCOL_V01.json");done=js(ROOT/"COMPLETED.json");ex=js(ROOT/"EXIT.json")
 assert sha(ROOT/"PROTOCOL_V01.json")==PROTOCOL_SHA==done["protocol_sha256"]
 assert done["passed"] and ex["true_Popen_wait"] and ex["exit_code"]==0
 assert js(ROOT/"SUPERVISOR_EXIT.json")["passed"] and not (ROOT/"FAILURE.json").exists() and not (ROOT/"SUPERVISOR_FAILURE.json").exists()
 assert not OUT.exists(),"Unique audit; no automatic rerun"
 assert sha(ROOT/"COORDINATOR_AUDIT_CORE.py")==CORE_SHA
 sp=importlib.util.spec_from_file_location("independent_selection",ROOT/"COORDINATOR_AUDIT_CORE.py");ac=importlib.util.module_from_spec(sp);sp.loader.exec_module(ac)
 for path,digest in p["sources"].items():assert sha(path)==digest,path
 for path,expected in p["input_assets"].items():
  st=Path(path).stat();assert st.st_size==expected["bytes"] and st.st_mtime_ns==expected["mtime_ns"],path
 identity=js(ROOT/"WORKER_PROCESS.json");pre=js(ROOT/"PREIMPORT.json")
 assert all(identity[k]==pre[k]==ex[k] for k in ("PID","UID","startticks"))
 assert pre["protocol_sha256"]==PROTOCOL_SHA and pre["CPUs"]==list(range(16))
 OUT.mkdir()
 (OUT/"FROZEN.json").write_text(json.dumps(dict(protocol_sha256=PROTOCOL_SHA,source_sha256=sha(__file__),core_sha256=CORE_SHA,atol=ATOL,rtol=RTOL,
  scope="10 saved models and all inner scalar selection; all12683 outer cached segment scores and aggregates; first record/first3840 segment in each4families rawEEG coefficient prediction; no refit/NN"),indent=2)+"\n")
 rr={r["rid"]:r for r in p["records"]};assert len(rr)==85
 fam=p["families"];seeds=p["seeds"];rules=p["rules"];alpha=p["alphas"]
 assert len(rules)==11 and len(fam)==4 and seeds==[1024,2026,31415]
 for r in rr.values():
  assert all(s["stop"]-s["start"]==3840 and s["stop"]+32<=r["n"] for s in r["segments"])
 selections=js(ROOT/"INNER_SELECTION_FROZEN.json")
 assert selections["all_inner_complete"] and not selections["outer_predictions_or_scores_created"]
 assert sha(ROOT/"INNER_SELECTION_FROZEN.json")==done["inner_choices_frozen_sha256"]
 tables={name:rows(name) for name in done["table_rows"]}
 assert all(len(tables[k])==v for k,v in done["table_rows"].items())
 assert len(tables["INNER_SEGMENTS"])==124524
 inner=defaultdict(list);response_names=["R1024","R2026","R31415","Y"]
 inner_person={};inner_candidate={}
 for q in tables["INNER_PEOPLE"]:
  key=(q["outer_family"],int(q["response"]),float(q["alpha"]),q["subject"]);assert key not in inner_person;inner_person[key]=q
 for q in tables["INNER_CANDIDATES"]:
  key=(q["outer_family"],int(q["response"]),float(q["alpha"]));assert key not in inner_candidate;inner_candidate[key]=q
 for q in tables["INNER_SEGMENTS"]:
  r=rr[int(q["rid"])];o=q["outer_family"];v=q["validation_family"];s=r["segments"][int(q["segment"])]
  assert r["family"]==v and o!=v and q["subject"]==r["subject"]
  assert q["TRAIN_pair"]=="__".join(f for f in fam if f not in (o,v))
  assert int(q["start"])==s["start"] and int(q["stop"])==s["stop"]
  assert float(q["alpha"]) in alpha and 0<=int(q["response"])<4
  inner[o].append(dict(subject=q["subject"],record=r["record"],start=s["start"],stop=s["stop"],r=float(q["r"]),mse=float(q["MSE"]),alpha=float(q["alpha"]),response=response_names[int(q["response"])]))
 verified_people=verified_candidates=0
 for o in fam:
  expected={(r["subject"],r["record"],s["start"],s["stop"]) for r in rr.values() if r["family"]!=o for s in r["segments"]}
  for ai in alpha:
   for response,name in enumerate(response_names):
    part=[x for x in inner[o] if x["alpha"]==ai and x["response"]==name]
    assert {(x["subject"],x["record"],x["start"],x["stop"]) for x in part}==expected
    metric=ac.macro_metrics(part);q=inner_candidate[o,response,ai]
    ck([metric["r"],metric["mse"]],[float(q["r"]),float(q["MSE"])],"inner candidate macro")
    assert int(q["people"])==len(metric["people"]);verified_candidates+=1
    for person,(rmean,mmean) in metric["people"].items():
     q=inner_person[o,response,ai,person]
     ck([rmean,mmean],[float(q["r"]),float(q["MSE"])],"inner person macro");verified_people+=1
  for role,names in (("residual",response_names[:3]),("direct",["Y"])):
   independent,candidates=ac.choose(inner[o],alpha,names)
   published=selections["choices"][o][role+"_all"]
   assert [x["alpha"] for x in published]==alpha
   for a,b in zip(candidates,published):ck([a["r"],a["mse"]],[b["r"],b["MSE"]],"selected candidate aggregate")
   # Published full-precision scalar ordering is authoritative for exact ties;
   # independent reaggregation is checked numerically, not coerced into bit identity.
   expected_best=min(published,key=lambda x:(-x["r"],x["MSE"],-x["alpha"]))
   assert selections["choices"][o][role]==expected_best
 assert verified_people==len(inner_person) and verified_candidates==len(inner_candidate)==144
 models=js(ROOT/"SERVER_ONLY_MODELS.json");assert len(models)==10
 outer={};model_arrays=[];seen_sets=set();total_vectors=0
 for m in models:
  fs=tuple(m["TRAIN_families"]);assert fs not in seen_sets;seen_sets.add(fs)
  expected=[r for r in rr.values() if r["family"] in fs];persons=defaultdict(int)
  for r in expected:persons[r["subject"]]+=len(r["segments"])*3840
  assert sorted(m["record_ids"])==sorted(r["rid"] for r in expected)
  assert m["TRAIN_person_points"]==dict(persons) and m["TRAIN_points"]==sum(persons.values()) and m["TRAIN_people"]==len(persons)
  assert m["protocol_sha256"]==PROTOCOL_SHA
  assert sha(m["model_path"])==m["model_sha256"] and Path(m["model_path"]).stat().st_size==m["model_bytes"]
  assert js(Path(m["model_path"]).parent/"IDENTITY.json")==m
  with np.load(m["model_path"],allow_pickle=False) as f:a={k:f[k].copy() for k in f.files}
  for k,v in a.items():assert np.isfinite(v).all(),k
  d=a["raw_weights"].shape[1];total_vectors+=d
  assert a["raw_weights"].shape==(2112,d) and a["raw_intercepts"].shape==(d,)
  assert a["xmean"].shape==a["xscale"].shape==a["constant_features"].shape==(2112,)
  assert np.all(a["xscale"]>0) and np.all(a["yscale"]>0)
  assert np.all(a["raw_weights"][a["constant_features"]]==0)
  assert np.all(a["raw_weights"][:,a["constant_responses"][a["response_indices"]]]==0)
  ck(a["raw_intercepts"],a["ymean"][a["response_indices"]]-a["xmean"]@a["raw_weights"],"physical intercept")
  if m["kind"]=="inner":
   assert len(fs)==2 and d==36
   ck(a["alphas"],np.repeat(alpha,4),"inner nine alpha")
   assert np.array_equal(a["response_indices"],np.tile(np.arange(4),9))
  else:
   assert m["kind"]=="outer" and len(fs)==3 and d==4
   o=next(f for f in fam if f not in fs);outer[o]=(m,a)
   ck(a["alphas"],[selections["choices"][o]["residual"]["alpha"]]*3+[selections["choices"][o]["direct"]["alpha"]],"outer selected alphas")
   assert np.array_equal(a["response_indices"],np.arange(4))
  model_arrays.append((m,a))
 assert total_vectors==232 and len(outer)==4
 neq=tables["NORMAL_EQUATIONS"];assert len(neq)==232
 assert {(q["kind"],q["key"],int(q["vector"])) for q in neq}=={(m["kind"],m["key"],j) for m,a in model_arrays for j in range(m["coefficient_vectors"])}
 assert all(math.isfinite(float(x["maximum_abs"])) and 0<=float(x["maximum_abs"])<=1.000001e-7 for x in neq)
 manifest=js(ROOT/"OOF_MANIFEST.json");assert sha(ROOT/"OOF_MANIFEST.json")==done["OOF_manifest_sha256"]
 assert sha(manifest["path"])==manifest["sha256"] and manifest["columns"]==["residual1024","residual2026","residual31415","direct_target"]
 cache=np.load(manifest["path"],mmap_mode="r",allow_pickle=False)
 assert cache.shape==(4427520,4) and cache.dtype==np.float64 and np.isfinite(cache).all()
 ms={(x["rid"],x["segment"]):x for x in manifest["segments"]};assert len(ms)==len(manifest["segments"])==1153
 assert set(ms)=={(r["rid"],s["index"]) for r in rr.values() for s in r["segments"]}
 flat=sorted((x["flat_start"],x["flat_stop"]) for x in ms.values())
 assert flat==[(i*3840,(i+1)*3840) for i in range(1153)]
 blocks={(x["rule"],int(x["rid"]),int(x["segment"])):x for x in tables["OUTER_SEGMENTS"]}
 assert len(blocks)==len(tables["OUTER_SEGMENTS"])==12683
 people=defaultdict(list);families=defaultdict(list);response_sums={};raw_spots=0
 first={f:next(r["rid"] for r in rr.values() if r["family"]==f) for f in fam}
 for r in rr.values():
  for key in ("waves","valid"):
   q=r["HELD"][key];assert sha(q["path"])==q["sha256"]
  waves=np.load(r["HELD"]["waves"]["path"],mmap_mode="r",allow_pickle=False);mask=np.load(r["HELD"]["valid"]["path"],mmap_mode="r",allow_pickle=False)
  assert waves.shape==(r["n"],7) and mask.shape==(r["n"],) and waves.dtype==np.float64 and mask.dtype==np.bool_
  sums=np.zeros(4);squares=np.zeros(4);minimum=np.full(4,np.inf);maximum=np.full(4,-np.inf)
  m,a=outer[r["family"]]
  for seg in r["segments"]:
   lo,hi=seg["start"],seg["stop"];key=(r["rid"],seg["index"]);q=ms[key]
   assert q["start"]==lo and q["stop"]==hi and q["flat_start"]==seg["flat_start"] and q["flat_stop"]==seg["flat_stop"] and q["model_sha256"]==m["model_sha256"]
   assert mask[lo:hi].all()
   y=np.asarray(waves[lo:hi,6]);base=(waves[lo:hi,:3]+waves[lo:hi,3:6])/2
   response=np.column_stack([y[:,None]-base,y]);sums+=response.sum(0);squares+=(response**2).sum(0);minimum=np.minimum(minimum,response.min(0));maximum=np.maximum(maximum,response.max(0))
   pred=np.asarray(cache[seg["flat_start"]:seg["flat_stop"]])
   if r["rid"]==first[r["family"]] and seg["index"]==0:
    raw=np.load(r["EEG_path"],mmap_mode="r",allow_pickle=False);raw=raw.T if raw.shape[0]==64 else raw
    xx=np.concatenate([np.asarray(raw[lo+lead:hi+lead],np.float64) for lead in range(33)],axis=1)
    ck(xx@a["raw_weights"]+a["raw_intercepts"],pred,"prespecified raw EEG to four outputs")
    raw_spots+=1
   pp=np.column_stack([base,base+a["ymean"][:3],base+pred[:,:3],pred[:,3],np.full(3840,a["ymean"][3])])
   rs,mm,cp,ct=score(pp,y)
   ck(rs[:3],rs[3:6],"intercept r invariant")
   for j,rule in enumerate(rules):
    q=blocks[rule,r["rid"],seg["index"]];assert q["subject"]==r["subject"] and q["outer_family"]==r["family"]
    assert int(q["start"])==lo and int(q["stop"])==hi
    ck([rs[j],mm[j]],[float(q["r"]),float(q["MSE"])],"outer physical cache score")
    assert istrue(q["constant_prediction"])==bool(cp[j]) and istrue(q["constant_target"])==bool(ct)
    people[rule,r["subject"]].append((float(rs[j]),float(mm[j])))
    families[rule,r["family"],r["subject"]].append((float(rs[j]),float(mm[j])))
  response_sums[r["rid"]]=(sums,squares,minimum,maximum)
 assert raw_spots==4
 for m,a in model_arrays:
  ym=np.zeros(4);yy=np.zeros(4);lo=np.full(4,np.inf);hi=np.full(4,-np.inf)
  for rid in m["record_ids"]:
   r=rr[rid];w=1/(m["TRAIN_people"]*m["TRAIN_person_points"][r["subject"]]);v=response_sums[rid]
   ym+=w*v[0];yy+=w*v[1];lo=np.minimum(lo,v[2]);hi=np.maximum(hi,v[3])
  ck(ym,a["ymean"],"all TRAIN-only weighted response means")
  const=lo==hi;assert np.array_equal(const,a["constant_responses"])
  ck(np.sqrt(np.where(const,1,yy-ym**2)),a["yscale"],"TRAIN-only response scales")
 pm={k:(math.fsum(x[0] for x in v)/len(v),math.fsum(x[1] for x in v)/len(v)) for k,v in people.items()}
 fm={k:(math.fsum(x[0] for x in v)/len(v),math.fsum(x[1] for x in v)/len(v)) for k,v in families.items()}
 assert len(pm)==539
 assert {(q["rule"],q["subject"]) for q in tables["OUTER_PEOPLE"]}==set(pm)
 assert len(tables["RULES"])==11 and {q["rule"] for q in tables["RULES"]}==set(rules)
 assert len(tables["FAMILY"])==44 and {(q["rule"],q["family"]) for q in tables["FAMILY"]}=={(k,f) for k in rules for f in fam}
 pairs=[("C_EEG"+str(s),ref+str(s)) for s in seeds for ref in ("C","C_MEAN")]
 assert len(tables["PAIR_PEOPLE"])==294 and {(q["left"],q["right"],q["subject"]) for q in tables["PAIR_PEOPLE"]}=={(a,b,s) for a,b in pairs for s in p["subjects"]}
 assert len(tables["PAIR_SEEDS"])==6 and {(q["left"],q["right"]) for q in tables["PAIR_SEEDS"]}==set(pairs)
 assert len(tables["PAIR_FAMILY"])==24 and {(q["left"],q["right"],q["family"]) for q in tables["PAIR_FAMILY"]}=={(a,b,f) for a,b in pairs for f in fam}
 for q in tables["OUTER_PEOPLE"]:
  key=(q["rule"],q["subject"]);assert int(q["segments"])==len(people[key]);ck(pm[key],[float(q["r"]),float(q["MSE"])],"outer person")
 rule_values={}
 for rule in rules:
  v=[value for (k,s),value in pm.items() if k==rule];assert len(v)==49
  rule_values[rule]=[ac.mean(x[0] for x in v),ac.mean(x[1] for x in v)]
 for q in tables["RULES"]+done["rules"]:ck(rule_values[q["rule"]],[float(q["r"]),float(q["MSE"])],"rule macro")
 for q in tables["FAMILY"]:
  v=[value for (k,f,s),value in fm.items() if k==q["rule"] and f==q["family"]]
  assert len(v)==int(q["people"]);ck([ac.mean(x[0] for x in v),ac.mean(x[1] for x in v)],[float(q["r"]),float(q["MSE"])],"family macro")
 for q in tables["PAIR_PEOPLE"]:ck(np.subtract(pm[q["left"],q["subject"]],pm[q["right"],q["subject"]]),[float(q["delta_r"]),float(q["delta_MSE"])],"person difference")
 for q in tables["PAIR_SEEDS"]:ck(np.subtract(rule_values[q["left"]],rule_values[q["right"]]),[float(q["delta_r"]),float(q["delta_MSE"])],"seed difference")
 for q in tables["PAIR_FAMILY"]:
  v=[np.subtract(value,fm[q["right"],f,s]) for (k,f,s),value in fm.items() if k==q["left"] and f==q["family"]]
  assert len(v)==int(q["people"]);ck(np.mean(v,axis=0),[float(q["delta_r"]),float(q["delta_MSE"])],"family difference")
 count=done["counts"];assert count["actual_decompositions"]==10 and count["actual_coefficient_vectors"]==232
 assert count["inner_candidate_scalar_predictions"]==478172160 and count["OUTER_feature_target_points"]==4427520
 assert count["MOMENT_feature_target_points"]==4427520 and count["INNER_feature_target_points"]==13282560
 result=dict(passed=True,protocol_sha256=PROTOCOL_SHA,source_sha256=sha(__file__),core_sha256=CORE_SHA,checks=checks,max_abs=max_abs,max_bound_fraction=max_bound_fraction,atol=ATOL,rtol=RTOL,
  saved_models=10,coefficient_vectors=232,inner_scalar_segments=124524,outer_segments=12683,outer_people=539,raw_EEG_prespecified_records=4,raw_EEG_prediction_points=4*3840,raw_EEG_output_values=4*3840*4,
  inner_arrays_recomputed=False,all_EEG_predictions_recomputed=False,weighted_response_means_scales_recomputed=True,probe_refits=0,expert_NN=0,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,RSS_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
 (OUT/"COMPLETED.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");print(json.dumps(result))
if __name__=="__main__":main()
