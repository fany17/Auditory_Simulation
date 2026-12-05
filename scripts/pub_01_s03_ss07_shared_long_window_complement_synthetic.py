"""D48 only new two-support conversion/group-macro mocks; no real inputs or NN."""
import numpy as np
import pub_01_s03_ss07_shared_long_window_complement as d
import pub_01_s03_ss07_shared_long_window_complement_run as r

def run():
    mean=np.linspace(-.1,.2,64);std=np.linspace(.8,1.2,64)
    external=np.arange(64*2000,dtype=np.float32).reshape(64,2000)/64
    converted=r.convert('EXTERNAL',external,2000,mean,std);reference=((external.T.astype(np.float32)-mean)/std).astype(np.float32).T.copy()
    d.need(np.array_equal(converted,reference),'External exactly old already-gained64xN source, no new gain/mapping')
    raw=np.arange(2002*64,dtype=np.float64).reshape(2002,64)/3.+.123456789
    held=r.convert('HELDOUT',raw,2000,mean,std);href=((raw[:2000].astype(np.float32)-mean)/std).astype(np.float32).T.copy()
    d.need(np.array_equal(held,href) and np.array_equal(r.convert('HELDOUT',raw.T,2000,mean,std),href),'HELDOUT common crop/FP32-before-norm and either old direction')
    rejected=[]
    for name,f in [('external_wrong_dtype',lambda:r.convert('EXTERNAL',external.astype(np.float64),2000,mean,std)),('external_wrong_orientation',lambda:r.convert('EXTERNAL',external.T,2000,mean,std)),('unknown_support',lambda:r.convert('SEEN',raw,2000,mean,std)),('nonfinite',lambda:r.convert('EXTERNAL',np.full((64,2000),np.nan,np.float32),2000,mean,std))]:
        try:f()
        except RuntimeError:rejected.append(name)
        else:raise RuntimeError('Required refusal '+name)
    base=[dict(subject='P',record='P_A',group='A',r=1.,MSE=2.),dict(subject='P',record='P_B',group='B',r=0.,MSE=4.)]+[dict(subject='Q',record='Q_A',group='A',r=0.,MSE=6.) for _ in range(3)]
    blocks=[dict(support='EXTERNAL',rule=rule,**v) for rule in d.RULES for v in base]
    out=r.summarize('EXTERNAL',dict(geometry=dict(people=2,blocks=5)),blocks)
    d.need(len(out['RULES.csv'])==7 and len(out['PAIR_SUMMARY.csv'])==14 and len(out['PAIR_PEOPLE.csv'])==28 and len(out['PAIR_STORIES.csv'])==28,'Exact separate seven/fourteen toy tables')
    d.need(all(x['r']==.25 and x['MSE']==4.5 for x in out['RULES.csv']),'Global perperson record/block mean, then equalperson, not pooled blocks')
    d.need(all(x['r']==.5 and x['MSE']==4. for x in out['STORIES.csv'] if x['group']=='A'),'Group subset recomputes person means, not global person means or pooled blocks')
    d.need(all(x['r']==0. and x['MSE']==4. for x in out['STORIES.csv'] if x['group']=='B'),'Person may occur in multiple target groups')
    d.need(all(x['delta_r']==x['delta_MSE']==0. for x in out['PAIR_SUMMARY.csv']+out['PAIR_PEOPLE.csv']+out['PAIR_STORIES.csv']),'Matched person/group support for exact comparisons')
    second=[dict(support='HELDOUT',rule=rule,subject='P',record='new_record',group='C',r=-.5,MSE=9.) for rule in d.RULES]
    other=r.summarize('HELDOUT',dict(geometry=dict(people=1,blocks=1)),second)
    d.need(all(x['support']=='EXTERNAL' and x['people']==2 and x['r']==.25 for x in out['RULES.csv']) and all(x['support']=='HELDOUT' and x['people']==1 and x['r']==-.5 for x in other['RULES.csv']),'Same literal subject IDs across supports never pooled')
    return dict(passed=True,source_sha256=d.sha(__file__),normalization_max_abs=0.,global_person_macro=dict(r=.25,MSE=4.5),groupA_macro=dict(r=.5,MSE=4.),two_supports_separate=True,rejected=rejected,
        reused_D47_tail_and_scale_and_D46_formulas_without_reengineering=True,real_arrays_read=0,real_expert_NN=0,new_fits=0,new_calibration=0,optimizer_updates=0)
