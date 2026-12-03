"""D42 new schema, nonzero offset/local fallback, native dtype and group macro."""
import hashlib
import importlib.util
import sys
import numpy as np
from pub_01_s03_ss07_shared_c6_heldout_run import adapt_references,normalize_sparr,aggregate
from pub_01_s03_ss07_shared_c6_heldout import READOUT_SOURCE_ROOT

def run():
    source=READOUT_SOURCE_ROOT/'pub_01_s03_ss07_openneuro_scoring.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='ce98be0c89618e6f82a6c53e75c63cc9fecce3ea69b1ccffe6628d8172f2b959'
    sys.path.insert(0,str(READOUT_SOURCE_ROOT));spec=importlib.util.spec_from_file_location('d42_original_scoring_pure',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    segments=[dict(record='a',phase='test_heldout',start=0,samples=3839,r=.2,MSE=.3),dict(record='a',phase='test_heldout',start=3840,samples=3840,r=.4,MSE=.5),dict(record='other',phase='test_seen',start=0,samples=3839,r=-.7,MSE=2.)]
    got=adapt_references(dict(segments=segments));assert set(got)=={'a'} and got['a']['blocks'][1]==dict(start=3840,stop=7680,covered=3840,r=.4,MSE=.5)
    try:adapt_references(dict(segments=segments+[segments[0]]))
    except RuntimeError:pass
    else:raise AssertionError('Duplicate original reference must fail')
    # Original dataset storage can be FP64 and longer than common support.
    raw=np.arange(64*20,dtype=np.float64).reshape(64,20)*.013+1e-9;mean=np.arange(64,dtype=np.float64)*.00001;std=np.linspace(.7,1.5,64)
    expected=((raw.T[:14].astype(np.float32)-mean)/std).astype(np.float32)
    x=normalize_sparr(raw,14,mean,std);xx=normalize_sparr(raw.T,14,mean,std)
    assert x.dtype==np.float32 and x.shape==(14,64) and np.array_equal(x,expected) and np.array_equal(xx,expected)
    # A record starts at a nonzero global offset, but its fallback is local.
    z=np.zeros((17,8,192),np.float32);p=np.arange(17*192,dtype=np.float32).reshape(17,192)*.001
    stats=[dict(mean=np.zeros(n),std=np.ones(n),constant=np.zeros(n,bool)) for n in [1536,192,1536]]
    co=dict(coef=np.zeros((3264,192)),bias=np.full(192,.4));cal=dict(a=.2,b=.3)
    pred=m.readout(z[5:11],p[5:11],cal,stats,co,np.float64);base=.2*p[5:11].astype(np.float64)+.3
    assert np.array_equal(pred[:4],base[:4]) and np.array_equal(pred[4:],base[4:]+.4)
    # Two records from person a have unequal block counts. Do not equalize
    # records, pool points or average target groups instead of people.
    rows=[dict(subject='a',record='one',group='g',r=.2,MSE=.3),dict(subject='a',record='one',group='g',r=.4,MSE=.5),dict(subject='a',record='two',group='g',r=.9,MSE=1.),dict(subject='b',record='three',group='g',r=.1,MSE=.2)]
    people,macro=aggregate(rows)
    assert abs(macro['r']-.3)<1e-12 and abs(macro['MSE']-.4)<1e-12 and next(r for r in people if r['subject']=='a')['blocks']==3
    return dict(passed=True,D10_phase_reference_schema=True,other_phase_excluded=True,duplicate_rejected=True,FP64_storage_cast_before_norm_max_abs=float(np.max(abs(x-expected))),both_layouts_and_common_crop=True,nonzero_phase_offset=5,first4_fallback_local_exact=True,unequal_record_block_person_group_macro=True,scientific_arrays_read=0,T_NN=0,W_NN=0,optimizer_updates=0,original_readout_math_not_retested_or_changed=True)
